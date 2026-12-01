"""Sentence-aware segmentation and cached local transformer inference."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import tempfile

import numpy as np

SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
MODELS = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "emotion": ("j-hartmann/emotion-english-distilroberta-base", "0e1cd914e3d46199ed785853e12b57304e04178b"),
}
CACHE_VERSION = "2"


def segments(text):
    sentences = [s.strip() for s in SENTENCES.split(text) if s.strip()]
    if not sentences:
        raise ValueError("Empty narrative")
    weights = np.array([len(s.split()) for s in sentences])
    count = min(len(sentences), 10, max(1, int(np.ceil(weights.sum() / 30))))
    cumulative = np.cumsum(weights)
    cuts = [0]
    for i in range(1, count):
        cut = int(np.argmin(abs(cumulative - weights.sum() * i / count))) + 1
        cuts.append(max(cuts[-1] + 1, min(cut, len(sentences) - (count - i))))
    cuts.append(len(sentences))
    return [" ".join(sentences[a:b]) for a, b in zip(cuts, cuts[1:])]


def unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


@dataclass
class Fingerprint:
    document: np.ndarray
    emotion: np.ndarray
    transition: np.ndarray
    labels: tuple


class Encoder:
    def __init__(self, device, model_dir):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.models, self.tokenizers = {}, {}
        for name, (hub, revision) in MODELS.items():
            path = Path(model_dir) / name if model_dir else None
            source = str(path) if path else hub
            kwargs = {} if path else {"revision": revision}
            self.tokenizers[name] = AutoTokenizer.from_pretrained(source, **kwargs)
            cls = AutoModel if name == "minilm" else AutoModelForSequenceClassification
            self.models[name] = cls.from_pretrained(source, **kwargs).to(device).eval()
        self.labels = tuple(self.models["emotion"].config.id2label.values())

    def encode(self, name, texts, batch_size):
        torch = self.torch
        tokenizer, model = self.tokenizers[name], self.models[name]
        budget = 256 - tokenizer.num_special_tokens_to_add()
        pieces, lengths, owners = [], [], []
        for i, ids in enumerate(tokenizer(texts, add_special_tokens=False, truncation=False,
                                         verbose=False)["input_ids"]):
            for start in range(0, max(1, len(ids)), budget):
                chunk = ids[start:start + budget]
                pieces.append({"input_ids": tokenizer.build_inputs_with_special_tokens(chunk)})
                lengths.append(max(1, len(chunk)))
                owners.append(i)
        output = None
        totals = np.bincount(owners, weights=lengths, minlength=len(texts))
        with torch.inference_mode():
            for start in range(0, len(pieces), batch_size):
                batch = tokenizer.pad(pieces[start:start + batch_size], padding=True,
                                      return_attention_mask=True, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                result = model(**batch)
                if name == "minilm":
                    mask = batch["attention_mask"].unsqueeze(-1)
                    values = torch.nn.functional.normalize(
                        (result.last_hidden_state * mask).sum(1) / mask.sum(1), dim=1
                    )
                else:
                    values = result.logits.softmax(dim=1)
                values = values.cpu().numpy()
                if output is None:
                    output = np.zeros((len(texts), values.shape[1]), dtype=np.float32)
                end = start + len(values)
                np.add.at(output, owners[start:end], values * np.array(lengths[start:end])[:, None])
        output /= totals[:, None]
        return unit(output) if name == "minilm" else output

    def extract(self, narratives, batch_size):
        parts = [segments(text) for text in narratives]
        flat = [segment for story in parts for segment in story]
        emotion = self.encode("emotion", flat, batch_size)
        embeddings = self.encode("minilm", flat, batch_size)
        start = 0
        for story in parts:
            stop = start + len(story)
            vectors = embeddings[start:stop]
            transition = np.zeros((len(story), 1), dtype=np.float32)
            transition[1:, 0] = np.clip(1 - (vectors[:-1] * vectors[1:]).sum(axis=1), 0, 2)
            doc = unit(np.average(vectors, axis=0, weights=[len(s.split()) for s in story]))
            yield Fingerprint(doc, emotion[start:stop], transition, self.labels)
            start = stop


def fingerprints(texts, cache, device="auto", batch_size=32, model_dir=None):
    import torch

    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    cached, missing = {}, {}
    for text in dict.fromkeys(texts):
        signature = f"{CACHE_VERSION}:{MODELS}:{Path(model_dir).resolve() if model_dir else ''}"
        path = cache / (sha256((signature + text).encode()).hexdigest() + ".npz")
        if path.exists():
            with np.load(path) as data:
                cached[text] = Fingerprint(data["document"], data["emotion"], data["transition"],
                                           tuple(data["labels"].tolist()))
        else:
            missing[text] = path
    if not missing:
        return cached
    texts = list(missing)
    encoder = Encoder(device, model_dir)
    for start in range(0, len(texts), 24):
        group = texts[start:start + 24]
        try:
            extracted = list(encoder.extract(group, batch_size))
        except (RuntimeError, NotImplementedError):
            if device != "mps":
                raise
            device = "cpu"
            encoder = Encoder(device, model_dir)
            extracted = list(encoder.extract(group, batch_size))
        for text, value in zip(group, extracted):
            path = missing[text]
            with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as tmp:
                np.savez_compressed(tmp, document=value.document, emotion=value.emotion,
                                    transition=value.transition, labels=value.labels)
                temp_path = Path(tmp.name)
            temp_path.replace(path)
            cached[text] = value
        print(f"Encoded {min(start + len(group), len(texts))}/{len(texts)} stories ({device})",
              flush=True)
    return cached
