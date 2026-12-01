"""Warm the feature cache for the official benchmark and diagnostics."""
import argparse
import os
from pathlib import Path
import random
import re

from .data import FIELDS, load
from .features import fingerprints, segments


def diagnostics(rows):
    rng = random.Random(42)
    examples = []
    for row in rows:
        text = row["anchor_text"]
        parts = segments(text)
        if len(parts) < 3 or any(text == original for original, _ in examples):
            continue
        order = list(range(len(parts)))
        while order == list(range(len(parts))):
            rng.shuffle(order)
        examples.append((text, " ".join(parts[i] for i in order)))
        if len(examples) == 20:
            break
    return examples


# Hand-checked given names from the first Track A anchors. Replace consistently
# wherever the exact case-sensitive given name appears, including possessives.
ALIASES = {
    "Kartoffelsalat – Nicht fragen!": {"Leo": "Martin"},
    "Things That Hang from Trees": {"Tommy": "Elliot", "Connie": "Diana"},
    "Messalina": {"Messalina": "Valeria", "Claudius": "Marcus", "Caligula": "Tiberius"},
    "Where Is the Friend's Home?": {"Ahmad": "Farid", "Mohammad": "Hassan"},
    "Eyewitness": {"Daryll": "Caleb", "Toni": "Nina"},
    "East of the Mountains": {"Ben": "Daniel", "Renee": "Elise"},
    "Three Fugitives": {"Daniel": "Philip", "Ned": "Miles", "Meg": "Lucy"},
    "Chile '76": {"Carmen": "Inés"},
}


def renaming(rows):
    examples = {}
    for row in rows:
        aliases = ALIASES.get(row["story_details_anchor"]["title"])
        if aliases:
            pattern = r"\b(?:" + "|".join(map(re.escape, aliases)) + r")\b"
            text = row["anchor_text"]
            renamed = re.sub(pattern, lambda match: aliases[match.group()], text)
            if renamed != text:
                examples[text] = renamed
    return list(examples.items())


def common(parser):
    parser.add_argument("--dataset", default="data/upstream")
    parser.add_argument("--cache", default="data/cache")
    parser.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    parser.add_argument("--model-dir", default="data/models" if Path("data/models/emotion/config.json").exists() else None)
    parser.add_argument("--batch-size", type=int, default=32)
    return parser


def get_features(args, texts):
    import torch

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    return fingerprints(texts, args.cache, args.device, args.batch_size, args.model_dir)


def benchmark_features(args, fit, test):
    texts = [row[key] for row in fit + test for key in FIELDS]
    texts.extend(variant for _, variant in diagnostics(test) + renaming(test))
    return get_features(args, texts)


if __name__ == "__main__":
    args = common(argparse.ArgumentParser(description=__doc__)).parse_args()
    fit, test, stats = load(args.dataset)
    print(stats, flush=True)
    benchmark_features(args, fit, test)
