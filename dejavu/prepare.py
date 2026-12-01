"""Download the pinned Track A release and print its split audit."""
import argparse
import json
from pathlib import Path
import subprocess

from .data import REVISION, SOURCE, load
from .features import MODELS


def prepare(root):
    if not root.exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", SOURCE, str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--detach", REVISION], check=True)
    if (root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
        if revision.strip() != REVISION:
            raise ValueError(f"Expected upstream revision {REVISION} in {root}")
    return load(root)[2]


def download_models(root):
    for name, (model, revision) in MODELS.items():
        target = root / name
        target.mkdir(parents=True, exist_ok=True)
        weights = "model.safetensors" if name == "minilm" else "pytorch_model.bin"
        for filename in ("config.json", "tokenizer.json", "tokenizer_config.json", weights):
            path = target / filename
            if path.is_file() and path.stat().st_size:
                continue
            partial = path.with_suffix(path.suffix + ".part")
            subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "2", "--max-time", "180",
                            f"https://huggingface.co/{model}/resolve/{revision}/{filename}",
                            "--output", str(partial)], check=True)
            partial.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/upstream"))
    parser.add_argument("--models", type=Path, help="also fetch pinned model files using curl")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset), indent=2))
    if args.models:
        download_models(args.models)
