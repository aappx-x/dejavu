"""Select a fixed-size CMU movie sample and rank it by narrative distance."""
import argparse
from io import TextIOWrapper
from pathlib import Path
import random
import tarfile

from .data import normalized
from .extract import common, get_features

CORPUS_URL = "https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz"


def movies(archive, limit=48):
    if limit < 1:
        raise ValueError("Movie limit must be positive")
    with tarfile.open(archive, "r:gz") as corpus:
        metadata = {}
        with TextIOWrapper(corpus.extractfile("MovieSummaries/movie.metadata.tsv"),
                           encoding="utf-8") as source:
            for line in source:
                movie_id, _, title, date, *_ = line.rstrip("\n").split("\t")
                if title:
                    metadata[movie_id] = (title, date[:4])
        with TextIOWrapper(corpus.extractfile("MovieSummaries/plot_summaries.txt"),
                           encoding="utf-8") as source:
            rows = [line.rstrip("\n").split("\t", 1) for line in source]
    rows = [(movie_id, text) for movie_id, text in rows if movie_id in metadata and text.strip()]
    random.Random(42).shuffle(rows)
    results, seen = {}, set()
    for movie_id, text in rows:
        if movie_id in results or len(text.split()) < 75:
            continue
        key = normalized(text)
        if key in seen:
            continue
        results[movie_id] = (*metadata[movie_id], text)
        seen.add(key)
        if len(results) == limit:
            break
    return results


if __name__ == "__main__":
    parser = common(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--archive", type=Path, default=Path("data/MovieSummaries.tar.gz"))
    parser.add_argument("--limit", type=int, default=48)
    args = parser.parse_args()
    selected = movies(args.archive, args.limit)
    get_features(args, [row[2] for row in selected.values()])
    print(f"Indexed {len(selected)} movie summaries")
