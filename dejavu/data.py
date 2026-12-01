"""Load the official Track A release and audit story overlap."""
import json
from pathlib import Path
import re
import unicodedata

SOURCE = "https://github.com/narrative-similarity-task/narrative-similarity-dataset"
REVISION = "ef7375dd08172c804ffa6706aa94d003e59f5015"
FIELDS = ("anchor_text", "text_a", "text_b")
ROLES = ("anchor", "a", "b")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def story_keys(row):
    keys = {("text", normalized(row[field])) for field in FIELDS}
    for role in ROLES:
        wikidata = (row.get(f"story_details_{role}") or {}).get("wikidata_id")
        if wikidata:
            keys.add(("wikidata", wikidata))
    return keys


def clean(rows):
    clean_rows, seen = [], {}
    invalid = duplicates = 0
    for row in rows:
        texts = [row.get(field) for field in FIELDS]
        label = row.get("text_a_is_closer")
        if type(label) is not bool or any(not isinstance(t, str) or not normalized(t) for t in texts):
            invalid += 1
            continue
        anchor, left, right = map(normalized, texts)
        if len({anchor, left, right}) != 3:
            invalid += 1
            continue
        key = (anchor, *sorted((left, right)))
        canonical_label = label if left < right else not label
        if key in seen:
            if seen[key] != canonical_label:
                raise ValueError("Conflicting labels for a duplicate triplet")
            duplicates += 1
            continue
        seen[key] = canonical_label
        clean_rows.append(row)
    return clean_rows, {"raw": len(rows), "invalid": invalid, "duplicates": duplicates,
                        "retained": len(clean_rows)}


def load(root):
    root = Path(root)
    raw_test = read_jsonl(root / "test/test_track_a.jsonl")
    labeled_test = read_jsonl(root / "test/labels/test_track_a_labels.jsonl")
    if sorted(tuple(row[k] for k in FIELDS) for row in raw_test) != sorted(
        tuple(row[k] for k in FIELDS) for row in labeled_test
    ):
        raise ValueError("Official test inputs and labeled triplets differ")
    raw = {"sample": read_jsonl(root / "sample/sample_track_a.jsonl"),
           "dev": read_jsonl(root / "dev/dev_track_a.jsonl"), "test": labeled_test}
    rows, stats = {}, {}
    for split, records in raw.items():
        rows[split], stats[split] = clean(records)
        stats[split]["unique_texts"] = len({normalized(r[k]) for r in rows[split] for k in FIELDS})
    test_keys = set().union(*(story_keys(r) for r in rows["test"]))
    for split in ("sample", "dev"):
        keys = set().union(*(story_keys(r) for r in rows[split]))
        stats[split]["test_overlap"] = {
            kind: sum(k[0] == kind for k in keys & test_keys) for kind in ("text", "wikidata")
        }
    fit = [r for r in rows["dev"] if not story_keys(r) & test_keys]
    stats["fit"] = {"retained": len(fit), "excluded_for_test_overlap": len(rows["dev"]) - len(fit)}
    return fit, rows["test"], stats
