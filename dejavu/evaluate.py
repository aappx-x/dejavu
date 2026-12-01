"""Evaluate frozen comparisons on the official labeled Track A test split."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .data import FIELDS, load
from .dtw import dtw_cost, local_costs, position_distance
from .extract import benchmark_features, common, diagnostics, renaming


def scales(features):
    """One training-only scale per group preserves relative emotion dimensions."""
    return [max(float(np.std(np.concatenate([getattr(f, group) for f in features]), axis=0)
                      .mean()), 1e-6) for group in ("emotion", "transition")]


def compare(left, right, scale, alignment=False):
    le, re = left.emotion / scale[0], right.emotion / scale[0]
    lt, rt = left.transition / scale[1], right.transition / scale[1]
    emotion, transition = local_costs(le, re), local_costs(lt, rt)
    fused_cost = (emotion + transition) / 2
    structural = dtw_cost(fused_cost, return_path=alignment)
    if alignment:
        return structural
    semantic = float(np.clip(1 - left.document @ right.document, 0, 2))
    return np.array([
        semantic, structural, dtw_cost(fused_cost, radius=2),
        (position_distance(le, re) + position_distance(lt, rt)) / 2,
        dtw_cost(emotion), dtw_cost(transition),
    ])


def baseline_matrix(rows, pair_distance):
    return np.array([pair_distance(r[FIELDS[0]], r[FIELDS[2]]) -
                     pair_distance(r[FIELDS[0]], r[FIELDS[1]]) for r in rows])


def weighted_hybrid(delta, train):
    # Training mean absolute margin makes semantic and structural terms comparable.
    return (delta[:, :2] / np.maximum(np.abs(train[:, :2]).mean(axis=0), 1e-6)).mean(axis=1)


def scores(margins, labels):
    signed = margins * np.where(labels, 1, -1)
    wins = int(np.sum(signed > 1e-10))
    ties = int(np.sum(np.abs(signed) <= 1e-10))
    return {"accuracy": (wins + 0.5 * ties) / len(labels), "wins": wins, "ties": ties}


def lexical(fit, test):
    training = {r[k]: None for r in fit for k in FIELDS}
    texts = dict.fromkeys([*training, *(r[k] for r in test for k in FIELDS)])
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(training)
    vectors = vectorizer.transform(texts)
    index = {text: idx for idx, text in enumerate(texts)}
    return baseline_matrix(test, lambda a, b: 1 - vectors[index[a]].multiply(vectors[index[b]]).sum())


def plot_results(output, metrics, first, second, path, perturbations):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {
        "baselines": ["tfidf", "minilm", "structure_dtw", "hybrid", "learned_hybrid"],
        "ablations": ["emotion_only", "transition_only", "structure_dtw", "positionwise", "constrained"],
    }
    for name, keys in groups.items():
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.barh([k.replace("_", " ") for k in keys], [metrics[k]["accuracy"] for k in keys])
        ax.axvline(.5, ls="--", c="gray")
        ax.set(xlim=(0, 1), xlabel="Test triplet accuracy")
        fig.savefig(output / f"{name}.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
    for ax, fingerprint, title in zip(axes, (first, second), ("Anchor", "Candidate")):
        ax.plot(np.arange(1, len(fingerprint.emotion) + 1), fingerprint.emotion)
        ax.set(title=title, xlabel="Segment")
    axes[0].set_ylabel("Emotion model probability")
    axes[1].legend(first.labels, fontsize=7)
    fig.savefig(output / "emotions.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.plot(*(np.array(path).T + 1), marker="o")
    ax.set(xlabel="Anchor segment", ylabel="Candidate segment", title="DTW alignment")
    fig.savefig(output / "alignment.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    if perturbations:
        fig, ax = plt.subplots(figsize=(6, 3))
        data = [np.array(values)[:, i] for i in (0, 1) for values in perturbations.values()]
        ax.boxplot(data, tick_labels=["Semantic\nreorder", "Semantic\nrename",
                                     "DTW\nreorder", "DTW\nrename"])
        ax.set(title="Distance from original after perturbation", ylabel="Distance (method-specific scale)")
        fig.savefig(output / "perturbations.png", dpi=140, bbox_inches="tight")
        plt.close(fig)


def main(args):
    start = perf_counter()
    fit, test, stats = load(args.dataset)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    labels = np.array([row["text_a_is_closer"] for row in test])
    results = {"dataset": stats, "test_positive_labels": int(labels.sum()),
               "tfidf": scores(lexical(fit, test), labels)}
    if args.lexical_only:
        results["seconds"] = round(perf_counter() - start, 3)
        path = output / "lexical.json"
    else:
        features = benchmark_features(args, fit, test)
        fit_texts = dict.fromkeys(row[key] for row in fit for key in FIELDS)
        scale = scales([features[text] for text in fit_texts])
        evaluation_start = perf_counter()

        def pair(a, b):
            return compare(features[a], features[b], scale)

        train, held = (baseline_matrix(rows, pair) for rows in (fit, test))
        methods = ("minilm", "structure_dtw", "constrained", "positionwise",
                   "emotion_only", "transition_only")
        for index, name in enumerate(methods):
            results[name] = scores(held[:, index], labels)
        results["hybrid"] = scores(weighted_hybrid(held, train), labels)
        y = np.array([row["text_a_is_closer"] for row in fit])
        columns = [0, 4, 5]
        x = train[:, columns]
        normalizer = np.maximum(np.abs(x).mean(axis=0), 1e-6)
        x = x / normalizer
        results["equal_weight_late_fusion"] = scores((held[:, columns] / normalizer).mean(axis=1), labels)
        model = LogisticRegression(fit_intercept=False, C=1.0).fit(
            np.vstack([x, -x]), np.concatenate([y, ~y])
        )
        results["learned_hybrid"] = scores(model.decision_function(held[:, columns] / normalizer), labels)
        results["learned_coefficients"] = dict(zip(("minilm", "emotion", "transition"),
                                                   model.coef_[0].tolist()))
        examples = {name: [pair(a, b) for a, b in variants(test)]
                    for name, variants in (("reorder", diagnostics), ("rename", renaming))}
        results["diagnostics"] = {
            name: {"examples": len(values),
                   "mean_distances": dict(zip(methods, np.mean(values, axis=0).tolist()))}
            for name, values in examples.items()
        }
        results["diagnostics"]["reorder"]["seed"] = 42
        first, second = (features[test[0][field]] for field in FIELDS[:2])
        _, alignment = compare(first, second, scale, alignment=True)
        plot_results(output, results, first, second, alignment, examples)
        results["evaluation_seconds"] = round(perf_counter() - evaluation_start, 3)
        results["seconds"] = round(perf_counter() - start, 3)
        path = output / "benchmark.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = common(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--output", default="results")
    parser.add_argument("--lexical-only", action="store_true")
    main(parser.parse_args())
