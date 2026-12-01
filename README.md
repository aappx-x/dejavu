# DéjàVu

DéjàVu compares how stories unfold. It splits plot summaries into ordered segments, extracts emotion probabilities and changes in meaning, and aligns the resulting sequences with Dynamic Time Warping.

## Run

Requires Python 3.11 or 3.12, Git, and curl.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m dejavu.prepare --models data/models
python -m dejavu.evaluate
```

For the interactive demo:

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run app.py
```

To enable movie search, download the [CMU Movie Summary Corpus](https://www.cs.cmu.edu/~ark/personas/) archive to `data/MovieSummaries.tar.gz`.

## Results

| Method | Accuracy |
| --- | ---: |
| TF-IDF | 54.75% |
| MiniLM | 59.50% |
| Structural DTW | 51.25% |
| MiniLM + structural DTW | 58.00% |

Evaluation used 400 human-annotated [SemEval narrative similarity triplets](https://github.com/narrative-similarity-task/narrative-similarity-dataset). Development triplets sharing a story with the test split were excluded from fitting, leaving 22. The structural features responded to shuffled segments, while MiniLM alone performed best on the benchmark. Full results and plots are in [results/](results/).

## References

- [Narrative similarity in movie remakes](https://aclanthology.org/N18-2106/) and [emotional arcs in stories](https://doi.org/10.1140/epjds/s13688-016-0093-1)
- [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [DistilRoBERTa emotion classifier](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base), and [Dynamic Time Warping](https://doi.org/10.1109/TASSP.1978.1163055)
