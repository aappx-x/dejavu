"""Interactive text comparison and exploratory CMU plot retrieval."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from dejavu.data import FIELDS, load
from dejavu.evaluate import compare, scales
from dejavu.extract import common, get_features
from dejavu.retrieval import movies

parser = common(argparse.ArgumentParser())
parser.add_argument("--archive", default="data/MovieSummaries.tar.gz")
args = parser.parse_args()
st.set_page_config(page_title="DéjàVu")
st.title("DéjàVu")


@st.cache_data(show_spinner=False)
def corpus(path):
    return movies(path)


@st.cache_data(show_spinner="Encoding narrative segments…")
def encode(texts):
    return get_features(args, texts)


@st.cache_data(show_spinner="Loading fit scales…")
def fit_scales(dataset):
    fit, _, _ = load(dataset)
    texts = tuple(dict.fromkeys(row[k] for row in fit for k in FIELDS))
    return scales(list(encode(texts).values()))


def show_comparison(left, right, scale):
    semantic, structural, *_ = compare(left, right, scale)
    first, second = st.columns(2)
    first.metric("MiniLM cosine distance", f"{semantic:.3f}")
    second.metric("Structural DTW distance", f"{structural:.3f}")
    st.caption("Smaller values indicate closer pairs within each method.")
    for title, fingerprint in (("Narrative A", left), ("Narrative B", right)):
        st.subheader(title)
        st.caption("Emotion probabilities")
        st.line_chart({label: fingerprint.emotion[:, i] for i, label in enumerate(fingerprint.labels)})
        st.caption("Semantic transition distance")
        st.line_chart(fingerprint.transition.ravel())
    _, path = compare(left, right, scale, alignment=True)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(*(np.array(path).T + 1), marker="o")
    ax.set(xlabel="Narrative A segment", ylabel="Narrative B segment", title="DTW alignment")
    st.pyplot(fig)
    plt.close(fig)


mode = st.radio("Mode", ["Compare narratives", "Find similar movie plots"], horizontal=True)
if mode == "Compare narratives":
    with st.form("comparison"):
        left = st.text_area("Narrative A")
        right = st.text_area("Narrative B")
        submitted = st.form_submit_button("Compare")
    if submitted and not (left.strip() and right.strip()):
        st.error("Enter both narratives.")
    elif submitted:
        extracted = encode((left, right))
        show_comparison(extracted[left], extracted[right], fit_scales(args.dataset))
elif not Path(args.archive).is_file():
    st.info("Download the CMU Movie Summary Corpus archive to enable movie retrieval.")
else:
    selected = corpus(args.archive)
    movie_id = st.selectbox("Movie", selected,
                            format_func=lambda key: f"{selected[key][0]} ({selected[key][1]})")
    method = st.radio("Rank by", ["Structural DTW", "MiniLM cosine"], horizontal=True)
    if st.button("Find similar plots"):
        extracted = encode(tuple(row[2] for row in selected.values()))
        scale = fit_scales(args.dataset)
        query = extracted[selected[movie_id][2]]
        ranked = []
        for key, (title, year, plot) in selected.items():
            if key != movie_id:
                semantic, structural, *_ = compare(query, extracted[plot], scale)
                ranked.append((structural if method == "Structural DTW" else semantic,
                               title, year, plot))
        for distance, title, year, plot in sorted(ranked)[:5]:
            with st.expander(f"{title} ({year}) · {distance:.3f}"):
                st.write(plot)
        st.caption("Exploratory ranking from a 48-movie sample of the CMU Movie Summary Corpus.")
