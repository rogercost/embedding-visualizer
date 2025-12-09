import re
import time
from typing import Dict, List, Tuple

import numpy as np
import plotly.express as px
import requests
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA


GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"  # Alice's Adventures in Wonderland
DEFAULT_WORDS = "alice, rabbit, queen, wonderland, time, cat"


@st.cache_data(show_spinner=False)
def fetch_corpus(url: str = GUTENBERG_URL) -> str:
    """Download a small public-domain text to use for training."""
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return response.text


def preprocess(text: str) -> List[str]:
    """Split text into simple, lowercased sentences for encoding."""
    sentences = re.split(r"[.!?]", text)
    cleaned: List[str] = []
    for sentence in sentences:
        tokens = re.findall(r"[a-zA-Z']+", sentence.lower())
        if tokens:
            cleaned.append(" ".join(tokens))
    return cleaned


@st.cache_resource(show_spinner=False)
def load_model() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def project_embeddings(target_embeddings: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    labels = list(target_embeddings.keys())
    if len(labels) < 2:
        return np.empty((0, 2)), labels

    vectors = np.stack([target_embeddings[label] for label in labels])
    pca = PCA(n_components=2)
    projected = pca.fit_transform(vectors)
    return projected, labels


def plot_embeddings(points: np.ndarray, labels: List[str]) -> px.scatter:
    fig = px.scatter(
        x=points[:, 0],
        y=points[:, 1],
        text=labels,
        labels={"x": "PCA 1", "y": "PCA 2"},
        title="Embedding trajectory (updates every ~0.5s)",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=500)
    return fig


def run_training(
    target_words: List[str],
    corpus_url: str,
    batch_size: int = 24,
    refresh_delay: float = 0.5,
):
    raw_text = fetch_corpus(corpus_url)
    sentences = preprocess(raw_text)
    model = load_model()

    if not sentences:
        st.error("No sentences were parsed from the provided corpus.")
        return

    status = st.empty()
    chart = st.empty()
    progress = st.progress(0.0, text="Encoding sentences...")

    embeddings: Dict[str, List[np.ndarray]] = {word: [] for word in target_words}
    patterns = {word: re.compile(rf"\b{re.escape(word)}\b") for word in target_words}

    for start in range(0, len(sentences), batch_size):
        batch = sentences[start : start + batch_size]
        batch_embeddings = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)

        for sentence, vector in zip(batch, batch_embeddings):
            for word, pattern in patterns.items():
                if pattern.search(sentence):
                    embeddings[word].append(vector)

        processed_sentences = min(start + batch_size, len(sentences))

        averaged_embeddings = {
            word: np.mean(vectors, axis=0) for word, vectors in embeddings.items() if len(vectors) > 0
        }

        points, labels = project_embeddings(averaged_embeddings)
        if labels:
            if len(labels) < 2:
                status.warning("At least two of the chosen words must be observed to plot PCA.")
            else:
                chart.plotly_chart(plot_embeddings(points, labels), use_container_width=True)
                status.info(
                    f"Processed {processed_sentences}/{len(sentences)} sentences; tracking {', '.join(labels)}"
                )
        else:
            status.warning("Selected words have not appeared in the corpus yet.")

        progress.progress(processed_sentences / len(sentences), text="Encoding sentences...")
        time.sleep(refresh_delay)

    st.success("Encoding complete! You can adjust the words and run again.")


def main():
    st.title("Live SentenceTransformer Embedding Visualizer")
    st.write(
        "Encode a public-domain text with a pretrained sentence-transformer and watch your chosen words move "
        "through a PCA projection in real time as matching sentences are processed."
    )

    word_input = st.text_input(
        "Words to track (comma-separated)", value=DEFAULT_WORDS, help="Only words that appear in the corpus will be shown."
    )
    targets = [word.strip().lower() for word in word_input.split(",") if word.strip()]

    corpus_url = st.text_input("Training corpus URL", value=GUTENBERG_URL)

    st.caption("Uses a small excerpt from Project Gutenberg (Alice's Adventures in Wonderland) by default.")

    if st.button("Start training", type="primary"):
        if not targets:
            st.error("Please enter at least one word to track.")
            return
        if not corpus_url.strip():
            st.error("Please provide a valid corpus URL.")
            return
        run_training(targets, corpus_url)
    else:
        st.info("Enter your words and click Start training to begin.")


if __name__ == "__main__":
    main()
