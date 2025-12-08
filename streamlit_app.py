import re
import time
from typing import List, Tuple

import numpy as np
import plotly.express as px
import requests
import streamlit as st
from gensim.models.doc2vec import Doc2Vec, TaggedDocument
from sklearn.decomposition import PCA


GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/11/pg11.txt"  # Alice's Adventures in Wonderland
DEFAULT_WORDS = "alice, rabbit, queen, wonderland, time, cat"


@st.cache_data(show_spinner=False)
def fetch_corpus() -> str:
    """Download a small public-domain text to use for training."""
    try:
        response = requests.get(GUTENBERG_URL, timeout=10)
        response.raise_for_status()
        return response.text
    except requests.RequestException:
        # Fallback excerpt keeps the demo functional without a network connection
        return """
        Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it.
        So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies.
        The Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on. Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it.
        """


def preprocess(text: str) -> List[List[str]]:
    """Tokenize the text into simple, lowercased documents for Doc2Vec."""
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    tokens = [tok for tok in cleaned.split() if tok.isalpha()]
    # Break tokens into short pseudo-sentences
    window = 40
    documents: List[TaggedDocument] = []
    for i in range(0, len(tokens), window):
        chunk = tokens[i : i + window]
        if chunk:
            documents.append(TaggedDocument(words=chunk, tags=[f"doc_{i // window}"]))
    return documents


def prepare_model(documents: List[TaggedDocument]) -> Doc2Vec:
    model = Doc2Vec(
        vector_size=16,
        min_count=2,
        window=5,
        negative=5,
        sample=1e-3,
        dm=1,
        workers=1,
        epochs=1,  # we train manually per epoch
    )
    model.build_vocab(documents)
    return model


def project_words(model: Doc2Vec, target_words: List[str]) -> Tuple[np.ndarray, List[str]]:
    available = [word for word in target_words if word in model.wv]
    if len(available) < 2:
        return np.empty((0, 2)), available

    vectors = np.stack([model.wv[word] for word in available])
    pca = PCA(n_components=2)
    projected = pca.fit_transform(vectors)
    return projected, available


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


def run_training(target_words: List[str], epochs: int = 20, refresh_delay: float = 0.5):
    raw_text = fetch_corpus()
    documents = preprocess(raw_text)
    model = prepare_model(documents)

    status = st.empty()
    chart = st.empty()
    progress = st.progress(0.0, text="Building vocabulary...")

    for epoch in range(epochs):
        model.train(documents, total_examples=model.corpus_count, epochs=1)
        progress.progress((epoch + 1) / epochs, text=f"Training epoch {epoch + 1}/{epochs}")

        points, labels = project_words(model, target_words)
        if labels:
            if len(labels) < 2:
                status.warning("At least two of the chosen words must appear in the corpus to plot PCA.")
            else:
                chart.plotly_chart(plot_embeddings(points, labels), use_container_width=True)
                status.info(f"Epoch {epoch + 1}: tracking {', '.join(labels)}")
        else:
            status.warning("None of the selected words were found in the corpus yet.")

        time.sleep(refresh_delay)

    st.success("Training complete! You can adjust the words and run again.")


def main():
    st.title("Live Doc2Vec Embedding Visualizer")
    st.write(
        "Train a lightweight Doc2Vec model on a public-domain text and watch your chosen words move "
        "through a PCA projection in real time."
    )

    word_input = st.text_input(
        "Words to track (comma-separated)", value=DEFAULT_WORDS, help="Only words that appear in the corpus will be shown."
    )
    targets = [word.strip().lower() for word in word_input.split(",") if word.strip()]

    st.caption("Uses a small excerpt from Project Gutenberg (Alice's Adventures in Wonderland).")

    if st.button("Start training", type="primary"):
        if not targets:
            st.error("Please enter at least one word to track.")
            return
        run_training(targets)
    else:
        st.info("Enter your words and click Start training to begin.")


if __name__ == "__main__":
    main()
