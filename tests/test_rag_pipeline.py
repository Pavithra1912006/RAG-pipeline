import sys
from unittest.mock import MagicMock

# Mock heavy dependencies before importing main
sys.modules.setdefault("sentence_transformers", MagicMock())
sys.modules.setdefault("openai", MagicMock())
sys.modules.setdefault("pypdf", MagicMock())
sys.modules.setdefault("dotenv", MagicMock())

import numpy as np  # noqa: E402
from main import chunk_text, cosine_similarity  # noqa: E402


def test_chunk_text_basic():
    words = ["word"] * 600
    text = " ".join(words)
    chunks = chunk_text(text, size=500, overlap=50)
    assert len(chunks) >= 2
    assert all(isinstance(c, str) for c in chunks)


def test_chunk_text_small_input():
    text = "hello world"
    chunks = chunk_text(text)
    assert len(chunks) == 1
    assert chunks[0] == "hello world"


def test_cosine_similarity_identical():
    vec = np.array([1.0, 0.0, 0.0])
    corpus = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    scores = cosine_similarity(vec, corpus)
    assert scores[0] == 1.0
    assert scores[1] == 0.0


def test_cosine_similarity_shape():
    query = np.random.rand(384)
    query /= np.linalg.norm(query)
    corpus = np.random.rand(10, 384)
    corpus /= np.linalg.norm(corpus, axis=1, keepdims=True)
    scores = cosine_similarity(query, corpus)
    assert scores.shape == (10,)
