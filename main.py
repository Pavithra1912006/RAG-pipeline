import os
import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + size]))
        i += size - overlap
    return chunks


def embed(texts: list[str], model: SentenceTransformer) -> np.ndarray:
    return model.encode(texts, normalize_embeddings=True)


def cosine_similarity(query_vec: np.ndarray, corpus_vecs: np.ndarray) -> np.ndarray:
    # Both are already L2-normalised, so dot product == cosine similarity
    return corpus_vecs @ query_vec


def retrieve(query: str, chunks: list[str], corpus_vecs: np.ndarray,
             model: SentenceTransformer, top_k: int = TOP_K) -> list[str]:
    query_vec = embed([query], model)[0]
    scores = cosine_similarity(query_vec, corpus_vecs)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]


def generate_answer(query: str, context_chunks: list[str]) -> str:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    context = "\n\n".join(context_chunks)
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Answer the question using only the provided context. Be concise."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
    )
    return response.choices[0].message.content


def build_pipeline(pdf_path: str):
    print("Loading PDF...")
    text = load_pdf(pdf_path)

    print("Chunking text...")
    chunks = chunk_text(text)
    print(f"  → {len(chunks)} chunks created")

    print("Embedding chunks...")
    model = SentenceTransformer(EMBED_MODEL)
    corpus_vecs = embed(chunks, model)

    return chunks, corpus_vecs, model


def ask(query: str, chunks: list[str], corpus_vecs: np.ndarray, model: SentenceTransformer) -> str:
    context_chunks = retrieve(query, chunks, corpus_vecs, model)
    return generate_answer(query, context_chunks)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    chunks, corpus_vecs, embed_model = build_pipeline(pdf_path)

    print("\nRAG pipeline ready. Type 'quit' to exit.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if query:
            answer = ask(query, chunks, corpus_vecs, embed_model)
            print(f"Answer: {answer}\n")
