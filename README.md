# RAG Pipeline — PDF Knowledge Base with Cosine Similarity

End-to-end Retrieval-Augmented Generation (RAG) pipeline that uses any PDF as a knowledge base and retrieves relevant chunks via cosine similarity.

## Architecture

```
PDF → Text Extraction → Chunking → Embeddings (sentence-transformers)
                                          ↓
Query → Embed → Cosine Similarity → Top-K Chunks → GPT-3.5-turbo → Answer
```

## Setup

```bash
pip install -r requirements.txt
```

Add your OpenAI key to `.env`:
```
OPENAI_API_KEY=your_key_here
```

## Usage

### Python script
```bash
python main.py path/to/your.pdf
```
Then type questions at the prompt.

### Jupyter Notebook
```bash
jupyter notebook rag_pipeline.ipynb
```
Set `PDF_PATH` in the notebook and run all cells.

## Key Design Choices

| Component | Choice | Reason |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` | Fast, lightweight, strong semantic quality |
| Similarity | Cosine (dot product on L2-normalised vectors) | Standard for semantic search |
| Chunking | Word-level sliding window (500 words, 50 overlap) | Preserves context at boundaries |
| LLM | GPT-3.5-turbo | Cost-effective for Q&A |

## Files

```
├── main.py                # CLI entry point + pipeline logic
├── rag_pipeline.ipynb     # Step-by-step notebook
├── requirements.txt
├── .env                   # API key (not committed)
└── .gitignore
```
