# Duplicate Idea Detection

Compares student innovation submissions (multilingual) against NIF innovations database (English) to find potential duplicates.

## Data

- `innovations.json` — 326 NIF innovations (English, with URLs)
- `200 Golden_dataset_2.O.xlsx` — Student submissions (Tamil, Kannada, Hindi, Telugu, Malayalam, English)

## Scripts

### rag.py — Text-only RAG + LLM Judge

Uses `gemini-embedding-001` for text embeddings + ChromaDB + Gemini Batch API judge.
Best accuracy for cross-lingual duplicate detection.

```
uv run python rag.py rag          # Build vector store only
uv run python rag.py inference    # RAG retrieval only (no LLM judge)
uv run python rag.py judge        # RAG + LLM judge (batch)
uv run python rag.py all          # Build store + RAG + judge
```

### rag_text_image.py — Multimodal RAG + LLM Judge

Uses `gemini-embedding-2-preview` for text+image embeddings. Same CLI as rag.py.

```
uv run python rag_text_image.py rag
uv run python rag_text_image.py inference
uv run python rag_text_image.py judge
uv run python rag_text_image.py all
```

### google.py — Gemini Batch API + Prompt Interpolation

Sends each student submission to Gemini with full innovations.json interpolated in the prompt. Uses Batch API.

```
uv run -m google
```

### openai.py — OpenAI Batch API + Prompt Interpolation

Same approach as google.py but using OpenAI's Batch API.

```
uv run -m openai
```

## Output

All reports are written to `output/duplicate_report.txt`.

## Environment

Requires `.env` in the project root with:

```
GEMINI_API_KEY=...
OPENAI_API_KEY=...
```
