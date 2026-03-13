"""
Cross-lingual duplicate idea detection using Gemini multimodal embeddings + ChromaDB + LLM Judge.
Stage 1 (RAG): gemini-embedding-2-preview finds top candidates via vector similarity.
Stage 2 (Judge): Gemini LLM evaluates candidates for genuine mechanism-level duplication.
"""

import argparse
import json
import os
import time
from pathlib import Path

import requests as http_requests
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import chromadb
import numpy as np
import openpyxl
from google import genai
from google.genai import types

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
TOP_K = 5
RAG_THRESHOLD = 0.55
EMBEDDING_MODEL = "gemini-embedding-2-preview"
EMBEDDING_DIM = 1536
JUDGE_MODEL = "gemini-2.5-flash"

BASE_DIR = Path(__file__).parent
INNOVATIONS_JSON = BASE_DIR / "innovations.json"
STUDENT_XLSX = BASE_DIR / "200 Golden_dataset_2.O.xlsx"
OUTPUT_DIR = BASE_DIR / "output"
CHROMA_DIR = BASE_DIR / "chroma_db"
IMAGE_CACHE_DIR = BASE_DIR / "image_cache"

genai_client = genai.Client(api_key=GEMINI_API_KEY)

JUDGE_PROMPT = """You are a **strict duplicate detector for a student innovation competition**. Your job is to determine if a student's idea is **COPIED or DIRECTLY DERIVED** from an existing innovation.

You must be **extremely conservative** — only flag **genuine duplicates where the mechanism clearly matches**.

---

## Student Submission

* CID: {cid}
* State: {state}
* Theme: {theme}
* Title: {title}
* Problem: {problem}
* Solution: {solution}

---

## CANDIDATE INNOVATIONS (found via similarity search)

{candidates}

---

# TASK

1. Compare the student's idea against each candidate innovation above.
2. Compare the **SPECIFIC solution mechanism**, not just the topic or problem.
3. Only report innovations that clearly use the **same mechanism or implementation**.

---

# CRITICAL RULES FOR SCORING

### 1. Topic similarity ≠ duplication

If both ideas are in the same domain but solve the problem differently:

Example
Student: water monitoring system
Innovation: water purifier

Score: **<50%**

---

### 2. Same problem ≠ duplication

If the **problem is the same but the solution approach differs**, it is NOT duplication.

Example
Student: awareness campaign for plastic
Innovation: plastic recycling machine

Score: **<60%**

---

### 3. Mechanism must match

Duplication only occurs when **both ideas use the same mechanism or technology**.

Example
Student: ultrasonic glasses for blind using vibration alerts
Innovation: smart glasses using ultrasonic sensors and vibration

Score: **75-90%**

---

### 4. Nearly identical idea

If both ideas describe the **same device, same mechanism, and same purpose**:

Score: **85-95%**

---

### 5. Vague student solutions must NOT be flagged

If the student's solution **does not clearly describe a mechanism**, duplication **cannot be confirmed**.

Examples of vague solutions:

* "system to reduce traffic for ambulance"
* "device to help farmers"
* "technology to clean water"

In such cases:

Score: **<50%**

Return **NO_MATCH**.

---

# VERY IMPORTANT

Most student ideas are **unique or vague**.

It is **expected and correct** that most responses return:

NO_MATCH

Do **NOT guess missing details**.
Do **NOT assume mechanisms that the student did not describe.**

Only flag duplication if the **same mechanism is explicitly described**.

---

# OUTPUT FORMAT

If **no match ≥ 80%**, respond with exactly:

NO_MATCH

---

Otherwise respond exactly in this format (only include matches ≥ 80%):

Matched Innovation #1:
Title: <title>
Duplication Score: <percentage>%
URL: <url>
Why duplicate: <one sentence explaining the SPECIFIC overlap in mechanism/approach>
Description: <description>
"""


def load_innovations() -> list[dict]:
    with open(INNOVATIONS_JSON, "r") as f:
        return json.load(f)


def load_student_submissions() -> list[dict]:
    wb = openpyxl.load_workbook(STUDENT_XLSX, read_only=True)
    ws = wb.active
    headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
    col_map = {}
    for idx, h in enumerate(headers):
        if h in ("State", "District", "CID", "Theme", "Language", "Title", "Problem", "Solution"):
            col_map[h] = idx

    submissions = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        record = {}
        for name, idx in col_map.items():
            if idx < len(row):
                record[name] = str(row[idx]) if row[idx] is not None else ""
            else:
                record[name] = ""
        if any(record.get(f) for f in ("Title", "Problem", "Solution")):
            submissions.append(record)
    wb.close()
    return submissions


def innovation_to_sentence(inn: dict) -> str:
    parts = []
    if inn.get("title"):
        parts.append(f"{inn['title']} is an innovation")
    if inn.get("authors"):
        parts.append(f"by {inn['authors']}")
    if inn.get("location"):
        parts.append(f"from {inn['location']}")
    sentence = " ".join(parts) + "."
    if inn.get("description"):
        sentence += f" {inn['description']}"
    return sentence


def student_to_sentence(sub: dict) -> str:
    parts = []
    if sub.get("Title"):
        parts.append(f"{sub['Title']} is a student innovation idea")
    if sub.get("Theme"):
        parts.append(f"in the area of {sub['Theme']}")
    sentence = " ".join(parts) + "." if parts else ""
    if sub.get("Problem"):
        sentence += f" The problem is: {sub['Problem']}."
    if sub.get("Solution"):
        sentence += f" The proposed solution is: {sub['Solution']}."
    return sentence


def download_image(url: str) -> bytes | None:
    IMAGE_CACHE_DIR.mkdir(exist_ok=True)
    safe_name = url.split("/")[-1][:100]
    cache_path = IMAGE_CACHE_DIR / safe_name
    if cache_path.exists():
        return cache_path.read_bytes()
    try:
        resp = http_requests.get(url, timeout=10)
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
            cache_path.write_bytes(resp.content)
            return resp.content
    except Exception:
        pass
    return None


def get_image_mime(url: str) -> str:
    lower = url.lower()
    if lower.endswith(".png"):
        return "image/png"
    return "image/jpeg"


def normalize_embedding(emb: list[float]) -> list[float]:
    arr = np.array(emb)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr.tolist()


def embed_innovation_multimodal(text: str, image_url: str | None) -> list[float]:
    if image_url:
        image_bytes = download_image(image_url)
        if image_bytes:
            try:
                result = genai_client.models.embed_content(
                    model=EMBEDDING_MODEL,
                    contents=[
                        types.Content(
                            parts=[
                                types.Part(text=text),
                                types.Part.from_bytes(
                                    data=image_bytes,
                                    mime_type=get_image_mime(image_url),
                                ),
                            ]
                        )
                    ],
                    config=types.EmbedContentConfig(
                        output_dimensionality=EMBEDDING_DIM,
                    ),
                )
                return normalize_embedding(result.embeddings[0].values)
            except Exception as e:
                print(f"    Multimodal embed failed, falling back to text-only: {e}")

    result = genai_client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=EMBEDDING_DIM,
        ),
    )
    return normalize_embedding(result.embeddings[0].values)


def embed_texts_batch(texts: list[str]) -> list[list[float]]:
    all_embeddings = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        result = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIM,
            ),
        )
        for e in result.embeddings:
            all_embeddings.append(normalize_embedding(e.values))
        if i + batch_size < len(texts):
            time.sleep(0.5)
    return all_embeddings


def get_chroma_client():
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_vector_store(innovations: list[dict]) -> chromadb.Collection:
    chroma_client = get_chroma_client()
    try:
        chroma_client.delete_collection("innovations")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name="innovations",
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"Embedding {len(innovations)} innovations (text + image where available)...")

    documents = []
    metadatas = []
    ids = []
    embeddings = []

    for i, inn in enumerate(innovations):
        text = innovation_to_sentence(inn)
        image_url = inn.get("image_url", "")

        if i % 25 == 0:
            print(f"  [{i}/{len(innovations)}] Embedding...")

        emb = embed_innovation_multimodal(text, image_url if image_url else None)
        embeddings.append(emb)
        documents.append(text)
        metadatas.append({
            "title": inn["title"],
            "description": inn.get("description", "")[:500],
            "url": inn.get("url", ""),
            "authors": inn.get("authors", ""),
            "image_url": image_url or "",
            "idx": i,
        })
        ids.append(f"inn_{i}")

        if (i + 1) % 5 == 0:
            time.sleep(0.3)

    print(f"Adding {len(documents)} innovations to ChromaDB...")
    for i in range(0, len(documents), 50):
        end = min(i + 50, len(documents))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end],
            documents=documents[i:end],
            metadatas=metadatas[i:end],
        )

    print(f"Vector store ready: {collection.count()} innovations indexed.")
    return collection


def load_vector_store() -> chromadb.Collection:
    chroma_client = get_chroma_client()
    collection = chroma_client.get_collection(
        name="innovations",
        embedding_function=None,
    )
    print(f"Loaded existing vector store: {collection.count()} innovations indexed.")
    return collection


# ── Stage 1: RAG retrieval ──────────────────────────────────────────────

def find_candidates(collection, submissions, innovations):
    query_texts = []
    valid_indices = []
    for i, s in enumerate(submissions):
        text = student_to_sentence(s).strip()
        if text:
            query_texts.append(text)
            valid_indices.append(i)

    print(f"Embedding {len(query_texts)} student queries...")
    query_embeddings = embed_texts_batch(query_texts)

    print(f"Querying vector store (threshold={RAG_THRESHOLD})...")
    candidates = []
    for qi in range(0, len(query_embeddings), 50):
        batch_embs = query_embeddings[qi : qi + 50]
        batch_indices = valid_indices[qi : qi + 50]

        batch_results = collection.query(
            query_embeddings=batch_embs,
            n_results=TOP_K,
            include=["metadatas", "distances"],
        )

        for j, vi in enumerate(batch_indices):
            sub = submissions[vi]
            top_sim = 1.0 - batch_results["distances"][j][0] if batch_results["distances"][j] else 0

            if top_sim >= RAG_THRESHOLD:
                matched_innovations = []
                for k in range(len(batch_results["metadatas"][j])):
                    meta = batch_results["metadatas"][j][k]
                    similarity = 1.0 - batch_results["distances"][j][k]
                    if similarity >= RAG_THRESHOLD:
                        inn = innovations[meta["idx"]]
                        matched_innovations.append({
                            "title": inn["title"],
                            "description": inn.get("description", ""),
                            "url": inn.get("url", ""),
                            "authors": inn.get("authors", ""),
                            "rag_score": round(similarity, 4),
                        })

                if matched_innovations:
                    candidates.append({
                        "sub": sub,
                        "matches": matched_innovations,
                        "top_rag_score": round(top_sim, 4),
                    })
                    print(f"  [{vi}] {sub.get('Title','')[:50]} → {len(matched_innovations)} candidates (top: {top_sim:.4f})")

    print(f"\nRAG found {len(candidates)} students with potential candidates.")
    return candidates


# ── Stage 2: LLM Judge ──────────────────────────────────────────────────

def format_candidates_for_judge(matches: list[dict]) -> str:
    parts = []
    for i, m in enumerate(matches, 1):
        parts.append(f"### Innovation #{i}")
        parts.append(f"* Title: {m['title']}")
        parts.append(f"* URL: {m['url']}")
        parts.append(f"* Authors: {m['authors']}")
        parts.append(f"* RAG Similarity: {m['rag_score']}")
        parts.append(f"* Description: {m['description']}")
        parts.append("")
    return "\n".join(parts)


JUDGE_BATCH_JSONL = OUTPUT_DIR / "judge_batch_requests.jsonl"


def build_judge_batch(candidates: list[dict]):
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(JUDGE_BATCH_JSONL, "w", encoding="utf-8") as f:
        for i, cand in enumerate(candidates):
            sub = cand["sub"]
            candidates_text = format_candidates_for_judge(cand["matches"])
            prompt = JUDGE_PROMPT.format(
                cid=sub.get("CID", ""),
                state=sub.get("State", ""),
                theme=sub.get("Theme", ""),
                title=sub.get("Title", ""),
                problem=sub.get("Problem", ""),
                solution=sub.get("Solution", ""),
                candidates=candidates_text,
            )
            request = {
                "key": f"judge_{i}",
                "request": {
                    "contents": [{"parts": [{"text": prompt}]}],
                },
            }
            f.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"Created {JUDGE_BATCH_JSONL} with {len(candidates)} requests.")


def submit_judge_batch() -> str:
    uploaded_file = genai_client.files.upload(
        file=str(JUDGE_BATCH_JSONL),
        config=types.UploadFileConfig(
            display_name="judge-batch-requests",
            mime_type="jsonl",
        ),
    )
    print(f"Uploaded judge batch file: {uploaded_file.name}")

    batch_job = genai_client.batches.create(
        model=JUDGE_MODEL,
        src=uploaded_file.name,
        config={"display_name": "judge-duplicate-detection"},
    )
    print(f"Judge batch job created: {batch_job.name}")
    return batch_job.name


def wait_for_batch(job_name: str):
    completed_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }

    print(f"Polling status for job: {job_name}")
    batch_job = genai_client.batches.get(name=job_name)
    while batch_job.state.name not in completed_states:
        print(f"  State: {batch_job.state.name}")
        time.sleep(30)
        batch_job = genai_client.batches.get(name=job_name)

    print(f"Job finished: {batch_job.state.name}")
    return batch_job


def parse_judge_results(batch_job, candidates: list[dict]):
    results = []

    if batch_job.dest and batch_job.dest.file_name:
        file_content = genai_client.files.download(file=batch_job.dest.file_name)
        raw_lines = file_content.decode("utf-8").strip().split("\n")

        for line in raw_lines:
            item = json.loads(line)
            key = item.get("key", "")
            idx = int(key.split("_")[1]) if key.startswith("judge_") else -1
            if idx < 0 or idx >= len(candidates):
                continue

            cand = candidates[idx]
            sub = cand["sub"]
            response = item.get("response", {})
            output_text = ""
            for candidate in response.get("candidates", []):
                for part in candidate.get("content", {}).get("parts", []):
                    if "text" in part:
                        output_text += part["text"]

            if "NO_MATCH" in output_text or not output_text.strip():
                continue

            results.append({
                "cid": sub.get("CID", ""),
                "state": sub.get("State", ""),
                "theme": sub.get("Theme", ""),
                "title": sub.get("Title", ""),
                "problem": sub.get("Problem", ""),
                "solution": sub.get("Solution", ""),
                "top_rag_score": cand["top_rag_score"],
                "llm_output": output_text.strip(),
            })

    elif batch_job.dest and batch_job.dest.inlined_responses:
        for i, inline_response in enumerate(batch_job.dest.inlined_responses):
            if i >= len(candidates):
                break
            cand = candidates[i]
            sub = cand["sub"]
            if not inline_response.response:
                continue

            output_text = ""
            try:
                output_text = inline_response.response.text or ""
            except AttributeError:
                continue

            if "NO_MATCH" in output_text or not output_text.strip():
                continue

            results.append({
                "cid": sub.get("CID", ""),
                "state": sub.get("State", ""),
                "theme": sub.get("Theme", ""),
                "title": sub.get("Title", ""),
                "problem": sub.get("Problem", ""),
                "solution": sub.get("Solution", ""),
                "top_rag_score": cand["top_rag_score"],
                "llm_output": output_text.strip(),
            })

    return results


def run_judge(candidates: list[dict]):
    print(f"\n--- LLM Judge Stage ({JUDGE_MODEL}) via Batch API ---")
    print(f"Evaluating {len(candidates)} students with RAG candidates...\n")

    build_judge_batch(candidates)
    job_name = submit_judge_batch()
    batch_job = wait_for_batch(job_name)

    if batch_job.state.name != "JOB_STATE_SUCCEEDED":
        print(f"Judge batch failed: {batch_job.state.name}")
        if batch_job.error:
            print(f"Error: {batch_job.error}")
        return []

    results = parse_judge_results(batch_job, candidates)
    print(f"\nJudge confirmed {len(results)} duplicates out of {len(candidates)} candidates.")
    return results


# ── Output ──────────────────────────────────────────────────────────────

def format_report(results):
    lines = []
    lines.append("=" * 80)
    lines.append("DUPLICATE IDEA DETECTION REPORT")
    lines.append(f"Embedding: {EMBEDDING_MODEL} | Judge: {JUDGE_MODEL}")
    lines.append(f"RAG threshold: {RAG_THRESHOLD} | Judge threshold: 80%")
    lines.append(f"Confirmed duplicates: {len(results)}")
    lines.append("=" * 80 + "\n")

    for i, r in enumerate(results, 1):
        lines.append(f"─── Match #{i} ───")
        lines.append(f"  Student: {r['title']}")
        lines.append(f"  CID: {r['cid']} | State: {r['state']} | Theme: {r['theme']}")
        lines.append(f"  Problem: {r['problem']}")
        lines.append(f"  Solution: {r['solution']}")
        lines.append(f"  RAG Score: {r['top_rag_score']}")
        lines.append("")
        lines.append(r["llm_output"])
        lines.append("\n")

    return "\n".join(lines)


# ── CLI ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Duplicate idea detection (RAG + LLM Judge)")
    parser.add_argument(
        "mode",
        choices=["rag", "inference", "judge", "all"],
        help=(
            "rag: build vector store only | "
            "inference: RAG retrieval only (no judge) | "
            "judge: RAG + LLM judge | "
            "all: build store + RAG + judge"
        ),
    )
    args = parser.parse_args()

    innovations = load_innovations()
    print(f"Loaded {len(innovations)} innovations.")

    if args.mode == "rag":
        build_vector_store(innovations)
        print("Vector store built. Run with 'inference' or 'judge' to query.")

    elif args.mode == "inference":
        submissions = load_student_submissions()
        print(f"Loaded {len(submissions)} student submissions.")
        collection = load_vector_store()
        candidates = find_candidates(collection, submissions, innovations)

        OUTPUT_DIR.mkdir(exist_ok=True)
        rag_results = []
        for cand in candidates:
            sub = cand["sub"]
            rag_results.append({
                "cid": sub.get("CID", ""),
                "state": sub.get("State", ""),
                "theme": sub.get("Theme", ""),
                "title": sub.get("Title", ""),
                "problem": sub.get("Problem", ""),
                "solution": sub.get("Solution", ""),
                "top_rag_score": cand["top_rag_score"],
                "llm_output": "\n".join(
                    f"  Candidate: {m['title']} | RAG: {m['rag_score']} | URL: {m['url']}"
                    for m in cand["matches"]
                ),
            })
        report = format_report(rag_results)
        print(report)
        report_path = OUTPUT_DIR / "duplicate_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report saved to: {report_path}")

    elif args.mode == "judge":
        submissions = load_student_submissions()
        print(f"Loaded {len(submissions)} student submissions.")
        collection = load_vector_store()
        candidates = find_candidates(collection, submissions, innovations)
        results = run_judge(candidates)

        OUTPUT_DIR.mkdir(exist_ok=True)
        report = format_report(results)
        print(report)
        report_path = OUTPUT_DIR / "duplicate_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report saved to: {report_path}")
        print(f"Done! {len(results)} confirmed duplicates.")

    elif args.mode == "all":
        submissions = load_student_submissions()
        print(f"Loaded {len(submissions)} student submissions.")
        collection = build_vector_store(innovations)
        candidates = find_candidates(collection, submissions, innovations)
        results = run_judge(candidates)

        OUTPUT_DIR.mkdir(exist_ok=True)
        report = format_report(results)
        print(report)
        report_path = OUTPUT_DIR / "duplicate_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Report saved to: {report_path}")
        print(f"Done! {len(results)} confirmed duplicates.")


if __name__ == "__main__":
    main()
