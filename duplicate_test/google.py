"""
Duplicate idea detection using Gemini Batch API + Prompt interpolation with innovation.json.
Uploads innovations.json to a File Search store, submits batch job for all students.
"""

import json
import time
import os
from pathlib import Path

import openpyxl
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from google import genai
from google.genai import types

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

MODEL = "gemini-3-flash-preview"
BASE_DIR = Path(__file__).parent
INNOVATIONS_JSON = BASE_DIR / "innovations.json"
STUDENT_XLSX = BASE_DIR / "200 Golden_dataset_2.O.xlsx"
OUTPUT_DIR = BASE_DIR / "output"
BATCH_JSONL = OUTPUT_DIR / "batch_requests_google.jsonl"

PROMPT_TEMPLATE = """You are a **strict duplicate detector for a student innovation competition**. Your job is to determine if a student's idea is **COPIED or DIRECTLY DERIVED** from an existing innovation.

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

## INNOVATION_FROM_WEBSITE

{innovation_file}

---

# TASK

1. Search the INNOVATION_FROM_WEBSITE for existing innovations related to this student's idea.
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

Otherwise respond exactly in this format:

Matched Innovation #1:
Title: <title>
Duplication Score: <percentage>%
URL: <url>
Why duplicate: <one sentence explaining the SPECIFIC overlap in mechanism/approach>
Description: <description>

Matched Innovation #2:
Title: <title>
Duplication Score: <percentage>%
URL: <url>
Why duplicate: <one sentence explaining the SPECIFIC overlap in mechanism/approach>
Description: <description>

Matched Innovation #3:
Title: <title>
Duplication Score: <percentage>%
URL: <url>
Why duplicate: <one sentence explaining the SPECIFIC overlap in mechanism/approach>
Description: <description>
"""

INNOVATION_JSON = BASE_DIR / "innovations.json"

with open(INNOVATION_JSON, "r") as f:
    innovation_json_file_data = json.load(f)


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

def create_batch_jsonl(submissions: list[dict]):
    OUTPUT_DIR.mkdir(exist_ok=True)
    with open(BATCH_JSONL, "w", encoding="utf-8") as f:
        for i, sub in enumerate(submissions):
            prompt = PROMPT_TEMPLATE.format(
                cid=sub.get("CID", ""),
                state=sub.get("State", ""),
                theme=sub.get("Theme", ""),
                title=sub.get("Title", ""),
                problem=sub.get("Problem", ""),
                solution=sub.get("Solution", ""),
                innovation_file=json.dumps(innovation_json_file_data, indent=2)
            )
            request = {
                "key": f"student_{i}",
                "request": {
                    "contents": [
                        {"parts": [{"text": prompt}]}
                    ]
                },
            }
            f.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"Created {BATCH_JSONL} with {len(submissions)} requests.")


def submit_batch() -> str:
    uploaded_file = client.files.upload(
        file=str(BATCH_JSONL),
        config=types.UploadFileConfig(
            display_name="batch-requests-google",
            mime_type="jsonl",
        ),
    )
    print(f"Uploaded batch file: {uploaded_file.name}")

    batch_job = client.batches.create(
        model=MODEL,
        src=uploaded_file.name,
        config={"display_name": "duplicate-detection-batch"},
    )
    print(f"Batch job created: {batch_job.name}")
    return batch_job.name


def wait_for_batch(job_name: str):
    completed_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }

    print(f"Polling status for job: {job_name}")
    batch_job = client.batches.get(name=job_name)
    while batch_job.state.name not in completed_states:
        print(f"  State: {batch_job.state.name}")
        time.sleep(30)
        batch_job = client.batches.get(name=job_name)

    print(f"Job finished: {batch_job.state.name}")
    return batch_job


def parse_results(batch_job, submissions: list[dict]):
    results = []

    if batch_job.dest and batch_job.dest.file_name:
        file_content = client.files.download(file=batch_job.dest.file_name)
        raw_lines = file_content.decode("utf-8").strip().split("\n")

        for line in raw_lines:
            item = json.loads(line)
            key = item.get("key", "")
            idx = int(key.split("_")[1]) if key.startswith("student_") else -1
            if idx < 0 or idx >= len(submissions):
                continue

            sub = submissions[idx]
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
                "llm_output": output_text.strip(),
            })

    elif batch_job.dest and batch_job.dest.inlined_responses:
        for i, inline_response in enumerate(batch_job.dest.inlined_responses):
            if i >= len(submissions):
                break
            sub = submissions[i]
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
                "llm_output": output_text.strip(),
            })

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("DUPLICATE IDEA DETECTION REPORT (Google Batch + File Search)")
    report_lines.append(f"Model: {MODEL}")
    report_lines.append(f"Matches found: {len(results)}")
    report_lines.append("SHOWING MATCHES (80%+) only")
    report_lines.append("=" * 80 + "\n")

    for i, r in enumerate(results, 1):
        report_lines.append(f"─── Match #{i} ───")
        report_lines.append(f"  Student: {r['title']}")
        report_lines.append(f"  CID: {r['cid']} | State: {r['state']} | Theme: {r['theme']}")
        report_lines.append(f"  Problem: {r['problem']}")
        report_lines.append(f"  Solution: {r['solution']}")
        report_lines.append("")
        report_lines.append(r["llm_output"])
        report_lines.append("\n")

    report = "\n".join(report_lines)

    report_path = OUTPUT_DIR / "duplicate_report_google.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report saved to: {report_path}")
    print(f"Total matches: {len(results)}")


def main():
    submissions = load_student_submissions()
    print(f"Loaded {len(submissions)} student submissions.")

    create_batch_jsonl(submissions)

    job_name = submit_batch()

    batch_job = wait_for_batch(job_name)

    if batch_job.state.name == "JOB_STATE_SUCCEEDED":
        parse_results(batch_job, submissions)
    else:
        print(f"Batch ended with state: {batch_job.state.name}")
        if batch_job.error:
            print(f"Error: {batch_job.error}")

if __name__ == "__main__":
    main()
