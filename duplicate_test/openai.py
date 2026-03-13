"""
Duplicate idea detection using OpenAI Batch API + prompt interpolation with innovation.json.
Parses Excel locally, submits one request per student as a batch.
"""

import json
import os
import time
from pathlib import Path

import openpyxl
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent.parent / ".env")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

BASE_DIR = Path(__file__).parent
STUDENT_XLSX = BASE_DIR / "200 Golden_dataset_2.O.xlsx"
OUTPUT_DIR = BASE_DIR / "output"
BATCH_JSONL = OUTPUT_DIR / "batch_requests.jsonl"
INNOVATION_JSON = BASE_DIR / "innovations.json"

PROMPT_TEMPLATE = """
You are a **strict duplicate detector for a student innovation competition**. Your job is to determine if a student's idea is **COPIED or DIRECTLY DERIVED** from an existing innovation.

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

with open(INNOVATION_JSON, "r") as f:
    innovation_json_file_data = json.load(f)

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
                "custom_id": f"student_{i}",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": "gpt-5.4",
                    "input": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ]
                },
            }
            f.write(json.dumps(request, ensure_ascii=False) + "\n")
    print(f"Created {BATCH_JSONL} with {len(submissions)} requests.")


def submit_batch() -> str:
    batch_file = client.files.create(
        file=open(BATCH_JSONL, "rb"),
        purpose="batch",
    )
    print(f"Uploaded batch file: {batch_file.id}")

    batch = client.batches.create(
        input_file_id=batch_file.id,
        endpoint="/v1/responses",
        completion_window="24h",
    )
    print(f"Batch created: {batch.id}")
    return batch.id


def wait_for_batch(batch_id: str):
    while True:
        batch = client.batches.retrieve(batch_id)
        status = batch.status
        completed = batch.request_counts.completed
        total = batch.request_counts.total
        failed = batch.request_counts.failed
        print(f"  Status: {status} | {completed}/{total} completed, {failed} failed")

        if status in ("completed", "failed", "expired", "cancelled"):
            return batch
        time.sleep(30)


def parse_results(batch):
    if not batch.output_file_id:
        print("No output file — batch may have failed.")
        return

    content = client.files.content(batch.output_file_id)
    raw_lines = content.text.strip().split("\n")

    submissions = load_student_submissions()
    results = []

    for line in raw_lines:
        item = json.loads(line)
        custom_id = item["custom_id"]
        idx = int(custom_id.split("_")[1])
        sub = submissions[idx]

        response_body = item.get("response", {}).get("body", {})
        output_text = ""
        for block in response_body.get("output", []):
            if block.get("type") == "message":
                for part in block.get("content", []):
                    if part.get("type") == "output_text":
                        output_text += part.get("text", "")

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
    report_lines.append("DUPLICATE IDEA DETECTION REPORT (OpenAI Batch)")
    report_lines.append(f"Matches found: {len(results)}")
    report_lines.append("SHOWING MATCHES (75%+) only")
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

    report_path = OUTPUT_DIR / "duplicate_report_openai.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report saved to: {report_path}")
    print(f"Total matches: {len(results)}")


def main():
    submissions = load_student_submissions()
    print(f"Loaded {len(submissions)} student submissions.")

    create_batch_jsonl(submissions)

    batch_id = submit_batch()

    print("Waiting for batch to complete...")
    batch = wait_for_batch(batch_id)

    if batch.status == "completed":
        parse_results(batch)
    else:
        print(f"Batch ended with status: {batch.status}")
        if batch.errors:
            print(f"Errors: {batch.errors}")


if __name__ == "__main__":
    main()
