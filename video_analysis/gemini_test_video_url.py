"""
 youtube url
    |
    v
 gemini model (direct video url, 1 FPS)
    |
    v
 structure output
 {
    "problem": str,
    "solution": str
 }
"""

import csv
import json
import os
import re

import yt_dlp
from google import genai
from google.genai import types

PRICING = {
    "gemini-2.5-pro": {
        "input_per_million": 1.25,
        "output_per_million": 10.00,
        "thinking_per_million": 10.00,
    }
}

OUTPUT_DIR = "output_google_2.5_video_url"
USD_TO_INR = 87.0


def get_video_title(youtube_url: str) -> str:
    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    title = info.get("title", "untitled")
    return re.sub(r'[\\/*?:"<>|]', "", title).strip()


def get_video_duration_from_url(youtube_url: str) -> float:
    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    return float(info.get("duration", 0))


def load_prompt(prompt_path: str = "prompt.md") -> str:
    with open(prompt_path, "r") as f:
        return f.read()


def process_using_gemini(youtube_url: str):
    client = genai.Client()

    prompt = load_prompt()

    video_part = types.Part(
        file_data=types.FileData(file_uri=youtube_url),
        video_metadata=types.VideoMetadata(fps=1),
    )

    generate_content_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=types.Schema(
            type=types.Type.OBJECT,
            required=["audit_status", "content"],
            properties={
                "audit_status": types.Schema(
                    type=types.Type.STRING,
                ),
                "content": types.Schema(
                    type=types.Type.OBJECT,
                    required=["problem_statement", "solution_statement"],
                    properties={
                        "theme": types.Schema(
                            type=types.Type.STRING,
                        ),
                        "focus_area": types.Schema(
                            type=types.Type.STRING,
                        ),
                        "title": types.Schema(
                            type=types.Type.STRING,
                        ),
                        "problem_statement": types.Schema(
                            type=types.Type.STRING,
                        ),
                        "solution_statement": types.Schema(
                            type=types.Type.STRING,
                        ),
                    }
                )
            }
        )
    )

    response = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=[
            prompt,
            video_part,
        ],
        config=generate_content_config
    )

    return response


def save_result(response, youtube_url: str, project_path: str):
    parsed = response.parsed
    usage = response.usage_metadata

    duration_sec = get_video_duration_from_url(youtube_url)
    audio_duration_min = round(duration_sec / 60.0, 2)

    folder_name = os.path.basename(project_path)
    snake_title = re.sub(r'\s+', '_', folder_name.strip().lower())
    snake_title = re.sub(r'[^a-z0-9_]', '', snake_title)

    result = {
        "response": parsed,
        "token_usage": {
            "provider": "google",
            "model_name": "gemini-2.5-pro",
            "input_tokens": usage.prompt_token_count,
            "output_tokens": usage.candidates_token_count,
            "thinking_tokens": usage.thoughts_token_count,
            "total_tokens": usage.total_token_count,
            "audio_duration_min": audio_duration_min,
        },
    }

    filepath = os.path.join(project_path, f"{snake_title}.json")
    with open(filepath, "w") as f:
        json.dump(result, f, indent=2)

    return filepath


def generate_tsv():
    rows = []
    for folder in sorted(os.listdir(OUTPUT_DIR)):
        folder_path = os.path.join(OUTPUT_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        json_files = [f for f in os.listdir(folder_path) if f.endswith(".json")]
        if not json_files:
            continue

        with open(os.path.join(folder_path, json_files[0]), "r") as f:
            data = json.load(f)

        usage = data.get("token_usage", {})
        model = "gemini-2.5-pro"
        prices = PRICING[model]

        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        thinking_tokens = usage.get("thinking_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)
        audio_duration_min = usage.get("audio_duration_min", 0)

        input_cost = (input_tokens / 1_000_000) * prices["input_per_million"]
        output_cost = (output_tokens / 1_000_000) * prices["output_per_million"]
        thinking_cost = (thinking_tokens / 1_000_000) * prices["thinking_per_million"]
        total_cost = input_cost + output_cost + thinking_cost
        total_cost_inr = total_cost * USD_TO_INR

        video_name = re.sub(r'\s+', '_', folder.strip().lower())
        video_name = re.sub(r'[^a-z0-9_]', '', video_name)

        rows.append({
            "video_name": video_name,
            "provider": "google",
            "model_name": model,
            "video_duration_min": audio_duration_min,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thinking_tokens": thinking_tokens,
            "total_tokens": total_tokens,
            "input_cost_usd": round(input_cost, 2),
            "output_cost_usd": round(output_cost, 2),
            "thinking_cost_usd": round(thinking_cost, 2),
            "total_cost_usd": round(total_cost, 2),
            "total_cost_inr": round(total_cost_inr, 2),
        })

    if not rows:
        print("No data found")
        return

    tsv_path = os.path.join(OUTPUT_DIR, "cost_report.tsv")
    fieldnames = list(rows[0].keys())
    with open(tsv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    print(f"TSV saved to: {tsv_path}")
    print(f"Total videos: {len(rows)}")
    total = sum(r["total_cost_usd"] for r in rows)
    print(f"Total cost: ${total:.4f}")


youtube_urls = [
    "https://youtu.be/1wfgFzCb3_Q?si=NUC1qGIVd_kydxmc",
    "https://www.youtube.com/watch?v=KzkzhsoWTr0",
    "https://www.youtube.com/watch?v=oEgOKu3ivlg",
    "https://youtu.be/wplGJzKzuF8?si=hjjn8Cgxm3euDUA1",
    "https://youtu.be/GBhVxRTroCk",
    "https://youtu.be/1wfgFzCb3_Q?si=NUC1qGIVd_kydxmc",
    "https://youtu.be/q_UiMM5E6CU",
    "https://youtu.be/2CUupTcOuWs?si=lXF00FnZdpJJmM-2",
    "https://youtu.be/JkzKuKbb9Qg",
]

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for youtube_url in youtube_urls:
        try:
            title = get_video_title(youtube_url)
            project_path = os.path.join(OUTPUT_DIR, title)
            os.makedirs(project_path, exist_ok=True)
            print(f"Processing: {title}")
            response = process_using_gemini(youtube_url)
            filepath = save_result(response, youtube_url, project_path)
            print(f"Saved to: {filepath}")
        except Exception as e:
            print(f"SKIPPED {youtube_url}: {e}")

    generate_tsv()
