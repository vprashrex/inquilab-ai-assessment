import base64
import csv
import json
import os
import random
import re
import subprocess
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from openai import OpenAI
from PIL import Image
import yt_dlp

PRICING = {
    "gpt-4o-mini-transcribe": {
        "per_minute": 0.003,
    },
    "gpt-4o-mini": {
        "input_per_million": 0.15,
        "output_per_million": 0.60,
    },
}

USD_TO_INR = 87.0
OUTPUT_DIR = "output_openai_4o_mini"


def get_video_title(youtube_url: str) -> str:
    with yt_dlp.YoutubeDL({"quiet": True}) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    title = info.get("title", "untitled")
    return re.sub(r'[\\/*?:"<>|]', "", title).strip()


def get_video_duration(video_path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", video_path],
        capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


def get_audio_duration(audio_path: str) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
        capture_output=True, text=True,
    )
    info = json.loads(result.stdout)
    return float(info["format"]["duration"])


def is_bright_enough(image_path: str, threshold: int = 40) -> bool:
    img = Image.open(image_path).convert("L")
    pixels = list(img.get_flattened_data())
    mean_brightness = sum(pixels) / len(pixels)
    return mean_brightness > threshold


def extract_frame(video_path: str, timestamp: float, output_path: str):
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(timestamp), "-i", video_path,
         "-frames:v", "1", "-q:v", "2", output_path],
        capture_output=True,
    )


def get_snapshots_and_audio(youtube_url: str, output_dir: str = OUTPUT_DIR) -> str:
    title = get_video_title(youtube_url)
    sub_dir = os.path.join(output_dir, title)
    os.makedirs(sub_dir, exist_ok=True)

    video_path = os.path.join(sub_dir, "video.mp4")
    ydl_opts = {
        "format": "mp4",
        "outtmpl": video_path,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])

    audio_path = os.path.join(sub_dir, "audio.mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-vn", "-acodec", "libmp3lame",
         "-q:a", "2", audio_path],
        capture_output=True,
    )

    duration = get_video_duration(video_path)
    margin = duration * 0.05
    snapshots = []
    max_attempts = 30

    for _ in range(max_attempts):
        if len(snapshots) >= 3:
            break
        ts = random.uniform(margin, duration - margin)
        frame_path = os.path.join(sub_dir, f"snapshot_{len(snapshots)}.jpg")
        extract_frame(video_path, ts, frame_path)
        if os.path.exists(frame_path) and is_bright_enough(frame_path):
            snapshots.append(frame_path)

    if len(snapshots) < 3:
        raise RuntimeError(f"Could only find {len(snapshots)} non-dark frames after {max_attempts} attempts")

    os.remove(video_path)
    return sub_dir


def load_prompt(prompt_path: str = "prompt.md") -> str:
    with open(prompt_path, "r") as f:
        return f.read()


def encode_image_base64(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def transcribe_audio(client: OpenAI, audio_path: str) -> dict:
    with open(audio_path, "rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="gpt-4o-mini-transcribe",
            file=audio_file,
        )
    return transcription


def process_using_openai(project_path: str):
    client = OpenAI()

    audio_path = os.path.join(project_path, "audio.mp3")
    audio_duration_min = get_audio_duration(audio_path) / 60.0

    print(f"Transcribing audio ({audio_duration_min:.1f} min)...")
    transcription = transcribe_audio(client, audio_path)
    transcript_text = transcription.text
    print(f"Transcription done: {len(transcript_text)} chars")

    snapshot_files = sorted([
        f for f in os.listdir(project_path)
        if f.startswith("snapshot_") and f.endswith(".jpg")
    ])

    prompt = load_prompt()
    prompt_with_transcript = f"{prompt}\n\n## AUDIO TRANSCRIPT\n\n{transcript_text}"

    content_parts = [{"type": "input_text", "text": prompt_with_transcript}]
    for snapshot_file in snapshot_files:
        filepath = os.path.join(project_path, snapshot_file)
        b64 = encode_image_base64(filepath)
        content_parts.append({
            "type": "input_image",
            "image_url": f"data:image/jpeg;base64,{b64}",
        })

    response = client.responses.create(
        model="gpt-4o-mini",
        input=[{"role": "user", "content": content_parts}],
        text={
            "format": {
                "type": "json_schema",
                "name": "evaluation_output",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "audit_status": {"type": "string"},
                        "content": {
                            "type": "object",
                            "properties": {
                                "theme": {"type": "string"},
                                "focus_area": {"type": "string"},
                                "title": {"type": "string"},
                                "problem_statement": {"type": "string"},
                                "solution_statement": {"type": "string"},
                            },
                            "required": ["theme", "focus_area", "title", "problem_statement", "solution_statement"],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["audit_status", "content"],
                    "additionalProperties": False,
                },
            }
        },
    )

    parsed = json.loads(response.output_text)
    usage = response.usage

    return {
        "parsed": parsed,
        "usage": {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
        },
        "transcribe_usage": {
            "audio_duration_min": round(audio_duration_min, 2),
        },
    }


def save_result(result: dict, project_path: str):
    folder_name = os.path.basename(project_path)
    snake_title = re.sub(r'\s+', '_', folder_name.strip().lower())
    snake_title = re.sub(r'[^a-z0-9_]', '', snake_title)

    output = {
        "response": result["parsed"],
        "token_usage": {
            "provider": "openai",
            "model_name": ["gpt-4o-mini-transcribe", "gpt-4o-mini"],
            "input_tokens": result["usage"]["input_tokens"],
            "output_tokens": result["usage"]["output_tokens"],
            "total_tokens": result["usage"]["total_tokens"],
            "audio_duration_min": result["transcribe_usage"]["audio_duration_min"],
        },
    }

    filepath = os.path.join(project_path, f"{snake_title}.json")
    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)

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
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        total_tokens = usage.get("total_tokens", 0)
        audio_duration_min = usage.get("audio_duration_min", 0)

        transcribe_cost = audio_duration_min * PRICING["gpt-4o-mini-transcribe"]["per_minute"]
        input_cost = (input_tokens / 1_000_000) * PRICING["gpt-4o-mini"]["input_per_million"]
        output_cost = (output_tokens / 1_000_000) * PRICING["gpt-4o-mini"]["output_per_million"]
        total_cost = transcribe_cost + input_cost + output_cost
        total_cost_inr = total_cost * USD_TO_INR

        video_name = re.sub(r'\s+', '_', folder.strip().lower())
        video_name = re.sub(r'[^a-z0-9_]', '', video_name)

        rows.append({
            "video_name": video_name,
            "provider": "openai",
            "model_name": "gpt-4o-mini-transcribe + gpt-4o-mini",
            "audio_duration_min": audio_duration_min,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "thinking_tokens": 0,
            "total_tokens": total_tokens,
            "transcribe_cost_usd": round(transcribe_cost, 6),
            "input_cost_usd": round(input_cost, 6),
            "output_cost_usd": round(output_cost, 6),
            "thinking_cost_usd": 0,
            "total_cost_usd": round(total_cost, 6),
            "total_cost_inr": round(total_cost_inr, 4),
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
    for youtube_url in youtube_urls:
        try:
            project_path = get_snapshots_and_audio(youtube_url)
            result = process_using_openai(project_path)
            filepath = save_result(result, project_path)
            print(f"Saved to: {filepath}")
        except Exception as e:
            print(f"SKIPPED {youtube_url}: {e}")

    generate_tsv()
