import os
import json
import uuid
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import httpx
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="VangelClip API", version="1.0.0")

ALLOWED_ORIGINS = os.getenv(
    "ALLOWED_ORIGINS",
    "https://contentclip-app-w2hf.vercel.app,http://localhost:3000"
).split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")
SUPADATA_API_KEY = os.getenv("SUPADATA_API_KEY", "")

TEMP_DIR = Path(tempfile.gettempdir()) / "vangelclip"
TEMP_DIR.mkdir(exist_ok=True)

# ──────────────────────────────────────
# MODELS
# ──────────────────────────────────────

class ClipRequest(BaseModel):
    videoUrl: str
    videoUrl2: Optional[str] = ""
    dualMode: Optional[bool] = False
    userId: str
    userEmail: Optional[str] = ""
    numClips: Optional[int] = 5
    timeStart: Optional[int] = 0
    timeEnd: Optional[int] = 300
    category: Optional[str] = "gospel"
    prompt: Optional[str] = ""
    creditsNeeded: Optional[int] = 5
    creditsRemaining: Optional[int] = 0
    plan: Optional[str] = "free"

class ClipResponse(BaseModel):
    success: bool
    clips: list
    credits_used: int
    credits_remaining: int
    error: Optional[str] = None

# ──────────────────────────────────────
# HEALTH CHECK
# ──────────────────────────────────────

@app.get("/")
async def health():
    yt_dlp_ok = False
    ffmpeg_ok = False
    try:
        result = subprocess.run(
            ["yt-dlp", "--version"],
            capture_output=True, text=True, timeout=5
        )
        yt_dlp_ok = result.returncode == 0
    except Exception:
        pass
    try:
        result = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True, text=True, timeout=5
        )
        ffmpeg_ok = result.returncode == 0
    except Exception:
        pass

    return {
        "status": "ok",
        "service": "VangelClip API",
        "version": "1.0.0",
        "yt_dlp": yt_dlp_ok,
        "ffmpeg": ffmpeg_ok,
    }

# ──────────────────────────────────────
# DOWNLOAD AUDIO
# ──────────────────────────────────────

def download_audio(video_url: str, output_path: str, max_duration: int = 300) -> str:
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--extract-audio",
        "--audio-format", "mp3",
        "--audio-quality", "64K",
        "--no-warnings",
        "--quiet",
        "--output", output_path,
    ]

    if max_duration > 0:
        cmd.extend(["--download-sections", f"*0-{max_duration}"])

    cmd.append(video_url)

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
    )

    if result.returncode != 0:
        raise Exception(f"Download failed: {result.stderr[:200]}")

    final_path = output_path
    if not os.path.exists(final_path):
        for ext in [".mp3", ".m4a", ".webm", ".opus"]:
            alt = output_path.rsplit(".", 1)[0] + ext
            if os.path.exists(alt):
                final_path = alt
                break

    if not os.path.exists(final_path):
        raise Exception("Audio file not found after download")

    return final_path

# ──────────────────────────────────────
# TRANSCRIBE WITH WHISPER
# ──────────────────────────────────────

async def transcribe_audio(audio_path: str) -> dict:
    async with httpx.AsyncClient(timeout=120) as client:
        with open(audio_path, "rb") as f:
            response = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={
                    "Authorization": f"Bearer {OPENAI_API_KEY}",
                },
                files={
                    "file": ("audio.mp3", f, "audio/mpeg"),
                },
                data={
                    "model": "whisper-1",
                    "response_format": "verbose_json",
                    "timestamp_granularities[]": "segment",
                },
            )

    if response.status_code != 200:
        raise Exception(f"Whisper error: {response.text[:200]}")

    data = response.json()
    return {
        "text": data.get("text", ""),
        "segments": data.get("segments", []),
    }

# ──────────────────────────────────────
# GET TRANSCRIPT (FALLBACK TO CAPTIONS)
# ──────────────────────────────────────

async def get_transcript_supadata(video_url: str) -> dict:
    video_id = ""
    if "youtu.be/" in video_url:
        video_id = video_url.split("youtu.be/")[1].split("?")[0].split("&")[0]
    elif "v=" in video_url:
        video_id = video_url.split("v=")[1].split("&")[0]

    if not video_id:
        return {"text": "", "segments": []}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                f"https://api.supadata.ai/v1/youtube/transcript?videoId={video_id}&lang=en",
                headers={"x-api-key": SUPADATA_API_KEY},
            )

        if response.status_code == 200:
            data = response.json()
            content = data.get("content", [])
            if content:
                segments = []
                for item in content:
                    start = float(item.get("offset", 0)) / 1000
                    duration = float(item.get("duration", 0)) / 1000
                    segments.append({
                        "start": start,
                        "end": start + duration,
                        "text": item.get("text", ""),
                    })

                full_text = " ".join(s["text"] for s in segments)
                return {"text": full_text, "segments": segments}
    except Exception:
        pass

    return {"text": "", "segments": []}

# ──────────────────────────────────────
# DETECT CLIPS WITH GPT-4o
# ──────────────────────────────────────

async def detect_clips(
    transcript: dict,
    num_clips: int,
    category: str,
    prompt: str,
    max_duration: int,
) -> list:
    segments = transcript.get("segments", [])
    text = transcript.get("text", "")

    if segments:
        segment_text = "\n".join(
            f"[{int(s['start']//60)}:{int(s['start']%60):02d}] {s['text']}"
            for s in segments
            if s.get("start", 0) < max_duration
        )
    else:
        segment_text = text[:4000]

    user_prompt = prompt or "Find the most engaging hook-worthy moments with high energy and emotional impact"

    system = (
        "You are a viral content expert for African creators on "
        "TikTok Instagram Reels and YouTube Shorts. "
        "Return ONLY valid JSON. No markdown. No explanation."
    )

    user_msg = f"""Analyse this transcript and find the {num_clips} best clips.

USER INSTRUCTION: {user_prompt}
CATEGORY: {category}

TRANSCRIPT:
{segment_text}

RULES:
1. Each clip MUST be 30 to 90 seconds
2. Start and end at natural speech breaks
3. First 3 seconds must have a strong hook
4. Each clip works standalone without context
5. Do NOT overlap clips
6. Rank by virality potential

Return ONLY this JSON:
{{
  "clips": [
    {{
      "start_time": 45,
      "end_time": 112,
      "title": "Hook title under 8 words",
      "caption": "Caption 2-3 sentences with call to action",
      "hashtags": ["#Gospel", "#Africa", "#VangelClip"],
      "ai_score": 94,
      "reason": "Why this will go viral",
      "hook_text": "First words spoken in this clip",
      "category": "{category}"
    }}
  ]
}}"""

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": "gpt-4o",
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                "response_format": {"type": "json_object"},
                "temperature": 0.7,
                "max_tokens": 2000,
            },
        )

    if response.status_code != 200:
        raise Exception(f"GPT error: {response.text[:200]}")

    data = response.json()
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    clips = parsed.get("clips", [])

    return [
        {
            "id": f"clip_{uuid.uuid4().hex[:8]}",
            "start_time": float(c.get("start_time", 0)),
            "end_time": float(c.get("end_time", 60)),
            "duration": float(c.get("end_time", 60)) - float(c.get("start_time", 0)),
            "title": c.get("title", f"Clip {i+1}"),
            "caption": c.get("caption", ""),
            "hashtags": c.get("hashtags", []),
            "ai_score": int(c.get("ai_score", 80)),
            "reason": c.get("reason", ""),
            "hook_text": c.get("hook_text", ""),
            "category": c.get("category", category),
        }
        for i, c in enumerate(clips)
    ]

# ──────────────────────────────────────
# CUT VIDEO CLIPS WITH FFMPEG
# ──────────────────────────────────────

def download_video(video_url: str, output_path: str) -> str:
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "--format", "bestvideo[height<=720]+bestaudio/best[height<=720]",
        "--merge-output-format", "mp4",
        "--no-warnings",
        "--quiet",
        "--output", output_path,
        video_url,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
    )

    if result.returncode != 0:
        raise Exception(f"Video download failed: {result.stderr[:200]}")

    final_path = output_path
    if not os.path.exists(final_path):
        for ext in [".mp4", ".mkv", ".webm"]:
            alt = output_path.rsplit(".", 1)[0] + ext
            if os.path.exists(alt):
                final_path = alt
                break

    return final_path

def cut_clip(video_path: str, start: float, end: float, output_path: str) -> str:
    duration = end - start

    cmd = [
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-i", video_path,
        "-t", str(duration),
        "-c:v", "libx264",
        "-c:a", "aac",
        "-preset", "fast",
        "-crf", "23",
        "-movflags", "+faststart",
        "-vf", "scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2",
        output_path,
    ]

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
    )

    if result.returncode != 0:
        raise Exception(f"FFmpeg cut failed: {result.stderr[:200]}")

    return output_path

# ──────────────────────────────────────
# UPLOAD TO SUPABASE STORAGE
# ──────────────────────────────────────

async def upload_to_supabase(file_path: str, bucket: str, object_name: str) -> str:
    with open(file_path, "rb") as f:
        file_data = f.read()

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{SUPABASE_URL}/storage/v1/object/{bucket}/{object_name}",
            headers={
                "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
                "Content-Type": "video/mp4",
                "x-upsert": "true",
            },
            content=file_data,
        )

    if response.status_code not in [200, 201]:
        raise Exception(f"Upload failed: {response.text[:200]}")

    public_url = f"{SUPABASE_URL}/storage/v1/object/public/{bucket}/{object_name}"
    return public_url

# ──────────────────────────────────────
# MAIN ENDPOINT — PROCESS VIDEO
# ──────────────────────────────────────

@app.post("/api/process")
async def process_video(request: ClipRequest):
    job_id = uuid.uuid4().hex[:12]
    video_path = None
    audio_path = None

    try:
        # Step 1: Download audio
        audio_output = str(TEMP_DIR / f"{job_id}_audio.mp3")
        try:
            audio_path = download_audio(
                request.videoUrl,
                audio_output,
                request.timeEnd - request.timeStart,
            )
        except Exception as e:
            print(f"Audio download failed: {e}")
            audio_path = None

        # Step 2: Get transcript
        transcript = {"text": "", "segments": []}

        if audio_path and os.path.exists(audio_path):
            try:
                transcript = await transcribe_audio(audio_path)
            except Exception as e:
                print(f"Whisper failed: {e}")

        if not transcript["text"]:
            transcript = await get_transcript_supadata(
                request.videoUrl
            )

        if not transcript["text"]:
            raise Exception(
                "Could not get transcript. "
                "Make sure the video has audio or captions."
            )

        # Step 3: Detect clips with GPT-4o
        clips = await detect_clips(
            transcript,
            min(request.numClips, 10),
            request.category,
            request.prompt,
            request.timeEnd - request.timeStart,
        )

        if not clips:
            raise Exception("AI could not find any good clips.")

        # Step 4: Download full video
        video_output = str(TEMP_DIR / f"{job_id}_video.mp4")
        try:
            video_path = download_video(
                request.videoUrl,
                video_output,
            )
        except Exception as e:
            print(f"Video download failed: {e}")
            video_path = None

        # Step 5: Cut and upload each clip
        if video_path and os.path.exists(video_path):
            for i, clip in enumerate(clips):
                try:
                    clip_output = str(
                        TEMP_DIR / f"{job_id}_clip_{i}.mp4"
                    )
                    cut_clip(
                        video_path,
                        clip["start_time"],
                        clip["end_time"],
                        clip_output,
                    )

                    if os.path.exists(clip_output):
                        object_name = (
                            f"clips/{request.userId}/"
                            f"{job_id}_clip_{i}.mp4"
                        )
                        clip_url = await upload_to_supabase(
                            clip_output,
                            "media-library",
                            object_name,
                        )
                        clips[i]["video_url"] = clip_url
                        clips[i]["download_url"] = clip_url

                        os.remove(clip_output)
                except Exception as e:
                    print(f"Clip {i} cut/upload failed: {e}")

        # Step 6: Save to Supabase
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                for clip in clips:
                    await client.post(
                        f"{SUPABASE_URL}/rest/v1/clips",
                        headers={
                            "apikey": SUPABASE_SERVICE_KEY,
                            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
                            "Content-Type": "application/json",
                            "Prefer": "return=minimal",
                        },
                        json={
                            "user_id": request.userId,
                            "video_url": request.videoUrl,
                            "title": clip["title"],
                            "start_time": clip["start_time"],
                            "end_time": clip["end_time"],
                            "duration": clip["duration"],
                            "virality_score": clip["ai_score"],
                            "reasoning": clip["reason"],
                            "suggested_caption": clip["caption"],
                            "hashtags": clip["hashtags"],
                            "status": "completed",
                        },
                    )
        except Exception as e:
            print(f"Supabase save failed: {e}")

        return {
            "success": True,
            "clips": clips,
            "credits_used": request.creditsNeeded,
            "credits_remaining": request.creditsRemaining,
        }

    except Exception as e:
        return {
            "success": False,
            "clips": [],
            "credits_used": 0,
            "credits_remaining": request.creditsRemaining
                + request.creditsNeeded,
            "error": str(e),
        }

    finally:
        if audio_path and os.path.exists(audio_path):
            os.remove(audio_path)
        if video_path and os.path.exists(video_path):
            os.remove(video_path)
