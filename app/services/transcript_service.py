"""YouTube URL validation, metadata lookup, and accessible transcript extraction."""

import re
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx


YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


class YouTubeValidationError(ValueError):
    """Raised when a YouTube URL is invalid or unsafe."""


class TranscriptUnavailableError(RuntimeError):
    """Raised when a video's transcript cannot be accessed."""


def extract_youtube_video_id(url: str) -> str:
    """Validate a YouTube URL (SSRF-safe host allowlist) and extract the 11-char video ID."""
    raw = (url or "").strip()
    if not raw:
        raise YouTubeValidationError("Please provide a YouTube video URL.")

    if not raw.startswith(("http://", "https://")):
        raw = "https://" + raw

    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host not in YOUTUBE_HOSTS:
        raise YouTubeValidationError(
            "Invalid URL. Please enter a valid YouTube link (youtube.com or youtu.be)."
        )

    video_id = ""
    if host in ("youtu.be", "www.youtu.be"):
        video_id = parsed.path.lstrip("/").split("/")[0]
    else:
        path = parsed.path or ""
        if path == "/watch":
            qs = parse_qs(parsed.query)
            video_id = (qs.get("v") or [""])[0]
        elif path.startswith(("/shorts/", "/embed/", "/live/", "/v/")):
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 2:
                video_id = parts[1]

    if not VIDEO_ID_PATTERN.match(video_id):
        raise YouTubeValidationError(
            "Could not extract a valid 11-character YouTube video ID from that URL."
        )
    return video_id


def fetch_youtube_metadata(video_id: str) -> dict[str, Any]:
    """Fetch public video metadata via YouTube oEmbed and yt-dlp (no media download)."""
    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    thumbnail = f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"
    meta: dict[str, Any] = {
        "video_id": video_id,
        "canonical_url": canonical_url,
        "title": f"YouTube Video ({video_id})",
        "channel": "Unknown Channel",
        "thumbnail_url": thumbnail,
        "duration": 0,
        "chapters": [],
    }

    # 1. Fast public oEmbed metadata
    try:
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://www.youtube.com/oembed",
                params={"url": canonical_url, "format": "json"},
            )
            if resp.status_code == 200:
                data = resp.json()
                meta["title"] = data.get("title") or meta["title"]
                meta["channel"] = data.get("author_name") or meta["channel"]
                meta["thumbnail_url"] = data.get("thumbnail_url") or thumbnail
    except Exception:
        pass

    # 2. Enrich duration and official chapters via yt-dlp without downloading
    try:
        import yt_dlp

        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": False,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
            if info:
                meta["title"] = info.get("title") or meta["title"]
                meta["channel"] = info.get("uploader") or info.get("channel") or meta["channel"]
                meta["duration"] = int(info.get("duration") or 0)
                meta["thumbnail_url"] = info.get("thumbnail") or meta["thumbnail_url"]
                raw_chapters = info.get("chapters") or []
                meta["chapters"] = [
                    {
                        "title": ch.get("title", "Section"),
                        "start": int(ch.get("start_time", 0)),
                    }
                    for ch in raw_chapters
                    if ch.get("start_time") is not None
                ]
    except Exception:
        pass

    return meta


def fetch_youtube_transcript(video_id: str) -> dict[str, Any]:
    """Retrieve accessible transcript segments with timestamps using youtube-transcript-api."""
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        api = YouTubeTranscriptApi()
        fetched = api.fetch(video_id, languages=["en", "en-US", "en-GB", "hi", "mr"])
    except Exception:
        # Try any available language transcript
        try:
            api = YouTubeTranscriptApi()
            transcript_list = api.list(video_id)
            first_transcript = next(iter(transcript_list), None)
            if first_transcript is None:
                raise TranscriptUnavailableError(
                    "No transcript is available for this video."
                )
            fetched = first_transcript.fetch()
        except TranscriptUnavailableError:
            raise
        except Exception as exc:
            msg = str(exc).lower()
            if "private" in msg or "unavailable" in msg or "video unavailable" in msg:
                raise TranscriptUnavailableError(
                    "This YouTube video is private, age-restricted, or unavailable."
                ) from exc
            if "disabled" in msg or "no transcript" in msg or "subtitles" in msg:
                raise TranscriptUnavailableError(
                    "Captions/transcripts are disabled or unavailable for this video. "
                    "You can paste a permitted transcript manually below as an alternative."
                ) from exc
            raise TranscriptUnavailableError(
                f"Could not retrieve transcript for this video: {exc}. "
                "You can paste a transcript manually to analyze it."
            ) from exc

    segments: list[dict[str, Any]] = []
    for item in fetched:
        if hasattr(item, "text"):
            text = (item.text or "").replace("\n", " ").strip()
            start = float(getattr(item, "start", 0.0))
            duration = float(getattr(item, "duration", 0.0))
        else:
            text = (item.get("text") or "").replace("\n", " ").strip()
            start = float(item.get("start", 0.0))
            duration = float(item.get("duration", 0.0))
        if text:
            segments.append(
                {"start": int(start), "duration": round(duration, 2), "text": text}
            )

    if not segments:
        raise TranscriptUnavailableError("Retrieved transcript was empty.")

    full_text = "\n".join(
        f"[{_fmt_ts(seg['start'])}] {seg['text']}" for seg in segments
    )
    est_duration = int(segments[-1]["start"] + segments[-1]["duration"])
    return {
        "segments": segments,
        "full_text": full_text,
        "estimated_duration": est_duration,
    }


def parse_manual_transcript(raw_text: str) -> dict[str, Any]:
    """Parse user-provided transcript text (with optional [MM:SS] timestamps)."""
    lines = [ln.strip() for ln in (raw_text or "").splitlines() if ln.strip()]
    if not lines:
        raise TranscriptUnavailableError("Provided transcript text is empty.")

    ts_re = re.compile(r"^\[?(\d{1,2}):(\d{2})(?::(\d{2}))?\]?\s*(.*)$")
    segments: list[dict[str, Any]] = []
    running_sec = 0

    for line in lines:
        m = ts_re.match(line)
        if m:
            if m.group(3) is not None:
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            else:
                sec = int(m.group(1)) * 60 + int(m.group(2))
            text = m.group(4).strip()
            running_sec = sec
        else:
            sec = running_sec
            text = line
            running_sec += 15
        if text:
            segments.append({"start": sec, "duration": 15.0, "text": text})

    full_text = "\n".join(f"[{_fmt_ts(s['start'])}] {s['text']}" for s in segments)
    return {
        "segments": segments,
        "full_text": full_text,
        "estimated_duration": segments[-1]["start"] + 15 if segments else 0,
    }


def _fmt_ts(seconds: int) -> str:
    hrs, rem = divmod(max(0, int(seconds)), 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"
