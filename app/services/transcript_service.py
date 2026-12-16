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
            # Fallback: check if yt-dlp can read publicly available subtitle tracks
            yt_dlp_segments = _try_ytdlp_subtitles(video_id)
            if yt_dlp_segments:
                full_text = "\n".join(
                    f"[{_fmt_ts(seg['start'])}] {seg['text']}" for seg in yt_dlp_segments
                )
                est_duration = int(
                    yt_dlp_segments[-1]["start"] + yt_dlp_segments[-1]["duration"]
                )
                return {
                    "segments": yt_dlp_segments,
                    "full_text": full_text,
                    "estimated_duration": est_duration,
                }

            msg = str(exc).lower()
            if "private" in msg or "unavailable" in msg or "video unavailable" in msg:
                raise TranscriptUnavailableError(
                    "This YouTube video is private, age-restricted, or unavailable."
                ) from exc
            if "ip" in msg or "requestblocked" in msg or "ipblocked" in msg or "cloud provider" in msg:
                raise TranscriptUnavailableError(
                    "YouTube blocked automated transcript fetching from this cloud server IP. "
                    "Please paste the video transcript in the manual transcript box below to analyze it."
                ) from exc
            if "disabled" in msg or "no transcript" in msg or "subtitles" in msg:
                raise TranscriptUnavailableError(
                    "Captions/transcripts are disabled or unavailable for this video. "
                    "Please paste a permitted transcript in the box below to analyze it."
                ) from exc
            raise TranscriptUnavailableError(
                "Could not automatically retrieve the transcript for this video. "
                "Please paste the transcript manually in the box below to analyze it."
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

    yt_copy_re = re.compile(
        r"^(\d{1,2}):(\d{2})(?:\d{1,2}\s+minutes?,\s+\d{1,2}\s+seconds?)?\s*(.*)$"
    )
    ts_re = re.compile(r"^\[?(\d{1,2}):(\d{2})(?::(\d{2}))?\]?\s*(.*)$")
    segments: list[dict[str, Any]] = []
    running_sec = 0

    for line in lines:
        m = ts_re.match(line)
        yt_m = yt_copy_re.match(line) if not m else None
        if m:
            if m.group(3) is not None:
                sec = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            else:
                sec = int(m.group(1)) * 60 + int(m.group(2))
            text = m.group(4).strip()
            running_sec = sec
        elif yt_m:
            sec = int(yt_m.group(1)) * 60 + int(yt_m.group(2))
            text = yt_m.group(3).strip()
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


def _try_ytdlp_subtitles(video_id: str) -> list[dict[str, Any]]:
    """Attempt to read publicly available JSON3 subtitles via yt-dlp without downloading video."""
    try:
        import yt_dlp

        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(canonical_url, download=False)
            if not info:
                return []
            subs = info.get("subtitles") or {}
            auto_subs = info.get("automatic_captions") or {}
            track_list = None
            for lang in ("en", "en-US", "en-GB", "hi", "mr"):
                if lang in subs:
                    track_list = subs[lang]
                    break
                if lang in auto_subs:
                    track_list = auto_subs[lang]
                    break
            if not track_list:
                return []
            json3_url = next(
                (t.get("url") for t in track_list if t.get("ext") == "json3" and t.get("url")),
                None,
            )
            if not json3_url:
                return []
            with httpx.Client(timeout=8.0) as client:
                resp = client.get(json3_url)
                if resp.status_code != 200:
                    return []
                data = resp.json()
            segments: list[dict[str, Any]] = []
            for ev in data.get("events", []):
                segs = ev.get("segs") or []
                text = "".join(s.get("utf8", "") for s in segs).replace("\n", " ").strip()
                if text:
                    start_sec = int((ev.get("tStartMs") or 0) / 1000)
                    dur_sec = round((ev.get("dDurationMs") or 2000) / 1000, 2)
                    segments.append({"start": start_sec, "duration": dur_sec, "text": text})
            return segments
    except Exception:
        return []


def _fmt_ts(seconds: int) -> str:
    hrs, rem = divmod(max(0, int(seconds)), 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"
