"""Text chunking, embedding generation, and vector similarity utilities."""

import math
from typing import Any, Optional
from sqlalchemy.orm import Session

from app.models.document import DocumentChunk
from app.services.ai_service import ai_service


def chunk_text(text: str, max_chars: int = 1800, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks without breaking mid-word when possible."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    length = len(cleaned)
    while start < length:
        end = min(start + max_chars, length)
        if end < length:
            split_at = cleaned.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return chunks


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def index_document_chunks(
    db: Session,
    document_id: int,
    pages: list[dict[str, Any]],
    provider_override: Optional[str] = None,
) -> int:
    """Chunk a document's pages, embed them, and persist DocumentChunk rows."""
    db.query(DocumentChunk).filter(DocumentChunk.document_id == document_id).delete()

    raw_chunks: list[tuple[int, str]] = []
    for page in pages:
        page_num = page.get("page_number", 1)
        page_text = page.get("text", "")
        for part in chunk_text(page_text, max_chars=1600, overlap=200):
            raw_chunks.append((page_num, part))

    if not raw_chunks:
        return 0

    texts = [c[1] for c in raw_chunks]
    embeddings = ai_service.embed_texts(texts, provider_override=provider_override)

    for idx, ((page_num, content), emb) in enumerate(zip(raw_chunks, embeddings)):
        db.add(
            DocumentChunk(
                document_id=document_id,
                chunk_index=idx,
                page_number=page_num,
                content=content,
                embedding_json=emb,
            )
        )
    db.commit()
    return len(raw_chunks)


def index_video_chunks(
    db: Session,
    video_id: int,
    segments: list[dict[str, Any]],
    provider_override: Optional[str] = None,
) -> int:
    """Group transcript segments into timestamped chunks, embed, and persist."""
    db.query(DocumentChunk).filter(DocumentChunk.video_id == video_id).delete()

    if not segments:
        return 0

    grouped: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_start = int(segments[0].get("start", 0))
    buf_chars = 0

    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start_sec = int(seg.get("start", 0))
        if buf and buf_chars + len(text) > 1400:
            grouped.append((buf_start, " ".join(buf)))
            buf = [text]
            buf_start = start_sec
            buf_chars = len(text)
        else:
            if not buf:
                buf_start = start_sec
            buf.append(text)
            buf_chars += len(text) + 1

    if buf:
        grouped.append((buf_start, " ".join(buf)))

    if not grouped:
        return 0

    embeddings = ai_service.embed_texts(
        [g[1] for g in grouped], provider_override=provider_override
    )
    for idx, ((ts_start, content), emb) in enumerate(zip(grouped, embeddings)):
        db.add(
            DocumentChunk(
                video_id=video_id,
                chunk_index=idx,
                timestamp_start=ts_start,
                content=content,
                embedding_json=emb,
            )
        )
    db.commit()
    return len(grouped)
