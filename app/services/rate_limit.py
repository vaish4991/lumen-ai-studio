"""In-memory sliding-window rate limiter for expensive AI endpoints."""

import time
from collections import defaultdict, deque
from threading import Lock
from fastapi import HTTPException, Request, status

from app.config import settings


class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"Rate limit exceeded ({self.max_requests} requests/minute). Please wait a moment.",
                )
            q.append(now)


ai_rate_limiter = RateLimiter(max_requests=settings.RATE_LIMIT_PER_MINUTE, window_seconds=60)


def enforce_ai_rate_limit(request: Request, user_id: int | None = None) -> None:
    """Apply rate limit keyed by user ID or client IP."""
    client_ip = request.client.host if request.client else "unknown"
    key = f"user:{user_id}" if user_id is not None else f"ip:{client_ip}"
    ai_rate_limiter.check(key)
