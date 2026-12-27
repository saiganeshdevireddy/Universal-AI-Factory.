"""Bounded, cached dependency readiness probe. No user credentials are used."""
from threading import Lock
from time import monotonic

import httpx

from app.core.config import Settings


class ReadinessCheck:
    def __init__(self):
        self._lock = Lock()
        self._checked_at = float("-inf")
        self._ready = False

    def check(self, settings: Settings) -> bool:
        if not settings.supabase_configured:
            return False
        if not self._lock.acquire(blocking=False):
            return self._ready
        try:
            now = monotonic()
            if now - self._checked_at < 5:
                return self._ready
            try:
                response = httpx.get(
                    f"{settings.supabase_url.rstrip('/')}/auth/v1/health",
                    headers={"apikey": settings.supabase_anon_key},
                    timeout=2.0,
                    follow_redirects=False,
                )
                self._ready = response.status_code == 200
            except httpx.HTTPError:
                self._ready = False
            self._checked_at = monotonic()
            return self._ready
        finally:
            self._lock.release()



readiness_check = ReadinessCheck()
