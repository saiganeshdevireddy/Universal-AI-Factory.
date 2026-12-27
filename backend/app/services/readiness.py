"""Fresh, cached dependency readiness with a total asynchronous deadline."""
import asyncio
from threading import Lock
from time import monotonic

import httpx

from app.core.config import Settings

FRESHNESS_SECONDS = 5
PROBE_DEADLINE_SECONDS = 2.0


class ReadinessCheck:
    def __init__(self):
        self._lock = Lock()
        self._result: tuple[bool, float] = (False, float("-inf"))

    def _fresh_result(self) -> bool | None:
        ready, checked_at = self._result
        if monotonic() - checked_at < FRESHNESS_SECONDS:
            return ready
        return None

    async def _probe(self, settings: Settings) -> bool:
        # Stream only the response headers. A slow or oversized body is never read.
        async with httpx.AsyncClient(timeout=PROBE_DEADLINE_SECONDS, follow_redirects=False) as client:
            async with client.stream("GET", f"{settings.supabase_url.rstrip('/')}/auth/v1/health",
                                     headers={"apikey": settings.supabase_anon_key}) as response:
                return response.status_code == 200

    async def check(self, settings: Settings) -> bool:
        if not settings.supabase_configured:
            return False
        fresh = self._fresh_result()
        if fresh is not None:
            return fresh
        if not self._lock.acquire(blocking=False):
            # Do not serve an expired success while another request refreshes.
            return self._fresh_result() is True
        try:
            fresh = self._fresh_result()
            if fresh is not None:
                return fresh
            try:
                async with asyncio.timeout(PROBE_DEADLINE_SECONDS):
                    ready = await self._probe(settings)
            except (TimeoutError, httpx.HTTPError, httpx.InvalidURL):
                ready = False
            self._result = (ready, monotonic())
            return ready
        finally:
            self._lock.release()


readiness_check = ReadinessCheck()
