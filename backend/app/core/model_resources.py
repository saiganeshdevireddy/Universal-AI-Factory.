from contextlib import contextmanager
from threading import Lock

from app.core.errors import AppError


class ResourceSlots:
    """Process-local, nonblocking admission for bounded work."""

    def __init__(self, total: int, per_user: int):
        self.total = total
        self.per_user = per_user
        self._lock = Lock()
        self._users: dict[str, int] = {}
        self._active = 0

    def acquire(self, user_id: str) -> None:
        with self._lock:
            count = self._users.get(user_id, 0)
            if self._active >= self.total or count >= self.per_user:
                raise AppError(429, "RESOURCE_BUSY", "Model service capacity is busy. Try again shortly.")
            self._users[user_id] = count + 1
            self._active += 1

    def release(self, user_id: str) -> None:
        with self._lock:
            count = self._users[user_id]
            if count == 1:
                del self._users[user_id]
            else:
                self._users[user_id] = count - 1
            self._active -= 1

    @contextmanager
    def slot(self, user_id: str):
        self.acquire(user_id)
        try:
            yield
        finally:
            self.release(user_id)


# Admission bounds buffered request bodies. Worker slots remain held until the
# synchronous operation actually finishes, even if the client disconnects.
model_requests = ResourceSlots(total=4, per_user=2)
model_workers = ResourceSlots(total=2, per_user=1)
auth_verifications = ResourceSlots(total=8, per_user=8)


def run_model_work(user_id: str, function, *args):
    with model_workers.slot(user_id):
        return function(*args)
