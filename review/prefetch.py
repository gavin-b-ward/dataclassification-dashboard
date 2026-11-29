"""Bounded background preparation with no Streamlit calls and no label writes."""
import logging
from pathlib import Path
from threading import Condition, Thread, current_thread

from review.artifacts import is_prepared, prepare

LOGGER = logging.getLogger(__name__)
MAX_AHEAD = 5


class Prefetcher:
    """One worker; replace the pending list on navigation instead of growing a job queue."""

    def __init__(self, root):
        self.root = Path(root)
        self._condition = Condition()
        self._wanted = []
        self._pending = []
        self._running = None
        self._failures = {}
        self._closed = False
        self._thread = Thread(target=self._work, name='psws-prefetch', daemon=True)
        self._thread.start()

    def request(self, observations, *, schedule=True):
        """Keep only this look-ahead window; defer starting work until current UI is ready."""
        wanted = list(dict.fromkeys(observations))[:MAX_AHEAD]
        with self._condition:
            if self._closed:
                return
            self._wanted = wanted
            self._failures = {item: error for item, error in self._failures.items() if item in wanted}
            if schedule:
                self._pending = [item for item in wanted
                                 if item != self._running and item not in self._failures
                                 and not is_prepared(self.root, item)]
            else:
                self._pending = [item for item in self._pending if item in wanted]
            self._condition.notify_all()

    def _work(self):
        # Background condition loop, not a Streamlit script rerun loop.
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or bool(self._pending))
                if self._closed:
                    return
                item = self._pending.pop(0)
                self._running = item
            error = None
            try:
                if not is_prepared(self.root, item):
                    # Discard returned arrays immediately; persist only to disk.
                    prepare(self.root, item)
            except Exception as exc:
                error = str(exc)
                LOGGER.warning('Background preparation failed for observation %s: %s', item.id, error)
            finally:
                with self._condition:
                    if error is not None and item in self._wanted:
                        self._failures[item] = error
                    self._running = None
                    self._condition.notify_all()

    def status(self, observations):
        with self._condition:
            rows = []
            for item in list(dict.fromkeys(observations))[:MAX_AHEAD]:
                if is_prepared(self.root, item):
                    state, error = 'ready', ''
                elif item in self._failures:
                    state, error = 'failed', self._failures[item]
                elif item == self._running:
                    state, error = 'preparing', ''
                elif item in self._pending:
                    state, error = 'queued', ''
                else:
                    state, error = 'not scheduled', ''
                rows.append({'id': item.id, 'state': state, 'error': error})
            return rows

    def close(self, wait=False):
        with self._condition:
            self._closed = True
            self._pending = []
            self._condition.notify_all()
        if wait and current_thread() is not self._thread:
            self._thread.join()
