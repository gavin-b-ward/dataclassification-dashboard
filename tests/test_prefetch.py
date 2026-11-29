from dataclasses import dataclass
from threading import Event

import pytest

import review.prefetch as module
from review.prefetch import MAX_AHEAD, Prefetcher


@dataclass(frozen=True)
class Item:
    id: int


def install_fake_cache(monkeypatch, *, fail_first=False):
    started, release, finished = Event(), Event(), Event()
    ready, calls = set(), []

    def prepare(root, item):
        calls.append(item.id)
        if item.id == 1:
            started.set()
            assert release.wait(5), 'Test must release active background job'
            if fail_first:
                raise OSError('Synthetic unavailable recording')
        ready.add(item.id)
        finished.set()

    monkeypatch.setattr(module, 'prepare', prepare)
    monkeypatch.setattr(module, 'is_prepared', lambda root, item: item.id in ready)
    return started, release, ready, calls


def wait_for_idle(manager):
    with manager._condition:
        assert manager._condition.wait_for(
            lambda: not manager._pending and manager._running is None, timeout=5)


def test_preloading_is_nonblocking_and_repeated_requests_do_not_duplicate_work(tmp_path, monkeypatch):
    started, release, ready, calls = install_fake_cache(monkeypatch)
    manager = Prefetcher(tmp_path)
    items = [Item(i) for i in [1, 2, 3]]
    try:
        manager.request(items)
        assert started.wait(5)
        # This must return while the loader is still blocked on release.
        manager.request(items)
        assert [row['state'] for row in manager.status(items)] == ['preparing', 'queued', 'queued']
        assert not ready
        release.set()
        wait_for_idle(manager)
        assert calls == [1, 2, 3]
        assert all(row['state'] == 'ready' for row in manager.status(items))
        manager.request(items)
        assert calls == [1, 2, 3]
    finally:
        release.set()
        manager.close(wait=True)


def test_navigation_replaces_pending_window_and_enforces_bound(tmp_path, monkeypatch):
    started, release, ready, calls = install_fake_cache(monkeypatch)
    manager = Prefetcher(tmp_path)
    try:
        manager.request([Item(1), Item(2), Item(3)])
        assert started.wait(5)
        new_window = [Item(i) for i in range(4, 20)]
        manager.request(new_window)
        assert len(manager.status(new_window)) == MAX_AHEAD
        assert len(manager._pending) == MAX_AHEAD
        release.set()
        wait_for_idle(manager)
        assert calls == [1, *range(4, 4+MAX_AHEAD)]
        assert 2 not in ready and 3 not in ready
    finally:
        release.set()
        manager.close(wait=True)


def test_disabling_preload_cancels_pending_but_finishes_active_job(tmp_path, monkeypatch):
    started, release, ready, calls = install_fake_cache(monkeypatch)
    manager = Prefetcher(tmp_path)
    try:
        manager.request([Item(1), Item(2)])
        assert started.wait(5)
        manager.request([])
        release.set()
        wait_for_idle(manager)
        assert calls == [1]
        assert ready == {1}
    finally:
        release.set()
        manager.close(wait=True)


def test_failed_prefetch_does_not_block_next_observation_or_retry_forever(tmp_path, monkeypatch):
    started, release, ready, calls = install_fake_cache(monkeypatch, fail_first=True)
    manager = Prefetcher(tmp_path)
    items = [Item(1), Item(2)]
    try:
        manager.request(items)
        assert started.wait(5)
        release.set()
        wait_for_idle(manager)
        rows = manager.status(items)
        assert rows[0]['state'] == 'failed'
        assert 'unavailable' in rows[0]['error']
        assert rows[1]['state'] == 'ready'
        manager.request(items)
        wait_for_idle(manager)
        assert calls == [1, 2]
        assert not (tmp_path / 'data/review/labels.csv').exists()
    finally:
        release.set()
        manager.close(wait=True)


def test_schedule_false_does_not_start_new_work(tmp_path, monkeypatch):
    started, release, ready, calls = install_fake_cache(monkeypatch)
    manager = Prefetcher(tmp_path)
    try:
        manager.request([Item(2)], schedule=False)
        assert calls == []
        assert manager.status([Item(2)])[0]['state'] == 'not scheduled'
        manager.request([Item(2)])
        wait_for_idle(manager)
        assert calls == [2]
    finally:
        manager.close(wait=True)
