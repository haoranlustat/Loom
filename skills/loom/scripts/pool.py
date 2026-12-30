"""OS-flock dynamic shared GPU pool for Loom.

Standard library only, Python 3.11+. Allows many parallel research threads to
share a fixed set of GPUs without a scheduler daemon: each GPU has one
persistent lockfile (`gpu-<id>.lock`) protected by POSIX `fcntl.flock`. If a
runner crashes or is killed with SIGKILL, the kernel releases its leases.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import errno
import fcntl
import json
import math
import os
import random
import re
import stat
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class PoolError(Exception):
    pass


GPU_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")


def _now() -> str:
    return os.environ.get("LOOM_NOW") or \
        _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _valid_gpu_id(token: str) -> bool:
    if not token or token in (".", "..") or ".." in token or "/" in token or "\\" in token:
        return False
    return bool(GPU_ID_RE.fullmatch(token))


def _split_gpu_tokens(raw) -> list[str]:
    if raw is None:
        return []
    items = (str(item) for item in raw) if isinstance(raw, list) else str(raw).split(",")
    return [part.strip() for part in items if part.strip()]


def parse_gpu_spec(raw) -> str:
    """Normalize a GPU spec: '', 'none', '0', '0,1', 'pool[:N]', or 'auto[:csv]'."""
    parts = _split_gpu_tokens(raw)
    if not parts:
        return ""
    if len(parts) == 1:
        low = parts[0].lower()
        if low in ("none", "auto"):
            return low
        if low == "pool":
            return "pool:1"
        if low.startswith("pool:"):
            count_raw = low.split(":", 1)[1].strip()
            if not (count_raw.isascii() and count_raw.isdigit()) or int(count_raw) < 1:
                raise PoolError(f"invalid GPU pool request {raw!r}: expected 'pool' or 'pool:N' with N >= 1")
            return f"pool:{int(count_raw)}"
    joined = ",".join(parts)
    if joined.lower().startswith("auto:"):
        ids = parse_gpu_pool_list(joined.split(":", 1)[1])
        if not ids:
            raise PoolError(f"invalid GPU auto spec {raw!r}: expected 'auto' or 'auto:0,1,...'")
        return "auto:" + ",".join(ids)
    out: list[str] = []
    for part in parts:
        low = part.lower()
        if low in ("none", "auto") or low.startswith(("pool", "auto:")):
            raise PoolError(f"cannot combine {part!r} with explicit GPU IDs in {raw!r}")
        if not _valid_gpu_id(part):
            raise PoolError(f"invalid GPU ID {part!r}")
        if part not in out:
            out.append(part)
    return ",".join(out)


def is_pool_spec(gpu_spec: str) -> bool:
    return pool_request_count(gpu_spec) > 0


def pool_request_count(gpu_spec: str) -> int:
    """Return requested GPU count if spec is a dynamic pool/auto request, else 0."""
    if not gpu_spec:
        return 0
    low = gpu_spec.lower()
    if low == "pool" or low == "auto" or low.startswith("auto:"):
        return 1
    if low.startswith("pool:"):
        count_raw = low.split(":", 1)[1].strip()
        if not (count_raw.isascii() and count_raw.isdigit()) or int(count_raw) < 1:
            raise PoolError(f"invalid GPU pool request {gpu_spec!r}")
        return int(count_raw)
    return 0


def auto_allowed_ids(gpu_spec: str) -> list[str] | None:
    """Return explicit allowed GPU IDs for `auto:<csv>`, or None."""
    if gpu_spec and gpu_spec.lower().startswith("auto:"):
        return parse_gpu_pool_list(gpu_spec.split(":", 1)[1])
    return None


def parse_gpu_pool_list(raw) -> list[str]:
    """Parse a configured GPU pool list (e.g. '0,1,2,3' or ['0', '1'])."""
    out: list[str] = []
    for part in _split_gpu_tokens(raw):
        low = part.lower()
        if low in ("none", "auto", "pool") or low.startswith(("pool:", "auto:")) or not _valid_gpu_id(part):
            raise PoolError(f"invalid GPU ID in gpu_pool: {part!r}")
        if part not in out:
            out.append(part)
    return out


def default_pool_dir(start: Path | None = None) -> Path:
    """Locate the shared GPU pool lock directory.

    Precedence:
      1. $LOOM_GPU_POOL_DIR
      2. Nearest existing `.loom-pool` directory at or above `start` (workspace pool)
      3. ~/.loom/gpus (machine-wide per-user pool)
    """
    env_dir = os.environ.get("LOOM_GPU_POOL_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if start is not None:
        here = start.expanduser().resolve()
        for folder in (here, *here.parents):
            candidate = folder / ".loom-pool"
            try:
                if candidate.is_dir():
                    return candidate
            except OSError:
                continue
    return Path.home() / ".loom" / "gpus"


def _finite_nonneg(val) -> float:
    if isinstance(val, bool) or val is None:
        return 0.0
    try:
        num = float(val)
    except (ValueError, TypeError):
        return 0.0
    return num if math.isfinite(num) and num >= 0.0 else 0.0


def _open_regular_read(path: Path, *, nofollow: bool = True):
    """Open an existing regular file non-blockingly and verify S_ISREG via fstat.

    Returns `(file_obj, stat_result, err_kind)` where `err_kind` is None on success
    or one of `'missing'`, `'symlink'`, `'nonregular'`.
    """
    flags = (
        os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
        | (getattr(os, "O_NOFOLLOW", 0) if nofollow else 0)
    )
    try:
        fd = os.open(str(path), flags)
    except FileNotFoundError:
        return None, None, "missing"
    except IsADirectoryError:
        return None, None, "nonregular"
    except OSError as exc:
        if nofollow and exc.errno == errno.ELOOP:
            return None, None, "symlink"
        if exc.errno == errno.ENOTDIR:
            return None, None, "missing"
        if exc.errno == errno.ENXIO:
            return None, None, "nonregular"
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, None, "nonregular"
        os.set_inheritable(fd, False)
        return os.fdopen(fd, "rb"), st, None
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise


def _open_lockfile(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = (
        os.O_RDWR | os.O_CREAT
        | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(str(path), flags, 0o666)
    try:
        os.set_inheritable(fd, False)
        return os.fdopen(fd, "r+", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def _exclusive_lock(path: Path):
    """Hold an exclusive POSIX flock on `path` for the duration of a `with` block."""
    with _open_lockfile(path) as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield handle
        finally:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _probe_lock(path: Path, fallback: dict) -> dict | None:
    """Return holder JSON if `path` is currently exclusively locked, else None."""
    try:
        handle, _st, kind = _open_regular_read(path, nofollow=True)
    except OSError:
        return None
    if kind is not None or handle is None:
        return None
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return _read_json(path) or dict(fallback)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()
        return None


def _atomic_write_bytes(
    path: Path,
    data: bytes,
    *,
    mode: int | None = None,
    executable: bool | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{os.urandom(4).hex()}"
    fd = os.open(str(tmp), flags, 0o666)
    try:
        os.set_inheritable(fd, False)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        elif executable is not None:
            cur_perm = tmp.stat().st_mode & 0o777
            os.chmod(tmp, (cur_perm | 0o111) if executable else (cur_perm & ~0o111))
        os.replace(tmp, path)
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict) -> None:
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, payload)


def _read_json(path: Path) -> dict:
    try:
        fh, _st, kind = _open_regular_read(path, nofollow=True)
        if kind is not None or fh is None:
            return {}
        with fh:
            text = fh.read().decode("utf-8-sig").strip()
        if not text:
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            first_line = text.splitlines()[0].strip()
            data = json.loads(first_line) if first_line else {}
        return data if isinstance(data, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def _acquire_gpu_locks(
    pool_dir: Path,
    candidates: list[str],
    count: int,
    *,
    fail_on_busy: bool = False,
) -> tuple[list[str], list]:
    """Serialize multi-GPU non-blocking lock acquisition under `pool.lock`."""
    pool_dir.mkdir(parents=True, exist_ok=True)
    acquired_ids: list[str] = []
    acquired_handles: list = []
    with _exclusive_lock(pool_dir / "pool.lock"):
        try:
            for gid in candidates:
                lock_path = pool_dir / f"gpu-{gid}.lock"
                handle = _open_lockfile(lock_path)
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    if fail_on_busy:
                        holder = _read_json(lock_path)
                        GpuLease(acquired_ids, pool_dir, acquired_handles).release()
                        acquired_ids, acquired_handles = [], []
                        who_parts = [
                            *([] if not holder.get("thread") else [str(holder["thread"])]),
                            *([] if not holder.get("pid") else [f"pid {holder['pid']}"]),
                            *([] if not holder.get("mode") else [str(holder["mode"])]),
                        ]
                        raise PoolError(f"GPU {gid} is already leased by {', '.join(who_parts) or 'another process'}")
                    continue
                except BaseException:
                    handle.close()
                    raise
                acquired_ids.append(gid)
                acquired_handles.append(handle)
                if len(acquired_ids) == count:
                    break
            if len(acquired_ids) < count:
                GpuLease(acquired_ids, pool_dir, acquired_handles).release()
                acquired_ids, acquired_handles = [], []
        except BaseException:
            GpuLease(acquired_ids, pool_dir, acquired_handles).release()
            raise
    return acquired_ids, acquired_handles


@dataclass
class GpuLease:
    """Active OS-locked lease on one or more GPUs from a GpuPool."""

    gpus: list[str]
    pool_dir: Path
    _handles: list = field(default_factory=list, repr=False)

    @property
    def spec(self) -> str:
        return ",".join(self.gpus)

    def update(self, meta: dict) -> None:
        for idx, handle in zip(self.gpus, self._handles):
            if handle is None or handle.closed:
                continue
            payload = {**meta, "gpu": idx}
            try:
                handle.seek(0)
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                handle.flush()
                handle.truncate(handle.tell())
                os.fsync(handle.fileno())
            except OSError:
                pass

    def release(self) -> None:
        handles, self._handles = self._handles, []
        for handle in handles:
            if handle is None or handle.closed:
                continue
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                handle.close()
            except OSError:
                pass

    def __enter__(self) -> GpuLease:
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class GpuPool:
    """Lock-file pool over a list of GPU IDs (`gpu-<id>.lock`)."""

    def __init__(self, gpu_ids: list[str], pool_dir: Path):
        if not gpu_ids:
            raise PoolError("GPU pool is empty; specify --gpu-pool (or LOOM_GPU_POOL / resources.gpu_pool)")
        deduped: list[str] = []
        seen: set[str] = set()
        for gid in gpu_ids:
            if not _valid_gpu_id(gid):
                raise PoolError(f"invalid GPU ID in pool: {gid!r}")
            if gid not in seen:
                seen.add(gid)
                deduped.append(gid)
        self.gpu_ids = deduped
        self.pool_dir = pool_dir

    def _lock_path(self, gpu_id: str) -> Path:
        return self.pool_dir / f"gpu-{gpu_id}.lock"

    def _ordered_candidates(self, gpus_info: list[dict] | None) -> list[str]:
        if not gpus_info:
            return list(self.gpu_ids)
        ignore_util = os.environ.get("LOOM_GPU_IGNORE_UTIL", "").strip() == "1"
        metrics: dict[str, tuple[int, float]] = {}
        for g in gpus_info:
            busy = int(_finite_nonneg(g.get("busy", 0)))
            total = _finite_nonneg(g.get("total", 0))
            mem_ratio = (_finite_nonneg(g.get("used", 0)) / total) if total > 0 else 0.0
            metrics[str(g.get("index"))] = (busy, mem_ratio)
        eligible = [
            gid for gid in self.gpu_ids
            if ignore_util or gid not in metrics or (metrics[gid][0] < 80 and metrics[gid][1] <= 0.85)
        ]

        def score(gid: str) -> tuple[int, int, float, int]:
            if gid not in metrics:
                return (1, 50, 0.0, self.gpu_ids.index(gid))
            busy, mem_ratio = metrics[gid]
            return (0 if busy < 10 else 1, busy, mem_ratio, self.gpu_ids.index(gid))

        return sorted(eligible, key=score)

    def _validate_count(self, count: int) -> None:
        if count < 1:
            raise PoolError("GPU lease count must be >= 1")
        if count > len(self.gpu_ids):
            raise PoolError(
                f"requested {count} GPU(s) from pool, but pool only has "
                f"{len(self.gpu_ids)} ({','.join(self.gpu_ids)})"
            )

    def try_acquire(
        self,
        count: int,
        meta: dict,
        *,
        gpus_info: list[dict] | None = None,
    ) -> GpuLease | None:
        """Atomically acquire `count` free GPUs without blocking.

        Releases all partial locks immediately if fewer than `count` GPUs are
        available, preventing multi-GPU circular-wait deadlocks.
        """
        self._validate_count(count)
        acquired_ids, acquired_handles = _acquire_gpu_locks(
            self.pool_dir, self._ordered_candidates(gpus_info), count, fail_on_busy=False,
        )
        if len(acquired_ids) == count:
            lease = GpuLease(acquired_ids, self.pool_dir, acquired_handles)
            try:
                lease.update({**meta, "acquired": _now()})
            except BaseException:
                lease.release()
                raise
            return lease
        return None

    def acquire(
        self,
        count: int,
        meta: dict,
        *,
        gpus_info_fn: Callable[[], list[dict]] | None = None,
        stop_check: Callable[[], bool] | None = None,
        deadline: float | None = None,
        wait_timeout: float = 0.0,
        poll_interval: float = 0.35,
        on_wait: Callable[[], None] | None = None,
    ) -> GpuLease | None:
        """Acquire `count` GPUs, polling cleanly until free, stopped, or timed out.

        Returns a GpuLease, or None if `stop_check()` became True or `deadline` expired.
        Raises PoolError if `wait_timeout > 0` elapses before GPUs become available.
        """
        self._validate_count(count)
        if isinstance(wait_timeout, bool) or not math.isfinite(float(wait_timeout)) or float(wait_timeout) < 0:
            raise PoolError(f"invalid wait_timeout: {wait_timeout!r}")
        wait_secs = float(wait_timeout)
        wait_deadline = (time.monotonic() + wait_secs) if wait_secs > 0 else None
        waited = False
        cached_info: list[dict] | None = None
        cached_at: float | None = None
        info_ttl = 2.0
        raw_poll = float(poll_interval) if (not isinstance(poll_interval, bool) and math.isfinite(float(poll_interval))) else 0.35
        cur_poll = max(0.01, raw_poll)
        max_poll = max(cur_poll, 1.5)
        while True:
            if stop_check and stop_check():
                return None
            if deadline is not None and time.monotonic() >= deadline:
                return None
            if gpus_info_fn is not None:
                now_mono = time.monotonic()
                if cached_at is None or (now_mono - cached_at) >= info_ttl:
                    cached_info = gpus_info_fn()
                    cached_at = time.monotonic()
            lease = self.try_acquire(count, meta, gpus_info=cached_info)
            if lease is not None:
                return lease
            if wait_deadline is not None and time.monotonic() >= wait_deadline:
                raise PoolError(
                    f"timed out after {wait_timeout:g}s waiting for {count} free GPU(s) "
                    f"from pool [{','.join(self.gpu_ids)}]"
                )
            if not waited:
                waited = True
                if on_wait:
                    on_wait()
            sleep_for = cur_poll + random.uniform(0.0, min(0.15, cur_poll * 0.3))
            if deadline is not None:
                sleep_for = min(sleep_for, max(0.0, deadline - time.monotonic()))
            if wait_deadline is not None:
                sleep_for = min(sleep_for, max(0.0, wait_deadline - time.monotonic()))
            if sleep_for > 0:
                sleep_end = time.monotonic() + sleep_for
                while True:
                    if stop_check and stop_check():
                        return None
                    now_mono = time.monotonic()
                    if deadline is not None and now_mono >= deadline:
                        return None
                    if wait_deadline is not None and now_mono >= wait_deadline:
                        break
                    rem = sleep_end - now_mono
                    if rem <= 0:
                        break
                    time.sleep(min(0.2, rem))
            cur_poll = min(max_poll, cur_poll * 1.25)


def acquire_static(gpu_ids: list[str] | str, pool_dir: Path, meta: dict) -> GpuLease:
    """Atomically acquire exclusive OS leases on specific static GPU IDs.

    Shares `pool.lock` and `gpu-<id>.lock` (`LOCK_EX | LOCK_NB`) with `GpuPool`
    so static `--gpu` pins and dynamic `--gpu pool`/`auto` leases cannot collide.
    Rolls back all partial locks on any conflict and raises `PoolError`.
    """
    deduped = parse_gpu_pool_list(gpu_ids)
    if not deduped:
        raise PoolError("static GPU lease requires at least one GPU ID")
    acquired_ids, acquired_handles = _acquire_gpu_locks(
        pool_dir, deduped, len(deduped), fail_on_busy=True,
    )
    lease = GpuLease(acquired_ids, pool_dir, acquired_handles)
    try:
        lease.update({**meta, "mode": "static", "acquired": meta.get("acquired") or _now()})
    except BaseException:
        lease.release()
        raise
    return lease


def pool_status(pool_dir: Path, gpu_ids: list[str] | None = None) -> dict[str, dict | None]:
    """Inspect active GPU leases using non-blocking shared locks (never interferes with holders)."""
    found_ids: list[str] = []
    for raw_gid in (gpu_ids or []):
        gid = str(raw_gid).strip()
        if _valid_gpu_id(gid) and gid not in found_ids:
            found_ids.append(gid)
    try:
        is_pool_dir = pool_dir.is_dir()
    except OSError:
        is_pool_dir = False
    if is_pool_dir:
        for path in sorted(pool_dir.glob("gpu-*.lock")):
            gid = path.name[len("gpu-"):-len(".lock")]
            if _valid_gpu_id(gid) and gid not in found_ids:
                found_ids.append(gid)
    return {
        gid: _probe_lock(pool_dir / f"gpu-{gid}.lock", {"gpu": gid, "pid": "?"})
        for gid in found_ids
    }
