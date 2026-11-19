"""Shared POSIX process guard; only the verifier wrapper invokes it here."""
from __future__ import annotations
from dataclasses import dataclass
import json, math, os, signal, subprocess, threading, time
from typing import Callable
import psutil
DEFAULT_SECONDS = 6 * 60 * 60
DEFAULT_MEMORY_BYTES = 6 * 2**30
BLAS_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")


@dataclass(frozen=True)
class RunResult:
    reason: str
    child_returncode: int | None
    elapsed_seconds: float
    peak_rss_bytes: int
    peak_processes: int

    @property
    def exit_code(self):
        if self.reason == "timeout":
            return 124
        if self.reason == "memory_limit":
            return 137
        if self.reason == "interrupted":
            return 130
        if self.reason == "guard_error":
            return 125
        if self.child_returncode is None:
            return 125
        if self.child_returncode < 0:
            return 128 - self.child_returncode
        return self.child_returncode


class StopRequested(BaseException):
    """A signal asked the wrapper to stop its entire owned child group."""


def controlled_environment():
    env = os.environ.copy()
    for name in BLAS_VARIABLES:
        env[name] = "2"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def process_tree_usage(pid):
    """Sum current resident memory without logging process identities or commands."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return 0, 0
    rss, count = 0, 0
    seen = set()
    for process in processes:
        if process.pid in seen:
            continue
        seen.add(process.pid)
        try:
            if process.status() == psutil.STATUS_ZOMBIE:
                continue
            rss += process.memory_info().rss
            count += 1
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            pass
    # AccessDenied deliberately propagates: an unmeasurable process tree cannot
    # be treated as satisfying the memory bound.
    return rss, count


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        # Signal zero can report EPERM for a group whose leader has just become
        # a zombie on macOS. Presence is the conservative answer; poll/reap the
        # leader before checking again rather than abandoning cleanup.
        return True


def terminate_owned_group(child, grace_seconds=2.0):
    """TERM then KILL the group we created, including a child that ignores TERM."""
    pgid = child.pid  # start_new_session=True made this the new group leader.
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + grace_seconds
    while _group_exists(pgid) and time.monotonic() < deadline:
        child.poll()  # Reap the group leader promptly when it exits.
        time.sleep(min(.05, max(0., deadline - time.monotonic())))
    if _group_exists(pgid):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        child.wait(timeout=max(1., grace_seconds))
    except subprocess.TimeoutExpired:
        # The group kill has already been issued; do not loop forever if the OS
        # delays reaping a process in an uninterruptible state.
        pass


def default_log(event, elapsed_seconds, processes):
    print(json.dumps({"event": event, "elapsed_seconds": round(elapsed_seconds, 3),
                      "processes": int(processes)}, sort_keys=True), flush=True)


def run_bounded(command, *, max_seconds=DEFAULT_SECONDS, memory_bytes=DEFAULT_MEMORY_BYTES,
                poll_seconds=1., heartbeat_seconds=30., grace_seconds=2.,
                log: Callable = default_log):
    """Supervise a subprocess. Generic command parameter exists for synthetic tests.

    The public CLI always constructs the fixed semantic-evaluation command above.
    This function never evaluates a command string through a shell.
    """
    if os.name != "posix":
        raise RuntimeError("Bounded process groups require a POSIX host")
    if (not math.isfinite(max_seconds) or max_seconds <= 0 or memory_bytes <= 0 or
            not math.isfinite(poll_seconds) or poll_seconds <= 0 or
            not math.isfinite(heartbeat_seconds) or heartbeat_seconds <= 0 or
            not math.isfinite(grace_seconds) or grace_seconds <= 0):
        raise ValueError("Resource and monitoring bounds must be finite and positive")
    started = time.monotonic()
    child = None
    peak_rss, peak_processes, current_count = 0, 0, 0
    reason = "guard_error"
    handlers = {}

    def request_stop(signum, frame):
        raise StopRequested()

    # Signals can only be installed in the main thread. The CLI always uses it;
    # non-main-thread callers still get timeout and memory guards.
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
    try:
        child = subprocess.Popen(list(command), env=controlled_environment(),
                                 start_new_session=True, close_fds=True)
        log("evaluation_guard_started", time.monotonic() - started, 1)
        next_heartbeat = started + heartbeat_seconds
        while True:
            returncode = child.poll()
            if returncode is not None:
                reason = "complete" if returncode == 0 else "child_failure"
                break
            now = time.monotonic()
            if now - started >= max_seconds:
                reason = "timeout"
                break
            rss, current_count = process_tree_usage(child.pid)
            peak_rss, peak_processes = max(peak_rss, rss), max(peak_processes, current_count)
            if rss > memory_bytes:
                reason = "memory_limit"
                break
            if now >= next_heartbeat:
                log("evaluation_guard_heartbeat", now - started, current_count)
                next_heartbeat = now + heartbeat_seconds
            time.sleep(min(poll_seconds, max_seconds - (now - started)))
    except (StopRequested, KeyboardInterrupt):
        reason = "interrupted"
    except Exception:
        # Third-party errors may contain command/path data. Do not emit their
        # messages; stop the owned process group and return a fixed guard status.
        reason = "guard_error"
    finally:
        # Ignore repeated termination requests while stopping/reaping the group.
        for signum in handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if child is not None:
                # Also clean up descendants left behind after a nominal parent exit.
                terminate_owned_group(child, grace_seconds)
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    elapsed = time.monotonic() - started
    result = RunResult(reason, child.returncode if child is not None else None,
                       elapsed, peak_rss, peak_processes)
    log("evaluation_guard_" + reason, elapsed, peak_processes)
    return result
