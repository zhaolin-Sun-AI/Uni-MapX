"""One isolated Python process per episode, with two distinct RPC capabilities.

A planner can compute and ask questions during a decision. Only the program
returned *after* the decision has finished can request physical steps. The
host chooses the capability on each call. The worker cannot elevate it.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

from .notebook_worker import pack, unpack, LIMIT
from .primitives import ExecutionPause, GraspRotationPauseException


from .api_reference import QUERIES, ACTIONS, PLAN_EDITS


def worker_command(root):
    """A private mount, PID and network namespace. The notebook sees no host home or data tree."""
    cmd = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-all",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "OPENBLAS_NUM_THREADS",
        "1",
        "--setenv",
        "OMP_NUM_THREADS",
        "1",
        "--setenv",
        "MALLOC_ARENA_MAX",
        "2",
    ]
    binds = [
        "/usr",
        "/lib",
        "/lib64",
        "/etc/ld.so.cache",
        sys.base_prefix,
        sys.prefix,
        str(root),
    ]
    # venv/bin/python may refer to a named (unversioned) symlink of the base interpreter.
    if os.path.islink(sys.executable):
        target = Path(os.readlink(sys.executable))
        if target.is_absolute():
            binds.append(str(target.parent.parent))
    for src in dict.fromkeys(binds):
        if Path(src).exists():
            cmd += ["--ro-bind", src, src]
    for name in ("notebook_worker.py", "values.py"):
        cmd += ["--ro-bind", str(Path(__file__).with_name(name)), "/worker/" + name]
    return cmd + [
        "--chdir",
        str(root),
        "--",
        sys.executable,
        "-I",
        "-B",
        "/worker/notebook_worker.py",
    ]


class EpisodeSandbox:
    # Reserve time for a worker restart before the 600 s MCP transport timeout.
    PROBE_TIMEOUT_S = 570.0
    INTERRUPT_GRACE_S = 2.0

    def __init__(self, ctrl):
        self.ctrl = ctrl
        self.last_interrupt = ""
        self.lock = threading.RLock()
        self.active = False
        self.probe_count = 0
        self.endpoint = None
        self._start()

    def _start(self):
        parent, child = socket.socketpair()
        with child:
            self.proc = subprocess.Popen(
                worker_command(self.ctrl.ledger.root),
                stdin=child,
                stdout=subprocess.DEVNULL,
                env={"PATH": os.defpath},
            )
        self.channel = Connection(parent.detach())

    def close(self):
        self.active = False
        self._stop()

    def _stop(self, *, force=False):
        if force and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self.channel.close()
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def _dispatch(self, name, args, kwargs, probing):
        group, _, field = name.rpartition(".")
        if group in ("cal", "kin"):
            obj = getattr(self.ctrl, group)
            if field.startswith("_") or field == "calibrate_from_step0":
                raise PermissionError("Calibration is fixed at episode start")
            if name in ("kin.q_min", "kin.q_max"):
                return getattr(obj, field)
            if not callable(getattr(type(obj), field, None)):
                raise AttributeError(name)
            return getattr(obj, field)(*args, **kwargs)
        if name not in QUERIES | ACTIONS | PLAN_EDITS:
            raise AttributeError(f"No exposed skill {name!r}. Use ctrl.help().")
        fn = getattr(self.ctrl, name)
        if not callable(fn):
            return fn
        if probing and name not in QUERIES:
            sig = inspect.signature(fn)
            if name not in ACTIONS or "dry_run" not in sig.parameters:
                raise PermissionError(f"{name} requires an action program. No simulation step sent.")
            bound = sig.bind(*args, **kwargs)
            if bound.arguments.get("dry_run", True) is not True:
                raise PermissionError("Live motion is unavailable during a decision")
            bound.arguments["dry_run"] = True
            return fn(*bound.args, **bound.kwargs)
        if name in ACTIONS and not probing:
            step = self.ctrl.bridge.step_count
            result = fn(*args, **kwargs)
            # A rejected live approach is still a failed precondition for the
            # next command. A preview can fail freely while comparing plans.
            if (
                isinstance(result, dict)
                and result.get("ok") is False
                and self.ctrl.bridge.step_count == step
                and not inspect.signature(fn).bind(*args, **kwargs).arguments.get("dry_run", False)
            ):
                self.ctrl._after_action(name, step, result)
            return result
        return fn(*args, **kwargs)

    def _run(self, mode, data, probing):
        with self.lock:
            try:
                return self._exchange(mode, data, probing)
            except (
                EOFError,
                BrokenPipeError,
                ConnectionResetError,
                TimeoutError,
            ) as exc:
                # Do not replay a program after a communication error. An action
                # before the failure may already have changed the physical scene.
                self._stop(force=probing and isinstance(exc, TimeoutError))
                self._start()
                self.last_interrupt = (
                    f"Notebook restarted ({type(exc).__name__}). Variables, functions, imports, "
                    "state entries and private /tmp files were cleared. WORK_DIR and robot history remain. "
                    f"Read live observations at step {self.ctrl.bridge.step_count} and "
                    "the action history before proceeding. No program was retried."
                )
                return False, self.last_interrupt

    def _exchange(self, mode, data, probing):
        if not probing:
            self.ctrl.begin_code_block()
        # Internal controller calls must never renew the budget for this cell.
        deadline = time.monotonic() + self.PROBE_TIMEOUT_S if probing else None
        hard_stop = deadline + self.INTERRUPT_GRACE_S if probing else None
        self.channel.send_bytes(pack([mode, data, deadline]))
        halted = False
        while True:
            remaining = hard_stop - time.monotonic() if probing else 570
            if remaining <= 0 or not self.channel.poll(remaining):
                raise TimeoutError("Robot notebook did not respond")
            item = unpack(self.channel.recv_bytes(LIMIT))
            if item[0] == "done":
                if probing and time.monotonic() >= deadline:
                    self.last_interrupt = (
                        "TimeoutError. Cell interrupted. Notebook kept variables, functions, imports, "
                        "state and /tmp files. Partial changes may remain. Verify unfinished values "
                        "and use a smaller or vectorized computation. No actions were sent."
                    )
                    return False, self.last_interrupt
                return bool(item[1]), str(item[2])
            if item[0] != "call" or halted:
                raise RuntimeError("Unexpected notebook request")
            if probing and time.monotonic() >= deadline:
                self.channel.send_bytes(pack(["timeout", None]))
                continue
            try:
                result = self._dispatch(*item[1:], probing=probing)
                reply = pack(["return", result])
            except (ExecutionPause, GraspRotationPauseException) as exc:
                halted = True
                reply = pack(["pause", str(exc)])
            except Exception as exc:
                if "Episode cancelled" in str(exc):
                    raise
                reply = pack(["error", f"{type(exc).__name__}: {exc}"])
            if probing and time.monotonic() >= deadline:
                # A synchronous controller call can outlast the timer. Give the worker
                # a chance to acknowledge cancellation once its reply is available.
                hard_stop = time.monotonic() + self.INTERRUPT_GRACE_S
                reply = pack(["timeout", None])
            self.channel.send_bytes(reply)

    def execute(self, code):
        return self._run("python", code, False)

    def summarize_namespace(self):
        ok, inventory = self._run("symbols", None, True)
        if ok and self.last_interrupt:
            return f"Most recent notebook interruption. {self.last_interrupt}\n{inventory}"
        return inventory

    def probe(self, tool, arguments):
        with self.lock:
            if not self.active or tool not in ("python", "skill"):
                raise PermissionError("No active planning decision")
            ctrl = self.ctrl
            # Finish the in-flight stereo pair before reading or modifying map caches.
            ctrl.stop_background_fusion()
            ctrl.mark_compute_start()
            before = ctrl.bridge.step_count
            cursor = len(ctrl.pending_images)
            ctrl.bridge.query_only = True
            try:
                data = arguments["code"] if tool == "python" else arguments
                ok, out = self._run(tool, data, True)
                if before != ctrl.bridge.step_count:
                    raise RuntimeError("Motion during notebook query")
                self.probe_count += 1
                paths = ctrl.pending_images[cursor:]
                if len(out) > 10000:
                    out = out[:6000] + "\n...[truncated]...\n" + out[-3700:]
                content = [
                    dict(
                        type="text",
                        text=f"[step {before}, 0 actions]\n" + (out or "(no output)"),
                    )
                ]
                for path in paths[-5:]:
                    img = ctrl.ledger.encode_image_b64(path)
                    content.append(dict(type="text", text=Path(path).name))
                    content.append(dict(type="image", data=img["data"], mimeType=img["mime_type"]))
                return dict(isError=not ok, content=content)
            finally:
                del ctrl.pending_images[cursor:]
                ctrl.bridge.query_only = False

    @contextlib.contextmanager
    def listening(self):
        notebook = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    request = json.loads(self.rfile.readline(1 << 20))
                    result = notebook.probe(request["name"], request.get("arguments", {}))
                except Exception as exc:
                    result = dict(isError=True, content=[dict(type="text", text=str(exc))])
                self.wfile.write(json.dumps(result).encode() + b"\n")

        with tempfile.TemporaryDirectory(prefix="umx-") as tmp:
            self.endpoint = str(Path(tmp) / "tools.sock")
            with socketserver.UnixStreamServer(self.endpoint, Handler) as server:
                thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
                thread.start()
                try:
                    yield self.endpoint
                finally:
                    self.active = False
                    server.shutdown()
                    thread.join()
                    self.endpoint = None

    @contextlib.contextmanager
    def decision(self):
        self.active = True
        try:
            yield
        finally:
            with self.lock:
                self.active = False
