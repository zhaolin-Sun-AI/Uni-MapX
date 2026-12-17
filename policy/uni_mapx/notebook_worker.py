"""Persistent, unprivileged notebook interpreter and value-only controller RPC."""

from __future__ import annotations

import ast
import contextlib
import io
import linecache
import math
import os
import signal
import sys
import time
import traceback
from multiprocessing.connection import Connection
from pathlib import Path

import msgpack
import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from values import ClearanceMM, IKSolution, SolutionSet
else:
    from .values import ClearanceMM, IKSolution, SolutionSet

# A generated program may send arbitrary bytes. Never unpickle a worker response.
LIMIT = 32 << 20


def _encode(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind not in "buifc":
            raise ValueError("Only numeric arrays can cross the notebook boundary")
        return msgpack.ExtType(1, pack([obj.dtype.str, list(obj.shape), obj.tobytes()]))
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, tuple):
        return msgpack.ExtType(2, pack(list(obj)))
    if isinstance(obj, IKSolution):
        return msgpack.ExtType(3, pack(vars(obj)))
    if isinstance(obj, SolutionSet):
        return msgpack.ExtType(4, pack(dict(obj.items())))
    if isinstance(obj, ClearanceMM):
        return msgpack.ExtType(5, pack(list(obj)))
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Unsupported value {type(obj).__name__}")


def _decode(tag, data):
    value = unpack(data)
    if tag == 1:
        dtype, shape, buf = value
        if not isinstance(dtype, str) or len(dtype) > 5 or np.dtype(dtype).kind not in "buifc":
            raise ValueError("Invalid array dtype")
        if not isinstance(buf, bytes) or not isinstance(shape, list) or len(shape) > 8:
            raise ValueError("Invalid array")
        return np.frombuffer(buf, dtype=dtype).reshape(tuple(shape)).copy()
    if tag == 2:
        return tuple(value)
    if tag == 3:
        return IKSolution(**value)
    if tag == 4:
        return SolutionSet(value)
    if tag == 5:
        return ClearanceMM(*value)
    raise ValueError("Unknown notebook value")


def pack(value):
    data = msgpack.packb(value, default=_encode, use_bin_type=True, strict_types=True)
    if len(data) > LIMIT:
        raise ValueError("Reduce the size of this query")
    return data


def unpack(data):
    return msgpack.unpackb(data, raw=False, strict_map_key=False, ext_hook=_decode)


class Pause(BaseException):
    pass


class ProbeTimeout(BaseException):
    """Interrupt the active cell even if its code catches Exception."""


def interrupt_cell(signum, frame):
    raise ProbeTimeout


def arm_timer(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ProbeTimeout
    signal.setitimer(signal.ITIMER_REAL, remaining)


class Proxy:
    """No host objects or file handles are exposed through ctrl."""

    # All proxies, including saved bound methods, share the current cell's clock.
    deadline = None

    def __init__(self, channel, prefix=""):
        self.channel = channel
        self.prefix = prefix

    def __getattr__(self, name):
        key = self.prefix + name
        if key in ("kin", "cal"):
            return Proxy(self.channel, key + ".")

        def invoke(*args, **kwargs):
            request = pack(["call", key, args, kwargs])
            # Do not interrupt a framed RPC halfway through. The host also enforces
            # the deadline. Consume its entire reply before resuming Python.
            if Proxy.deadline is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
            self.channel.send_bytes(request)
            response = self.channel.recv_bytes(LIMIT)
            if Proxy.deadline is not None:
                arm_timer(Proxy.deadline)
            status, value = unpack(response)
            if status == "timeout":
                raise ProbeTimeout
            if status == "pause":
                raise Pause(value)
            if status != "return":
                raise RuntimeError(value)
            return value

        if key in ("kin.q_min", "kin.q_max", "last_pick_result", "last_anomaly"):
            return invoke()
        return invoke


def run_cell(code, ns, seq):
    filename = f"<robot-cell-{seq}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    tree = ast.parse(code, filename)
    # Display the final expression like a notebook, without evaluating it twice.
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, filename, "exec"), ns)
    if last:
        value = eval(compile(ast.Expression(last.value), filename, "eval"), ns)
        if value is not None:
            print(value)
            ns["_"] = value


def main():
    import cv2
    import resource

    # On large hosts OpenCV reserves a thread + allocator arena per core.
    # A single resize can otherwise exhaust the worker's address space.
    cv2.setNumThreads(1)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    channel = Connection(os.dup(0))
    sys.stdin = open(os.devnull)
    ctrl = Proxy(channel)
    ns = dict(ctrl=ctrl, np=np, math=math, cv2=cv2, state={}, WORK_DIR=os.getcwd())
    initial = set(ns)
    for seq in range(1, sys.maxsize):
        try:
            mode, payload, deadline = unpack(channel.recv_bytes(LIMIT))
        except EOFError:
            return
        stream = io.StringIO()
        ok = True
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            try:
                if deadline is not None:
                    previous = signal.signal(signal.SIGALRM, interrupt_cell)
                    Proxy.deadline = deadline
                    arm_timer(deadline)
                ns["ctrl"] = ctrl
                if mode == "skill":
                    fn = ctrl
                    for part in payload["name"].removeprefix("ctrl.").split("."):
                        if part.startswith("_") or not part.isidentifier():
                            raise ValueError("Use a public skill name")
                        fn = getattr(fn, part)
                    ns["_result"] = fn(**payload.get("kwargs", {}))
                    print(ns["_result"])
                elif mode == "symbols":
                    print(
                        "Live notebook variables",
                        {
                            k: type(v).__name__
                            for k, v in ns.items()
                            if k not in initial and not k.startswith("_")
                        },
                    )
                    print("state keys", list(ns["state"])[:50])
                else:
                    run_cell(payload, ns, seq)
            except ProbeTimeout:
                ok = False
            except Pause as exc:
                print(exc)
            except BaseException:
                ok = False
                print("[REPL ERROR]", traceback.format_exc()[-5000:])
            finally:
                if deadline is not None:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    Proxy.deadline = None
                    signal.signal(signal.SIGALRM, previous)
        out = stream.getvalue().strip()
        if len(out) > 24000:
            out = out[:12500] + "\n...[truncated]...\n" + out[-10500:]
        channel.send_bytes(pack(["done", ok, out]))


if __name__ == "__main__":
    main()
