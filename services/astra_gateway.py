"""Local Astra High transport for a single host. A new model thread per episode.

Each /chat is one native model turn. The planner can invoke the episode's
MCP server while composing that turn. Only the eventual answer is an action
program. No shell, file browser, inter-episode memory, or model delegation.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import uuid

from fastapi import FastAPI, HTTPException
import uvicorn

MODEL = "gpt-6.3-astra"
TOOLS = Path(__file__).with_name("decision_tools.py").resolve()
app = FastAPI()
sessions = {}


def command(endpoint):
    config = {
        "model_reasoning_effort": "high",
        "developer_instructions": (
            "Act as the robot planner. Use only the supplied observations and the two robot notebook "
            "tools. Use them autonomously within the turn. Return just the final action program or DONE."
        ),
        "mcp_servers.robot.command": sys.executable,
        "mcp_servers.robot.args": [str(TOOLS), endpoint],
        "mcp_servers.robot.required": True,
        "mcp_servers.robot.tool_timeout_sec": 625,
    }
    argv = [
        shutil.which("codex") or "codex",
        "exec",
        "--skip-git-repo-check",
        "--json",
        "--sandbox",
        "read-only",
        "-m",
        MODEL,
    ]
    for feature in ("shell_tool", "view_image", "image_generation", "multi_agent", "sleep_tool"):
        argv += ["--disable", feature]
    for key, val in config.items():
        argv += ["-c", f"{key}={json.dumps(val)}"]
    return argv


@app.get("/health")
def health():
    return dict(ok=True, model=MODEL, active=len(sessions), native_tools=["python", "skill"])


@app.post("/session")
async def new_session(q: dict):
    if q.get("model") != MODEL:
        raise HTTPException(400, "Unsupported model")
    endpoint = Path(q["notebook"])
    if not endpoint.is_socket() or endpoint.name != "tools.sock" or endpoint.stat().st_uid != os.getuid():
        raise HTTPException(400, "Local robot notebook required")
    sid = uuid.uuid4().hex
    root = app.state.root / "sessions" / sid
    root.mkdir(mode=0o700, parents=True)
    (root / "empty").mkdir()
    (root / "meta.json").write_text(json.dumps(dict(model=MODEL, cwd=q["cwd"])))
    sessions[sid] = dict(path=root, argv=command(str(endpoint)), lock=asyncio.Lock(), thread=None, i=0)
    return dict(session_id=sid)


@app.delete("/session/{sid}")
async def close(sid: str):
    sessions.pop(sid, None)
    return {}


async def infer(session, q, folder):
    argv = session["argv"].copy()
    if session["thread"]:
        argv.append("resume")
    for i, img in enumerate(q["images"]):
        f = folder / f"{i:02d}.jpg"
        f.write_bytes(base64.b64decode(img["data"], validate=True))
        argv.extend(["-i", str(f)])
    if session["thread"]:
        argv.append(session["thread"])
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CODEX_THREAD_ID", "CODEX_SESSION_ID", "CODEX_CI", "CODEX_TOOL_CALL_ID")
    }
    proc = await asyncio.create_subprocess_exec(
        *argv,
        "-",
        cwd=session["path"] / "empty",
        env=env,
        stdin=-1,
        stdout=-1,
        stderr=-1,
        start_new_session=True,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(q["text"].encode()), q.get("timeout_s", 480))
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if proc.returncode is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            await proc.wait()
        raise HTTPException(504, "Planner timeout")
    events = [json.loads(line) for line in out.splitlines() if line.startswith(b"{")]
    if not events or proc.returncode or events[-1].get("type") != "turn.completed":
        busy = any(
            s in (out + err).lower()
            for s in [b"quota", b"rate limit", b"overloaded", b"usage limit", b"429 too many"]
        )
        print("planner unavailable", folder.name, proc.returncode, "busy", busy, flush=True)
        if busy:
            raise HTTPException(429, "Relay busy", headers={"Retry-After": "45"})
        raise HTTPException(502, "No complete model turn")
    thread = next(i["thread_id"] for i in events if i["type"] == "thread.started")
    if session["thread"] not in (None, thread):
        raise HTTPException(502, "Planner thread changed")
    session["thread"] = thread
    items = [e["item"] for e in events if e["type"] == "item.completed"]
    messages = [i["text"] for i in items if i["type"] == "agent_message"]
    if not messages:
        raise HTTPException(502, "Missing answer")
    calls = []
    for item in items:
        if item["type"] != "mcp_tool_call":
            continue
        if item["server"] != "robot" or item["tool"] not in ("python", "skill"):
            raise HTTPException(502, "Unexpected tool")
        results = (item.get("result") or {}).get("content", [])
        outputs = []
        for block in results:
            if block["type"] == "text":
                outputs.append(block["text"])
            elif block["type"] == "image":
                f = folder / f"probe_{len(calls):02}_{len(outputs)}.jpg"
                f.write_bytes(base64.b64decode(block["data"]))
                outputs.append(f.name)
        calls.append(
            dict(tool=item["tool"], arguments=item["arguments"], outputs=outputs, status=item["status"])
        )
    (folder / "probes.json").write_text(json.dumps(calls, ensure_ascii=False))
    return dict(text=messages[-1], model=MODEL, usage=events[-1]["usage"], tool_calls=len(calls))


@app.post("/session/{sid}/chat")
async def chat(sid: str, q: dict):
    if sid not in sessions:
        raise HTTPException(404)
    session = sessions[sid]
    async with session["lock"]:
        start = time.monotonic()
        folder = session["path"] / f"{session['i']:02d}"
        session["i"] += 1
        folder.mkdir()
        (folder / "message.txt").write_text(q["text"])
        reply = await infer(session, q, folder)
        reply["latency_s"] = round(time.monotonic() - start, 3)
        (folder / "reply.json").write_text(json.dumps(reply, ensure_ascii=False))
        print(
            time.strftime("%FT%T"), sid, folder.name, reply["latency_s"], reply["tool_calls"], flush=True
        )
        return reply


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18933)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    app.state.root = args.log_dir.resolve()
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
