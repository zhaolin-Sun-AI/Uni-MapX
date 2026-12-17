"""Neon subscription transport for the frozen Uni-MapX decision MCP."""

import argparse
import asyncio
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException

TOOLS = Path(__file__).with_name("decision_tools.py").resolve()
model = "gemini-4-neon-high"
app = FastAPI()
agents = {}
stats = {"chats": 0, "tools": 0, "errors": 0, "denied": 0}
instruction = "Act as the robot planner. Use only the supplied observations and the two robot notebook tools. Use them autonomously within the turn. Return just the final action program or DONE."


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False))


def cli_env():
    return {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "SSH_CONNECTION",
            "SSH_CLIENT",
            "USER",
            "LANG",
            "PATH",
            "HOME",
            "SHELL",
            "TMPDIR",
            "LOGNAME",
            "TZ",
            "XDG_RUNTIME_DIR",
            "HTTPS_PROXY",
            "HTTP_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "https_proxy",
            "http_proxy",
            "all_proxy",
            "no_proxy",
            "SSL_CERT_FILE",
        )
    }


def check_account():
    expected = os.environ.get("NEON_EXPECTED_ACCOUNT")
    if not expected:
        return
    login = subprocess.run(
        ["agy", "login", "--status"],
        timeout=30,
        check=False,
        env=cli_env(),
        capture_output=True,
        text=True,
    )
    match = re.search(
        r"Signed in as\s+([^\s()]+@[^\s()]+)", login.stdout + "\n" + login.stderr, re.IGNORECASE
    )
    if login.returncode or not match or match[1].casefold() != expected.casefold():
        raise RuntimeError("Awaiting the requested agy sign-in")


class Agent:
    def __init__(self, endpoint, home):
        self.endpoint = str(endpoint)
        self.uid = uuid.uuid4().hex
        self.folder = app.state.root / "sessions" / self.uid
        self.folder.mkdir(mode=0o700, parents=True)
        save(self.folder / "meta.json", {"model": model, "cwd": home})
        self.cwd = tempfile.TemporaryDirectory(prefix="umx-neon-", dir="/dev/shm")
        self.i = self.rid = 0
        self.lock = asyncio.Lock()
        self.proc = None
        self.last = time.time()

    async def close(self):
        if self.proc and self.proc.returncode is None:
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), 4)
            except TimeoutError:
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), 4)
                except TimeoutError:
                    self.proc.kill()
                    await self.proc.wait()
        self.cwd.cleanup()

    async def start(self):
        await asyncio.to_thread(check_account)
        env = cli_env()
        with (self.folder / "acp.log").open("ab") as f:
            self.proc = await asyncio.create_subprocess_exec(
                "agy",
                "acp",
                "--stdio",
                "--sandbox",
                "--include-default-customizations=false",
                cwd=self.cwd.name,
                env=env,
                stdin=-1,
                stdout=-1,
                stderr=f,
                limit=32 * 1024**2,
            )
        await self.rpc("initialize", {"protocolVersion": 1, "clientCapabilities": {}})
        server = {
            "name": "robot",
            "command": sys.executable,
            "args": [str(TOOLS), self.endpoint],
            "env": [],
        }
        v = await self.rpc("session/new", {"cwd": self.cwd.name, "mcpServers": [server]})
        self.sid = v["sessionId"]
        await self.rpc("session/set_model", {"sessionId": self.sid, "modelId": model})
        save(self.folder / "selection.json", {"model": model, "selected": True})

    async def send(self, obj):
        self.proc.stdin.write(json.dumps(dict(jsonrpc="2.0", **obj)).encode() + b"\n")
        await self.proc.stdin.drain()

    async def rpc(self, m, params, folder=None):
        self.rid += 1
        await self.send({"method": m, "params": params, "id": self.rid})
        chunks = []
        probes = []
        diagnostics = []
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                raise RuntimeError("ACP EOF")
            msg = json.loads(line)
            if "method" not in msg and msg.get("id") == self.rid:
                if "error" in msg:
                    raise RuntimeError(str(msg["error"])[:450])
                v = msg["result"]
                if folder is None:
                    return v
                save(folder / "probes.json", probes)
                text = "".join(chunks).strip()
                if not text or (
                    "```" not in text
                    and (
                        quota_denied(text)
                        or re.search(
                            "quota|resource.exhausted|unable to generate|rate limit|provider error|model not specified|temporarily unavailable",
                            text,
                            re.IGNORECASE,
                        )
                    )
                ):
                    raise RuntimeError(
                        "empty or unavailable: " + text[:250] + " " + str(diagnostics)[-220:]
                    )
                return {
                    "text": text,
                    "usage": v.get("usage", {}),
                    "stop_reason": v.get("stopReason"),
                    "tool_calls": len(probes),
                    "model": model,
                }
            if msg.get("method") == "session/request_permission":
                par = msg["params"]
                call = par.get("toolCall", {})
                a = call.get("rawInput") or call.get("args") or {}
                ok = (
                    call.get("name") == "call_mcp_tool"
                    and a.get("ServerName") == "robot"
                    and a.get("ToolName") in ("python", "skill")
                )
                opts = [
                    x["optionId"]
                    for x in par["options"]
                    if x["kind"] == ("allow_once" if ok else "reject_once")
                ]
                if not ok:
                    stats["denied"] += 1
                outcome = (
                    {"outcome": "selected", "optionId": opts[0]} if opts else {"outcome": "cancelled"}
                )
                await self.send({"id": msg["id"], "result": {"outcome": outcome}})
                continue
            if msg.get("method") != "session/update":
                continue
            u = msg["params"]["update"]
            kind = u.get("sessionUpdate")
            if kind == "agent_message_chunk":
                chunks.append(u.get("content", {}).get("text", ""))
            if kind == "tool_call_update" and u.get("status") in (
                "completed",
                "failed",
            ):
                a = u.get("rawInput") or u.get("args") or {}
                if u.get("name") == "call_mcp_tool" and a.get("ServerName") == "robot" and folder:
                    outputs = []
                    for b in u.get("content") or []:
                        c = b.get("content", {})
                        if c.get("type") == "text":
                            outputs.append(c.get("text", ""))
                        if c.get("type") == "image":
                            name = f"probe_{len(probes):02d}_{len(outputs)}.jpg"
                            (folder / name).write_bytes(base64.b64decode(c["data"]))
                            outputs.append(name)
                    probes.append(
                        {
                            "tool": a.get("ToolName"),
                            "arguments": a.get("Arguments"),
                            "outputs": outputs or [str(u.get("rawOutput", ""))[:10000]],
                            "status": u["status"],
                        }
                    )
                    stats["tools"] += 1
                    save(folder / "probes.json", probes)
                elif folder:
                    with (folder / "other.log").open("a") as f:
                        print(u.get("name"), u.get("status"), file=f)
            if kind in ("error", "status"):
                diagnostics.append(str(u)[:200])

    async def chat(self, q):
        self.last = time.time()
        folder = self.folder / f"{self.i:02d}"
        folder.mkdir()
        self.i += 1
        text = q["text"]
        (folder / "message.txt").write_text(text)
        blocks = [{"type": "text", "text": (instruction + "\n\n" if self.i == 1 else "") + text}]
        for k, img in enumerate(q.get("images", [])):
            (folder / f"{k:02d}.jpg").write_bytes(base64.b64decode(img["data"]))
            blocks.append(
                {
                    "type": "image",
                    "data": img["data"],
                    "mimeType": img.get("mime_type", "image/jpeg"),
                }
            )
        reply = await asyncio.wait_for(
            self.rpc("session/prompt", {"sessionId": self.sid, "prompt": blocks}, folder),
            q.get("timeout_s", 480),
        )
        reply["latency_s"] = round(time.time() - self.last, 3)
        reply["timeout_s"] = q.get("timeout_s", 480)
        save(folder / "reply.json", reply)
        self.last = time.time()
        stats["chats"] += 1
        print(
            self.uid[:8],
            self.i,
            reply["latency_s"],
            reply["tool_calls"],
            len(reply["text"]),
            flush=True,
        )
        return reply


def quota_denied(text):
    return bool(
        re.search(
            r"quota.{0,60}(?:reached|exhaust|exceed|refresh|reset|deplet)|(?:weekly|five.hour) limit (?:reached|exhausted|exceeded)|individual limit reached",
            text,
            re.IGNORECASE,
        )
    )


def check():
    if (app.state.root / "PAUSE").exists():
        raise HTTPException(429, "Paused", headers={"Retry-After": "30"})


def handle_error(e):
    stats["errors"] += 1
    print("Transport error", type(e).__name__, flush=True)
    if quota_denied(str(e)):
        raise HTTPException(429, "Neon quota exhausted", headers={"Retry-After": "60"})


@app.get("/health")
async def health():
    return {
        "ok": True,
        "model": model,
        "native_tools": ["python", "skill"],
        "active": len(agents),
        "stats": stats,
        "paused": (app.state.root / "PAUSE").exists(),
    }


@app.post("/session")
async def open_session(q: dict):
    check()
    endpoint = Path(q["notebook"])
    if (
        q.get("model") != model
        or not endpoint.is_socket()
        or endpoint.name != "tools.sock"
        or endpoint.stat().st_uid != os.getuid()
    ):
        raise HTTPException(400, "Bad session")
    a = Agent(endpoint, q["cwd"])
    try:
        await asyncio.wait_for(a.start(), 90)
    except Exception as e:
        await a.close()
        handle_error(e)
        raise HTTPException(503, "Neon unavailable")
    agents[a.uid] = a
    return {"session_id": a.uid, "model": model}


@app.delete("/session/{sid}")
async def close(sid: str):
    a = agents.pop(sid, None)
    if a:
        await a.close()
    return {"closed": sid}


@app.post("/session/{sid}/chat")
async def chat(sid: str, q: dict):
    check()
    if sid not in agents:
        raise HTTPException(404, "session lost")
    a = agents[sid]
    async with a.lock:
        try:
            return await a.chat(q)
        except Exception as e:
            # Quota pauses keep the ACP session alive. Other failures rebuild from the ledger.
            handle_error(e)
            await close(sid)
            raise HTTPException(404, "reset planner session")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18948)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    app.state.root = args.log_dir.resolve()
    app.state.root.mkdir(parents=True, exist_ok=True, mode=0o700)
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
