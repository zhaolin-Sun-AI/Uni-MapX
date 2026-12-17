"""Small stdio MCP adapter. Only the episode owner can open its local socket."""

import json
import socket
import sys

TOOLS = [
    dict(
        name="python",
        description=(
            "Run Python in the persistent robot notebook. Use print(), numpy as np, cv2, math, "
            "state, ctrl and ctrl.show_image(). Read sensors, call zero-step skills and preview motions. "
            "No physical actions. Variables persist into later tools and the final action program."
        ),
        inputSchema=dict(
            type="object",
            properties={"code": {"type": "string"}},
            required=["code"],
            additionalProperties=False,
        ),
    ),
    dict(
        name="skill",
        description=(
            "Call one public controller query by name, e.g. help, locate, solve_pose, geometry_view or plan. "
            "Pass keyword arguments in kwargs. Motions with a preview are dry runs. "
            "The complete value is also available in the notebook as _result."
        ),
        inputSchema=dict(
            type="object",
            properties={
                "name": {"type": "string"},
                "kwargs": {"type": "object", "additionalProperties": True},
            },
            required=["name"],
            additionalProperties=False,
        ),
    ),
]


for tool in TOOLS:
    tool["annotations"] = {"readOnlyHint": True, "openWorldHint": False, "destructiveHint": False}


def rpc(path, request):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(600)
        conn.connect(path)
        conn.sendall(json.dumps(request).encode() + b"\n")
        with conn.makefile("rb") as f:
            return json.loads(f.readline())


def dispatch(path, method, params):
    if method == "initialize":
        return dict(
            protocolVersion=params.get("protocolVersion", "2025-06-18"),
            capabilities={"tools": {}},
            serverInfo=dict(name="unimapx", version="2"),
        )
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        try:
            return rpc(path, params)
        except (OSError, ValueError) as exc:
            return dict(isError=True, content=[dict(type="text", text=f"Notebook unavailable: {exc}")])
    if method == "ping":
        return {}
    raise ValueError("Unsupported method")


def main(path):
    for line in sys.stdin:
        msg = json.loads(line)
        if "id" not in msg:
            continue
        reply = {"jsonrpc": "2.0", "id": msg["id"]}
        try:
            reply["result"] = dispatch(path, msg["method"], msg.get("params", {}))
        except (KeyError, ValueError) as exc:
            reply["error"] = {"code": -32601, "message": str(exc)}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
