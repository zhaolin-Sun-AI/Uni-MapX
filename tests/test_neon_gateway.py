"""Check the ACP transport offline. No CLI login or provider call is needed."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from services import neon_gateway as gateway


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(gateway.app.state, "root", tmp_path, raising=False)
    monkeypatch.setattr(gateway, "agents", {})
    monkeypatch.setattr(gateway, "stats", dict(gateway.stats))
    with TestClient(gateway.app) as app:
        yield app


def test_health_and_pause(client, tmp_path):
    assert client.get("/health").json()["native_tools"] == ["python", "skill"]
    invalid = {"notebook": str(tmp_path / "tools.sock"), "model": gateway.model}
    assert client.post("/session", json=invalid).status_code == 400
    (tmp_path / "PAUSE").touch()
    assert client.get("/health").json()["paused"]
    assert client.post("/session", json=invalid).status_code == 429


def test_quota_preserves_session_and_eof_resets_it(client):
    agent = AsyncMock()
    gateway.agents["local"] = agent
    agent.chat.side_effect = [RuntimeError("quota exhausted"), RuntimeError("ACP EOF")]
    response = client.post("/session/local/chat", json={})
    assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
    agent.close.assert_not_called()
    assert client.post("/session/local/chat", json={}).status_code == 404
    agent.close.assert_awaited_once()
    assert not gateway.agents


def test_acp_permissions_and_empty_response(client, tmp_path):
    async def replay():
        agent = gateway.Agent(tmp_path / "tools.sock", "test")
        agent.send = AsyncMock()
        stream = asyncio.StreamReader()

        def emit(msg):
            stream.feed_data(json.dumps(msg).encode() + b"\n")

        for i, name in enumerate(["skill", "python", "shell"]):
            emit(
                {
                    "id": i,
                    "method": "session/request_permission",
                    "params": {
                        "toolCall": {
                            "name": "call_mcp_tool",
                            "rawInput": {"ServerName": "robot", "ToolName": name},
                        },
                        "options": [
                            {"kind": "allow_once", "optionId": "yes"},
                            {"kind": "reject_once", "optionId": "no"},
                        ],
                    },
                }
            )
        emit({"id": 1, "result": {}})
        stream.feed_eof()
        agent.proc = SimpleNamespace(stdout=stream, returncode=0)
        try:
            with pytest.raises(RuntimeError, match="empty or unavailable"):
                await agent.rpc("session/prompt", {}, agent.folder)
            answers = [
                call.args[0]["result"]["outcome"]["optionId"] for call in agent.send.await_args_list[1:]
            ]
            assert answers == ["yes", "yes", "no"]
        finally:
            await agent.close()

    asyncio.run(replay())
