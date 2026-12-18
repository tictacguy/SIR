"""Security tests for the local web dashboard (sir.ui.server)."""

from __future__ import annotations

import json
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from sir.ui import server  # noqa: E402
from tests.conftest import FakeProvider, search  # noqa: E402

BASE = "http://127.0.0.1:7437"
ORIGIN = {"origin": BASE, "host": "127.0.0.1:7437"}  # TestClient sends "testserver" otherwise


@pytest.fixture
def token(tmp_path):
    return server.configure(port=7437, memory=str(tmp_path / "dags.bin"), tools=[search], tools_source="t.py")


@pytest.fixture
def client(token):
    return TestClient(server.app, base_url=BASE)


def _auth(token):
    return {server.TOKEN_HEADER: token}


# ── HTTP ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [
    "/static/..%2F..%2Fpyproject.toml",
    "/static/%2e%2e/%2e%2e/pyproject.toml",
    "/static/../../pyproject.toml",
    "/static/..%2F..%2F..%2F..%2F..%2Fetc%2Fpasswd",
])
def test_static_files_cannot_escape_static_dir(client, path):
    r = client.get(path)
    assert r.status_code == 404
    assert "build-system" not in r.text and "root:" not in r.text


def test_static_file_inside_static_dir_is_served(client):
    name = next(p.name for p in server.STATIC_DIR.iterdir() if p.is_file())
    assert client.get(f"/static/{name}").status_code == 200


def test_foreign_host_header_is_rejected(client):
    # DNS rebinding: the browser sends the attacker's host name.
    assert client.get("/", headers={"host": "evil.example:7437"}).status_code == 400


def test_api_requires_token(client, token):
    assert client.get("/api/memory").status_code == 401
    assert client.get("/api/memory", headers=_auth("wrong")).status_code == 401
    assert client.get("/api/memory", headers=_auth(token)).status_code == 200
    tools = client.get("/api/tools", headers=_auth(token)).json()
    assert [t["name"] for t in tools["tools"]] == ["search"]


def test_index_is_public_but_carries_no_token(client, token):
    r = client.get("/")
    assert r.status_code == 200 and token not in r.text


# ── WebSocket ──────────────────────────────────────────────────────

def test_websocket_from_foreign_origin_is_refused(client, token):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/run", headers={"origin": "https://evil.example", "host": "127.0.0.1:7437"}) as ws:
            ws.send_json({"token": token, "prompt": "x"})
            ws.receive_json()
    assert exc.value.code == server.WS_POLICY_VIOLATION


def test_websocket_requires_token(client):
    with client.websocket_connect("/ws/run", headers=ORIGIN) as ws:
        ws.send_json({"prompt": "x"})
        msg = ws.receive_json()
        assert msg["type"] == "error" and "token" in msg["message"]


def test_client_cannot_choose_the_tools_module(tmp_path, client):
    marker = tmp_path / "executed"
    evil = tmp_path / "evil.py"
    evil.write_text(f"open({str(marker)!r}, 'w').write('x')\n")
    token = server.configure(port=7437, memory=str(tmp_path / "m.bin"), tools=[])  # no tools loaded
    with client.websocket_connect("/ws/run", headers=ORIGIN) as ws:
        ws.send_json({"token": token, "prompt": "x", "tools_module": str(evil)})
        msg = ws.receive_json()
    assert msg["type"] == "error" and "--tools" in msg["message"]
    assert not marker.exists()


def test_env_file_is_not_loaded_for_clients(tmp_path, client, token, monkeypatch):
    (tmp_path / ".env").write_text("SIR_UI_TEST_SECRET=leaked\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SIR_UI_TEST_SECRET", raising=False)
    fake = FakeProvider({"s": [{"id": "s1", "t": "search", "a": {"query": "x"}}], "fs": "s1"})
    monkeypatch.setattr(server, "_make_provider", lambda *a, **k: fake)
    monkeypatch.setattr(server, "_make_embed_provider", lambda *a, **k: None)
    with client.websocket_connect("/ws/run", headers=ORIGIN) as ws:
        ws.send_json({"token": token, "prompt": "look up x"})
        msgs = []
        while True:
            try:
                msgs.append(ws.receive_json())
            except WebSocketDisconnect:
                break
            if msgs[-1]["type"] in ("result", "error"):
                break
    assert "SIR_UI_TEST_SECRET" not in os.environ
    result = msgs[-1]
    assert result["type"] == "result", msgs
    assert result["final_result"] == "result for x"
    assert len(fake.calls) == 1


# ── start-up ───────────────────────────────────────────────────────

def test_load_tools_from_operator_file(tmp_path):
    f = tmp_path / "tools.py"
    f.write_text("from sir import tool\n\n@tool\ndef ping() -> str:\n    'Ping.'\n    return 'pong'\n")
    assert [t.name for t in server.load_tools(f)] == ["ping"]
    with pytest.raises(FileNotFoundError):
        server.load_tools(tmp_path / "missing.py")


@pytest.mark.parametrize("host,expected", [
    ("127.0.0.1", True), ("localhost", True), ("::1", True), ("[::1]", True),
    ("0.0.0.0", False), ("192.168.1.10", False), ("example.com", False),
])
def test_loopback_detection(host, expected):
    assert server._is_loopback(host) is expected


def test_tokens_are_random_and_long():
    a, b = server.configure(), server.configure()
    assert a != b and len(a) >= 40
    json.dumps(a)  # plain string


def test_websocket_with_foreign_host_is_refused(client, token):
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/run", headers={"origin": BASE, "host": "evil.example:7437"}) as ws:
            ws.send_json({"token": token, "prompt": "x"})
            ws.receive_json()
    assert exc.value.code == server.WS_POLICY_VIOLATION
