"""Zero-dependency JSON-RPC 2.0 stdio MCP server exposing WEIGHT.LAB in Code Mode."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from code_mode import DEFAULT_WORKER_URL, WspClient, execute_code, search_sdk_docs

SERVER_INFO = {"name": "weight-lab", "version": "1.0.0"}
PROTOCOL_VERSION = "2024-11-05"
MAX_FRAME_BYTES = 4 * 1024 * 1024

MCP_TOOLS = [
    {
        "name": "wsp_status",
        "description": "Inspect the live WEIGHT.LAB worker state: loaded model, architecture, layer mixer types, active edits, KL health, and saved per-model history.",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "wsp_search",
        "description": "Search the WEIGHT.LAB Python SDK (`wsp.*`) reference by keyword (e.g. 'concept', 'patch', 'cartograph', 'lens', 'svd', 'history') or pass '' for the full method index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query (leave empty for full method index)."}
            },
        },
    },
    {
        "name": "wsp_execute",
        "description": "Execute a multi-step Python script in the WEIGHT.LAB Code Mode sandbox with pre-bound `wsp` SDK (`wsp.scan`, `wsp.lens`, `wsp.weights`, `wsp.cartograph`, `wsp.map_concept`, `wsp.steer`, `wsp.patch`, `wsp.patch_batch`, `wsp.chat`, `wsp.eval`, `wsp.kl`, `wsp.undo`, `wsp.save_patch`, `wsp.history`). All edits sync live to the browser 3D Neural Orb.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python script using `wsp.*`, `math`, and `json`. Assign `result` or print()."}
            },
            "required": ["code"],
        },
    },
]


def _make_client() -> WspClient:
    return WspClient(base_url=os.environ.get("WSP_URL", DEFAULT_WORKER_URL))


def _handle_tool_call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(args, dict):
        args = {}
    wsp = _make_client()
    try:
        if name == "wsp_status":
            st = wsp.status()
            kl = wsp.kl() if st.get("loaded") else None
            hist = wsp.history() if st.get("loaded") else None
            payload = {
                "status": {k: v for k, v in st.items() if k != "shape_signature"},
                "kl": kl,
                "history": hist,
            }
            return {"content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}]}
        if name == "wsp_search":
            docs = search_sdk_docs(str(args.get("query", "")))
            return {"content": [{"type": "text", "text": docs}]}
        if name == "wsp_execute":
            res = execute_code(str(args.get("code", "")), wsp)
            return {
                "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                "isError": not bool(res.get("ok")),
            }
        return {"content": [{"type": "text", "text": f"Unknown tool: {name}"}], "isError": True}
    except Exception as exc:
        return {"content": [{"type": "text", "text": f"Error: {type(exc).__name__}: {exc}"}], "isError": True}


def _handle_request(req: Any) -> dict[str, Any] | None:
    if not isinstance(req, dict):
        return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object."}}
    req_id = req.get("id")
    method = req.get("method")
    if not isinstance(method, str):
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request: missing string method."}}

    params = req.get("params")
    if params is not None and not isinstance(params, dict):
        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected JSON object."}}
    params = params or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        res = _handle_tool_call(str(params.get("name", "")), params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": res}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def _read_exact(stream, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _read_message(stream) -> tuple[Any | None, bool]:
    """Read newline-delimited JSON-RPC or header-framed (Content-Length in any header order) JSON-RPC."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(b"{") or stripped.startswith(b"["):
            return json.loads(stripped.decode("utf-8")), False

        # Header-framed LSP/MCP message (handles Content-Type before Content-Length)
        headers: dict[str, str] = {}
        cur = line
        while cur and cur not in (b"\r\n", b"\n"):
            if b":" in cur:
                k, v = cur.split(b":", 1)
                headers[k.decode("ascii", errors="ignore").strip().lower()] = v.decode("ascii", errors="ignore").strip()
            cur = stream.readline()
        if "content-length" not in headers:
            raise ValueError("Missing Content-Length header.")
        length = int(headers["content-length"])
        if length <= 0 or length > MAX_FRAME_BYTES:
            raise ValueError(f"Invalid Content-Length: {length}")
        body = _read_exact(stream, length)
        if len(body) < length:
            return None, True
        return json.loads(body.decode("utf-8")), True


def _write_message(stream, msg: dict[str, Any], framed: bool) -> None:
    raw = json.dumps(msg, ensure_ascii=False).encode("utf-8")
    if framed:
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def main() -> None:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        try:
            req, framed = _read_message(stdin)
        except Exception as exc:
            sys.stderr.write(f"[weight-lab mcp] parse error: {exc}\n")
            sys.stderr.flush()
            continue
        if req is None:
            break
        try:
            resp = _handle_request(req)
        except Exception as exc:
            req_id = req.get("id") if isinstance(req, dict) else None
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"}}
        if resp is not None:
            _write_message(stdout, resp, framed)


if __name__ == "__main__":
    main()
