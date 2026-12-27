"""Universal Co-Pilot LLM client supporting OpenAI-compatible, Gemini, and Anthropic APIs with Code Mode."""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from code_mode import WspClient, execute_code, search_sdk_docs

COPILOT_SYSTEM_PROMPT = (
    "You are the WEIGHT.LAB Co-Pilot, an expert mechanistic interpretability and Weight-Space Programming assistant. "
    "You help the user inspect and surgically modify a local open-weight neural network (the 'patient') in real time. "
    "You have 3 Code Mode tools:\n"
    "1. `wsp_status` — inspect loaded model, architecture, active edits, and health.\n"
    "2. `wsp_search(query)` — look up exact `wsp.*` Python SDK methods.\n"
    "3. `wsp_execute(code)` — run a Python script using the pre-bound `wsp` SDK (all changes sync live to the user's 3D orb).\n\n"
    "Operating discipline:\n"
    "- Inspect before editing (`wsp.status()`, `wsp.map_concept()`, `wsp.scan()`, `wsp.cartograph()`).\n"
    "- Prefer `op='set_scale'` for idempotent baseline-relative neuron scaling, or `wsp.steer(+/-)` for concept steering/dual-sublayer erasure.\n"
    "- After any edit, ALWAYS verify fluency with `wsp.chat(...)` and check `wsp.kl()` (`<0.06` healthy, `0.06-1.5` shifted, `>=1.5` damaged). If damaged or gibberish, undo and retry gentler.\n"
    "- Report exact measured outputs and numbers in concise plain English."
)

TOOL_DEFS = [
    {
        "name": "wsp_status",
        "description": "Get live status of the loaded local model: architecture, layers, active edits, neutral KL, and recent history.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "wsp_search",
        "description": "Search WEIGHT.LAB Python SDK documentation (`wsp.*` methods, args, examples) before writing code.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword(s) like 'concept', 'patch', 'cartograph', 'lens', 'svd', or '' for full index."}
            },
            "required": [],
        },
    },
    {
        "name": "wsp_execute",
        "description": "Execute a multi-step Python script with pre-bound `wsp` SDK to inspect neurons/weights, edit weights, evaluate KL/chat, or undo. All edits update the user's 3D orb live.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code using `wsp.*`, `math`, and `json`. Assign final output to `result` or print()."}
            },
            "required": ["code"],
        },
    },
]


def _truncate_json_dict(obj: dict[str, Any], max_chars: int = 12000) -> dict[str, Any]:
    raw = json.dumps(obj, ensure_ascii=False)
    if len(raw) <= max_chars:
        return obj
    return {"ok": bool(obj.get("ok")), "truncated_output": raw[:max_chars] + "... [truncated]"}


def _dispatch_tool(name: str, args: dict[str, Any], wsp: WspClient) -> dict[str, Any]:
    if not isinstance(args, dict):
        args = {}
    try:
        if name == "wsp_status":
            st = wsp.status()
            kl = wsp.kl() if st.get("loaded") else None
            hist = wsp.history() if st.get("loaded") else None
            return {
                "ok": True,
                "status": {k: v for k, v in st.items() if k != "shape_signature"},
                "kl": kl,
                "recent_history": (hist.get("saved", [])[:5] if isinstance(hist, dict) else []),
            }
        if name == "wsp_search":
            return {"ok": True, "docs": search_sdk_docs(str(args.get("query", "")))}
        if name == "wsp_execute":
            return execute_code(str(args.get("code", "")), wsp)
        return {"ok": False, "error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _http_err_msg(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                return f"HTTP {resp.status_code}: {err.get('message') or err}"
            if err:
                return f"HTTP {resp.status_code}: {err}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:240]}"


def _clean_gemini_model(model: str) -> str:
    return re.sub(r"^models/", "", (model or "").strip())


def _extract_gemini_text(parts: list[Any]) -> str:
    out = []
    for p in parts:
        if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str):
            out.append(p["text"])
    return "".join(out).strip()


def verify_api_connection(api_cfg: dict[str, Any]) -> dict[str, Any]:
    """Perform a live probe against the configured provider to confirm key, endpoint, and model work."""
    provider = (api_cfg.get("provider") or "openai_compat").strip()
    base_url = (api_cfg.get("base_url") or "").strip().rstrip("/")
    api_key = (api_cfg.get("api_key") or "").strip()
    model = (api_cfg.get("model") or "").strip()

    if not model:
        raise ValueError("Model name is required.")

    t0 = time.time()
    try:
        with httpx.Client(timeout=25.0) as client:
            if provider == "openai_compat":
                url_root = base_url or "https://api.openai.com/v1"
                headers = {"Content-Type": "application/json"}
                if api_key:
                    headers["Authorization"] = f"Bearer {api_key}"
                body: dict[str, Any] = {
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply with OK."}],
                    "max_tokens": 16,
                }
                resp = client.post(f"{url_root}/chat/completions", headers=headers, json=body)
                if resp.status_code == 400 and "max_completion_tokens" in resp.text:
                    body.pop("max_tokens", None)
                    body["max_completion_tokens"] = 32
                    resp = client.post(f"{url_root}/chat/completions", headers=headers, json=body)
                if resp.status_code >= 400:
                    raise RuntimeError(_http_err_msg(resp))
                choices = resp.json().get("choices") or []
                txt = str(choices[0].get("message", {}).get("content") or "") if choices else ""
            elif provider == "gemini":
                if not api_key:
                    raise ValueError("Gemini API key is required.")
                gmodel = _clean_gemini_model(model)
                url_root = base_url or "https://generativelanguage.googleapis.com/v1beta"
                resp = client.post(
                    f"{url_root}/models/{gmodel}:generateContent",
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": "Reply with OK."}]}],
                        "generationConfig": {"maxOutputTokens": 64},
                    },
                )
                if resp.status_code >= 400:
                    raise RuntimeError(_http_err_msg(resp))
                cands = resp.json().get("candidates") or []
                parts = cands[0].get("content", {}).get("parts", []) if cands else []
                txt = _extract_gemini_text(parts)
            elif provider == "anthropic":
                if not api_key:
                    raise ValueError("Anthropic API key is required.")
                url_root = base_url or "https://api.anthropic.com/v1"
                resp = client.post(
                    f"{url_root}/messages",
                    headers={
                        "Content-Type": "application/json",
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": model,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "Reply with OK."}],
                    },
                )
                if resp.status_code >= 400:
                    raise RuntimeError(_http_err_msg(resp))
                blocks = resp.json().get("content") or []
                txt = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
            else:
                raise ValueError(f"Unsupported provider: {provider}")
    except httpx.ConnectError as exc:
        raise RuntimeError(f"Could not connect to endpoint ({base_url or provider}): {exc}") from exc
    except httpx.TimeoutException as exc:
        raise RuntimeError("API verification timed out after 25s.") from exc

    return {
        "ok": True,
        "provider": provider,
        "model": model,
        "reply": (txt or "OK").strip()[:60],
        "latency_ms": round((time.time() - t0) * 1000),
    }


def _extract_wsp_blocks(text: str) -> list[str]:
    return [m.strip() for m in re.findall(r"```wsp\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE) if m.strip()]


def run_copilot_chat(
    api_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    wsp: WspClient,
    max_rounds: int = 6,
) -> dict[str, Any]:
    """Run a multi-turn Code Mode tool-calling Co-Pilot conversation turn."""
    if not api_cfg.get("verified"):
        raise ValueError("Co-Pilot API is not verified. Verify your key in Settings first.")
    provider = (api_cfg.get("provider") or "openai_compat").strip()
    if provider == "openai_compat":
        return _run_openai_compat(api_cfg, messages, wsp, max_rounds)
    if provider == "gemini":
        return _run_gemini(api_cfg, messages, wsp, max_rounds)
    if provider == "anthropic":
        return _run_anthropic(api_cfg, messages, wsp, max_rounds)
    raise ValueError(f"Unsupported provider: {provider}")


def _run_openai_compat(
    api_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    wsp: WspClient,
    max_rounds: int,
) -> dict[str, Any]:
    url_root = (api_cfg.get("base_url") or "https://api.openai.com/v1").rstrip("/")
    api_key = (api_cfg.get("api_key") or "").strip()
    model = api_cfg["model"]
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    oai_tools = [
        {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
        for t in TOOL_DEFS
    ]
    conv: list[dict[str, Any]] = [{"role": "system", "content": COPILOT_SYSTEM_PROMPT}]
    for m in messages[-16:]:
        r = m.get("role", "user")
        if r in ("user", "assistant") and str(m.get("content", "")).strip():
            conv.append({"role": r, "content": str(m["content"])})
    if len(conv) == 1:
        conv.append({"role": "user", "content": "Hello"})

    steps: list[dict[str, Any]] = []
    t0 = time.time()
    use_tools = True
    use_temp = True

    with httpx.Client(timeout=90.0) as client:
        for _ in range(max_rounds):
            body: dict[str, Any] = {"model": model, "messages": conv}
            if use_temp:
                body["temperature"] = 0.2
            if use_tools:
                body["tools"] = oai_tools
            resp = client.post(f"{url_root}/chat/completions", headers=headers, json=body)
            if resp.status_code == 400 and use_temp and "temperature" in resp.text.lower():
                use_temp = False
                body.pop("temperature", None)
                resp = client.post(f"{url_root}/chat/completions", headers=headers, json=body)
            if resp.status_code == 400 and use_tools and "tool" in resp.text.lower():
                use_tools = False
                conv[0]["content"] += "\nWhen native tools are unavailable, emit runnable Python inside ```wsp ... ``` blocks."
                body.pop("tools", None)
                resp = client.post(f"{url_root}/chat/completions", headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(_http_err_msg(resp))
            choices = resp.json().get("choices") or []
            if not choices:
                return {"reply": "(empty response from provider)", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
            msg = choices[0].get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if tool_calls:
                conv.append(msg)
                for idx_tc, tc in enumerate(tool_calls):
                    fn_obj = tc.get("function") or {}
                    fn = str(fn_obj.get("name") or "")
                    raw_args = fn_obj.get("arguments")
                    if isinstance(raw_args, dict):
                        args = raw_args
                    elif isinstance(raw_args, str):
                        try:
                            parsed = json.loads(raw_args or "{}")
                            args = parsed if isinstance(parsed, dict) else {}
                        except Exception:
                            args = {}
                    else:
                        args = {}
                    out = _dispatch_tool(fn, args, wsp)
                    steps.append({"tool": fn, "ok": bool(out.get("ok")), "code": args.get("code")})
                    conv.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{idx_tc}"),
                        "content": json.dumps(_truncate_json_dict(out), ensure_ascii=False),
                    })
                continue

            content = str(msg.get("content") or "").strip()
            if not use_tools:
                blocks = _extract_wsp_blocks(content)
                if blocks:
                    conv.append({"role": "assistant", "content": content})
                    outputs = []
                    for blk in blocks[:2]:
                        out = _dispatch_tool("wsp_execute", {"code": blk}, wsp)
                        steps.append({"tool": "wsp_execute", "ok": bool(out.get("ok")), "code": blk})
                        outputs.append(json.dumps(_truncate_json_dict(out, 8000), ensure_ascii=False))
                    conv.append({"role": "user", "content": "Execution results:\n" + "\n".join(outputs) + "\nNow summarize or continue."})
                    continue

            return {"reply": content or "(no reply)", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}

    return {"reply": "Reached max tool steps. Check the 3D orb and ask to continue if needed.", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}


def _run_gemini(
    api_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    wsp: WspClient,
    max_rounds: int,
) -> dict[str, Any]:
    url_root = (api_cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    api_key = api_cfg["api_key"]
    gmodel = _clean_gemini_model(api_cfg["model"])

    contents: list[dict[str, Any]] = []
    for m in messages[-16:]:
        r = m.get("role", "user")
        txt = str(m.get("content", "")).strip()
        if not txt or r not in ("user", "assistant"):
            continue
        g_role = "model" if r == "assistant" else "user"
        if contents and contents[-1]["role"] == g_role:
            contents[-1]["parts"].append({"text": txt})
        else:
            contents.append({"role": g_role, "parts": [{"text": txt}]})
    if not contents or contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "Hello"}]})

    # Gemini rejects empty `properties: {}` on OBJECT schemas — omit `parameters` for 0-arg functions
    decls = []
    for t in TOOL_DEFS:
        d: dict[str, Any] = {"name": t["name"], "description": t["description"]}
        if t["parameters"].get("properties"):
            d["parameters"] = t["parameters"]
        decls.append(d)
    gem_tools = [{"functionDeclarations": decls}]

    steps: list[dict[str, Any]] = []
    t0 = time.time()

    with httpx.Client(timeout=90.0) as client:
        for _ in range(max_rounds):
            resp = client.post(
                f"{url_root}/models/{gmodel}:generateContent",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": COPILOT_SYSTEM_PROMPT}]},
                    "contents": contents,
                    "tools": gem_tools,
                    "generationConfig": {"temperature": 0.2},
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(_http_err_msg(resp))
            cands = resp.json().get("candidates") or []
            if not cands:
                return {"reply": "(no candidate returned by Gemini)", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
            content_obj = cands[0].get("content") or {"role": "model", "parts": []}
            parts = content_obj.get("parts") or []
            fcalls = [p["functionCall"] for p in parts if isinstance(p, dict) and "functionCall" in p]
            if fcalls:
                contents.append({"role": "model", "parts": parts})
                resp_parts = []
                for fc in fcalls:
                    fn = str(fc.get("name") or "")
                    args = fc.get("args") if isinstance(fc.get("args"), dict) else {}
                    out = _dispatch_tool(fn, args, wsp)
                    steps.append({"tool": fn, "ok": bool(out.get("ok")), "code": args.get("code")})
                    resp_parts.append({"functionResponse": {"name": fn, "response": _truncate_json_dict(out)}})
                contents.append({"role": "user", "parts": resp_parts})
                continue

            txt = _extract_gemini_text(parts)
            return {"reply": txt or "(no reply)", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}

    return {"reply": "Reached max tool steps. Check the 3D orb and ask to continue if needed.", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}


def _run_anthropic(
    api_cfg: dict[str, Any],
    messages: list[dict[str, str]],
    wsp: WspClient,
    max_rounds: int,
) -> dict[str, Any]:
    url_root = (api_cfg.get("base_url") or "https://api.anthropic.com/v1").rstrip("/")
    api_key = api_cfg["api_key"]
    model = api_cfg["model"]

    conv: list[dict[str, Any]] = []
    for m in messages[-16:]:
        r = m.get("role", "user")
        txt = str(m.get("content", "")).strip()
        if not txt or r not in ("user", "assistant"):
            continue
        if conv and conv[-1]["role"] == r and isinstance(conv[-1]["content"], str):
            conv[-1]["content"] += "\n" + txt
        else:
            conv.append({"role": r, "content": txt})
    while conv and conv[0]["role"] != "user":
        conv.pop(0)
    if not conv:
        conv.append({"role": "user", "content": "Hello"})

    ant_tools = [
        {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
        for t in TOOL_DEFS
    ]

    steps: list[dict[str, Any]] = []
    t0 = time.time()

    with httpx.Client(timeout=90.0) as client:
        for _ in range(max_rounds):
            resp = client.post(
                f"{url_root}/messages",
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": model,
                    "max_tokens": 2048,
                    "system": COPILOT_SYSTEM_PROMPT,
                    "messages": conv,
                    "tools": ant_tools,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(_http_err_msg(resp))
            data = resp.json()
            blocks = data.get("content") or []
            tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]
            if tool_uses:
                conv.append({"role": "assistant", "content": blocks})
                results = []
                for tu in tool_uses:
                    fn = str(tu.get("name") or "")
                    args = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    out = _dispatch_tool(fn, args, wsp)
                    steps.append({"tool": fn, "ok": bool(out.get("ok")), "code": args.get("code")})
                    results.append({
                        "type": "tool_result",
                        "tool_use_id": str(tu.get("id") or ""),
                        "content": json.dumps(_truncate_json_dict(out), ensure_ascii=False),
                    })
                conv.append({"role": "user", "content": results})
                continue

            txt = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text").strip()
            return {"reply": txt or "(no reply)", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}

    return {"reply": "Reached max tool steps. Check the 3D orb and ask to continue if needed.", "steps": steps, "elapsed_s": round(time.time() - t0, 2)}
