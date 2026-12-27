"""Code Mode SDK, on-demand docs search, and isolated subprocess Python sandbox."""

from __future__ import annotations

import ast
import json
import math
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import httpx

DEFAULT_WORKER_URL = "http://127.0.0.1:8742"
MAX_OUTPUT_CHARS = 14000
ENTRY_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


SDK_DOCS: list[dict[str, str]] = [
    {
        "name": "wsp.status()",
        "category": "inspect",
        "tags": "status model layers architecture edits kl loaded",
        "doc": "wsp.status() -> dict\nReturns loaded model name, architecture, layer count, mixer breakdown (attn/linear_attn/conv), undo_depth, changed_params, and undo_labels.",
    },
    {
        "name": "wsp.models() / wsp.load(model, dtype=None, device=None)",
        "category": "model",
        "tags": "models list load switch checkpoint safetensors device hardware",
        "doc": "wsp.models() -> list[dict] (available local .safetensors checkpoints).\nwsp.load(model, dtype=None, device=None) -> dict (loads a model using saved hardware defaults unless overridden).",
    },
    {
        "name": "wsp.scan(prompt_a, prompt_b=None, top_k=24, lens_top_k=4)",
        "category": "inspect",
        "tags": "scan neurons activations contrast isolate next token",
        "doc": "wsp.scan(prompt_a, prompt_b=None, top_k=24, lens_top_k=4) -> dict\nFast 1-pass scan returning top MLP neurons, mixer heads/channels, and final next-token probabilities. Pass prompt_b to subtract shared grammar.",
    },
    {
        "name": "wsp.lens(prompt, top_k=4)",
        "category": "inspect",
        "tags": "logit lens trajectory layer predictions entropy",
        "doc": "wsp.lens(prompt, top_k=4) -> dict\nExact Logit Lens across embed + every layer showing how next-token probabilities and entropy evolve.",
    },
    {
        "name": "wsp.weights(layer, param='mlp.down_proj.weight', svd_k=16)",
        "category": "inspect",
        "tags": "weights svd spectrum norms outliers matrix params",
        "doc": "wsp.weights(layer, param='mlp.down_proj.weight', svd_k=16) -> dict\nInspects tensor shape, L2 norm, 5-sigma outliers, top singular values, available_params in that layer, and live edit diff.",
    },
    {
        "name": "wsp.cartograph(good, bad, target=None, top=6)",
        "category": "inspect",
        "tags": "cartograph causal circuit sublayer patching recovery",
        "doc": "wsp.cartograph(good, bad, target=None, top=6) -> dict\n2-stage causal sublayer patching across MLP, attention/linear_attn/conv, and PLI sublayers. Ranks sublayers by real logit recovery %.",
    },
    {
        "name": "wsp.map_concept(concept, opposite=None, top_k=64)",
        "category": "concept",
        "tags": "map concept caa circuit selective neurons decode words",
        "doc": "wsp.map_concept(concept, opposite=None, top_k=64) -> dict\nMaps any concept (e.g. 'pirate', 'happy', 'formal') across 6 chat+completion contexts. Returns peak_layers, decoded_positive/decoded_opposite words, and up to top_k selective positive concept neurons.",
    },
    {
        "name": "wsp.steer(strength=1.0, layers=None)",
        "category": "edit",
        "tags": "steer boost erase concept dual sublayer personality",
        "doc": "wsp.steer(strength=1.0, layers=None) -> dict\nOperates on the last mapped concept. strength > 0 bakes a universal-manifold rank-1 boost into down_proj; strength < 0 performs dual-sublayer orthogonal erasure on BOTH down_proj and attention o_proj.",
    },
    {
        "name": "wsp.erase_prompt(good, bad, layer=None, strength=1.5, num_layers=3)",
        "category": "edit",
        "tags": "erase prompt direction heretic abliterate factual",
        "doc": "wsp.erase_prompt(good, bad, layer=None, strength=1.5, num_layers=3) -> dict\nComputes contrastive residual direction (good - bad) and orthogonally projects it out of top causal layers.",
    },
    {
        "name": "wsp.patch(op, param, ...) / wsp.patch_batch(items, label=None)",
        "category": "edit",
        "tags": "patch neurons set_scale scale zero shift project_out head cols rows",
        "doc": "wsp.patch(op, param, factor=1.0, delta=0.0, rows=None, cols=None, head_idx=None, layer_idx=None, vector=None, side='auto', label=None)\nwsp.patch_batch(items, label=None) -> up to 512 targets atomically in one undo step.\nPrefer op='set_scale' (baseline-relative, idempotent) over 'scale' (multiplicative).",
    },
    {
        "name": "wsp.chat(messages, max_new_tokens=48, temperature=0.0)",
        "category": "eval",
        "tags": "chat reply test patient conversation prompt",
        "doc": "wsp.chat(messages, max_new_tokens=48, temperature=0.0) -> dict\nChats with the loaded target model using its native chat template. `messages` may be a plain string or list of {'role','content'} dicts.",
    },
    {
        "name": "wsp.eval(prompts, max_new_tokens=40, temp=0.6) / wsp.kl()",
        "category": "eval",
        "tags": "eval dual temp kl health drift verify fluency",
        "doc": "wsp.eval(prompts, max_new_tokens=40, temp=0.6) -> dict (greedy temp=0.0 + 2 stochastic seeds + neutral KL).\nwsp.kl() -> dict (mean_kl, max_kl, nan_detected). Guidelines: <0.06 healthy, 0.06-1.5 shifted/fluent, >=1.5 damaged.",
    },
    {
        "name": "wsp.undo() / wsp.undo_to(step) / wsp.reset() / wsp.history() / wsp.save_patch() / wsp.export_model()",
        "category": "lifecycle",
        "tags": "undo undo_to checkpoint rollback reset revert history replay save load export model patch wsp.pt",
        "doc": "wsp.undo() -> revert last step.\nwsp.undo_to(step) -> roll back directly to checkpoint step 0..N.\nwsp.reset() -> revert all steps.\nwsp.history() -> active stack + persistent per-model past sessions.\nwsp.replay_history(entry_id, clean=False) -> re-apply a saved edit (pass clean=True to reset baseline first).\nwsp.save_patch(filename, notes='') / wsp.load_patch(path, scale=1.0) / wsp.export_model(name).",
    },
]


def search_sdk_docs(query: str = "") -> str:
    """Return compact SDK reference entries matching `query` (or full compact index if blank)."""
    q = (query or "").strip().lower()
    if not q:
        lines = ["WEIGHT.LAB Python SDK (`wsp` object in wsp_execute):"]
        for d in SDK_DOCS:
            lines.append(f"- [{d['category']}] {d['name']}")
        lines.append("\nCall wsp_search('<keyword>') for full signatures, or write Python using `wsp.*` in wsp_execute.")
        return "\n".join(lines)

    tokens = [t for t in q.replace(",", " ").split() if t]
    scored = []
    for d in SDK_DOCS:
        hay = f"{d['name']} {d['category']} {d['tags']} {d['doc']}".lower()
        score = sum(2 if t in d["tags"] or t in d["name"].lower() else (1 if t in hay else 0) for t in tokens)
        if score > 0:
            scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    matches = [d for _, d in scored[:6]] if scored else SDK_DOCS[:5]
    return "\n\n".join(f"### {d['name']}\n{d['doc']}" for d in matches)


class WspClient:
    """HTTP SDK wrapping the local WEIGHT.LAB worker."""

    def __init__(self, base_url: str = DEFAULT_WORKER_URL, timeout: float = 180.0):
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def base_url(self) -> str:
        return self._base_url

    def _req(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self._base_url}{path}"
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.get(url) if method == "GET" else client.post(url, json=payload or {})
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except Exception:
                detail = resp.text
            raise RuntimeError(f"WEIGHT.LAB HTTP {resp.status_code}: {detail}")
        return resp.json()

    def models(self) -> list[dict[str, Any]]:
        return self._req("GET", "/models")

    def status(self) -> dict[str, Any]:
        return self._req("GET", "/status")

    def kl(self) -> dict[str, Any]:
        return self._req("GET", "/kl")

    def load(self, model: str, dtype: str | None = None, device: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": model}
        if dtype is not None:
            payload["dtype"] = dtype
        if device is not None:
            payload["device"] = device
        return self._req("POST", "/load", payload)

    def scan(self, prompt_a: str, prompt_b: str | None = None, top_k: int = 24, lens_top_k: int = 4) -> dict[str, Any]:
        res = self._req("POST", "/scan", {"prompt_a": prompt_a, "prompt_b": prompt_b, "top_k": top_k, "lens_top_k": lens_top_k})
        neurons = res.get("neurons", {})
        compact_layers = [
            {k: v for k, v in L.items() if not k.endswith(("bins", "indices", "vals", "_z"))}
            for L in neurons.get("layers", [])
        ]
        return {
            "elapsed_s": res.get("elapsed_s"),
            "top_next_tokens": (res.get("lens", {}).get("trajectory") or [{}])[-1].get("top", []),
            "top_mlp_neurons": neurons.get("top_mlp_neurons", [])[:top_k],
            "top_mixer_features": neurons.get("top_mixer_features", []),
            "layers": compact_layers,
        }

    def neurons(self, prompt_a: str, prompt_b: str | None = None, top_k: int = 24) -> dict[str, Any]:
        return self.scan(prompt_a, prompt_b, top_k=top_k)

    def lens(self, prompt: str, top_k: int = 4) -> dict[str, Any]:
        return self._req("POST", "/lens", {"prompt": prompt, "top_k": top_k})

    def weights(self, layer: int, param: str = "mlp.down_proj.weight", svd_k: int = 16) -> dict[str, Any]:
        res = self._req("POST", "/weights", {"layer": layer, "param": param, "svd_k": svd_k})
        return {k: v for k, v in res.items() if k not in ("matrix_grid", "diff_grid", "matrix_halftone", "diff_halftone")}

    def cartograph(self, good: str, bad: str, target: str | None = None, top: int = 6) -> dict[str, Any]:
        return self._req("POST", "/cartograph", {"good_prompt": good, "bad_prompt": bad, "target_token": target, "top_candidates": top})

    def map_concept(self, concept: str, opposite: str | None = None, top_k: int = 64) -> dict[str, Any]:
        res = self._req("POST", "/map_concept", {"concept": concept, "opposite": opposite, "top_k": top_k})
        return {
            "concept": res.get("concept"),
            "opposite": res.get("opposite"),
            "peak_layers": res.get("peak_layers"),
            "max_separation": res.get("max_separation"),
            "circuit_size": res.get("circuit_size"),
            "total_selective_neurons": res.get("total_selective_neurons"),
            "decoded_positive": res.get("decoded_positive"),
            "decoded_opposite": res.get("decoded_opposite"),
            "elapsed_s": res.get("elapsed_s"),
            "top_mlp_neurons": res.get("neurons", {}).get("top_mlp_neurons", []),
        }

    def steer(self, strength: float = 1.0, layers: list[int] | None = None) -> dict[str, Any]:
        return self._req("POST", "/steer_concept", {"strength": strength, "layers": layers})

    def erase_prompt(self, good: str, bad: str, layer: int | None = None, strength: float = 1.5, num_layers: int = 3) -> dict[str, Any]:
        return self._req("POST", "/erase_concept", {
            "good_prompt": good,
            "bad_prompt": bad,
            "layer_idx": layer,
            "strength": strength,
            "num_layers": num_layers,
        })

    def patch(
        self,
        op: str,
        param: str,
        factor: float = 1.0,
        delta: float = 0.0,
        rows: list[int] | None = None,
        cols: list[int] | None = None,
        head_idx: int | None = None,
        layer_idx: int | None = None,
        vector: list[float] | None = None,
        side: str = "auto",
        label: str | None = None,
    ) -> dict[str, Any]:
        return self._req("POST", "/patch", {
            "op": op,
            "param": param,
            "factor": factor,
            "delta": delta,
            "rows": rows,
            "cols": cols,
            "head_idx": head_idx,
            "layer_idx": layer_idx,
            "vector": vector,
            "side": side,
            "label": label,
        })

    def patch_batch(self, items: list[dict[str, Any]], label: str | None = None) -> dict[str, Any]:
        return self._req("POST", "/patch_batch", {"items": items, "label": label})

    def chat(self, messages: str | list[dict[str, str]], max_new_tokens: int = 48, temperature: float = 0.0) -> dict[str, Any]:
        msgs = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        return self._req("POST", "/chat", {"messages": msgs, "max_new_tokens": max_new_tokens, "temperature": temperature})

    def eval(self, prompts: list[str], max_new_tokens: int = 40, temp: float = 0.6) -> dict[str, Any]:
        return self._req("POST", "/eval", {"prompts": prompts, "max_new_tokens": max_new_tokens, "stochastic_temp": temp})

    def generate(self, prompt: str, max_new_tokens: int = 48, temp: float = 0.0) -> dict[str, Any]:
        return self._req("POST", "/generate", {"prompt": prompt, "max_new_tokens": max_new_tokens, "temperature": temp})

    def history(self) -> dict[str, Any]:
        return self._req("GET", "/history")

    def replay_history(self, entry_id: str, clean: bool = False) -> dict[str, Any]:
        eid = str(entry_id or "").strip()
        if not ENTRY_ID_RE.fullmatch(eid):
            raise ValueError(f"Invalid history entry ID: {eid!r}")
        qs = "?clean=true" if clean else ""
        return self._req("POST", f"/history/replay/{quote(eid, safe='')}{qs}")

    def undo(self) -> dict[str, Any]:
        return self._req("POST", "/undo")

    def undo_to(self, step: int) -> dict[str, Any]:
        return self._req("POST", f"/undo_to/{int(step)}")

    def reset(self) -> dict[str, Any]:
        return self._req("POST", "/revert")

    def save_patch(self, filename: str, notes: str = "") -> dict[str, Any]:
        return self._req("POST", "/save_patch", {"filename": filename, "notes": notes})

    def load_patch(self, path: str, scale: float = 1.0, force_model_mismatch: bool = False) -> dict[str, Any]:
        return self._req("POST", "/load_patch", {"path": path, "scale": scale, "force_model_mismatch": force_model_mismatch})

    def export_model(self, name: str) -> dict[str, Any]:
        return self._req("POST", "/export_model", {"name": name})

    def make_sandbox_proxy(self) -> SimpleNamespace:
        """Expose only explicit SDK methods without mutable connection attributes."""
        return SimpleNamespace(
            models=self.models,
            status=self.status,
            kl=self.kl,
            load=self.load,
            scan=self.scan,
            neurons=self.neurons,
            lens=self.lens,
            weights=self.weights,
            cartograph=self.cartograph,
            map_concept=self.map_concept,
            steer=self.steer,
            erase_prompt=self.erase_prompt,
            patch=self.patch,
            patch_batch=self.patch_batch,
            chat=self.chat,
            eval=self.eval,
            generate=self.generate,
            history=self.history,
            replay_history=self.replay_history,
            undo=self.undo,
            undo_to=self.undo_to,
            reset=self.reset,
            save_patch=self.save_patch,
            load_patch=self.load_patch,
            export_model=self.export_model,
        )


_FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "open", "__import__", "input", "breakpoint",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "dir", "type", "super", "object",
}

_FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "gi_running",
    "cr_frame", "cr_code", "cr_await", "cr_origin",
    "ag_frame", "ag_code", "ag_await",
    "f_back", "f_builtins", "f_code", "f_globals", "f_locals", "f_trace",
    "tb_frame", "tb_next", "func_globals", "func_code", "im_func", "im_self",
    "format", "format_map", "mro", "subclasses",
}

_SAFE_BUILTINS = {
    "len": len, "range": range, "enumerate": enumerate, "zip": zip,
    "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
    "sorted": sorted, "reversed": reversed, "any": any, "all": all,
    "list": list, "dict": dict, "set": set, "tuple": tuple,
    "str": str, "int": int, "float": float, "bool": bool,
    "isinstance": isinstance, "map": map, "filter": filter,
    "Exception": Exception, "ValueError": ValueError, "RuntimeError": RuntimeError,
}


def validate_code_ast(code: str) -> ast.Module:
    tree = ast.parse(code, mode="exec")
    match_class_t = getattr(ast, "MatchClass", None)
    match_as_t = getattr(ast, "MatchAs", None)
    match_star_t = getattr(ast, "MatchStar", None)
    match_map_t = getattr(ast, "MatchMapping", None)

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Imports are disabled in Code Mode; `wsp`, `math`, and `json` are pre-loaded.")
        if match_class_t is not None and isinstance(node, match_class_t):
            raise ValueError("Class pattern matching (`match ... case Cls(...)`) is blocked in Code Mode sandbox.")
        if match_as_t is not None and isinstance(node, match_as_t) and node.name and node.name.startswith("_"):
            raise ValueError(f"Binding '{node.name}' is blocked in Code Mode sandbox.")
        if match_star_t is not None and isinstance(node, match_star_t) and node.name and node.name.startswith("_"):
            raise ValueError(f"Binding '{node.name}' is blocked in Code Mode sandbox.")
        if match_map_t is not None and isinstance(node, match_map_t) and node.rest and node.rest.startswith("_"):
            raise ValueError(f"Binding '{node.rest}' is blocked in Code Mode sandbox.")
        if isinstance(node, ast.arg) and node.arg.startswith("_"):
            raise ValueError(f"Parameter '{node.arg}' is blocked in Code Mode sandbox.")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name.startswith("_"):
            raise ValueError(f"Definition '{node.name}' is blocked in Code Mode sandbox.")
        if isinstance(node, ast.ExceptHandler) and node.name and node.name.startswith("_"):
            raise ValueError(f"Handler name '{node.name}' is blocked in Code Mode sandbox.")
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                raise ValueError(f"Attribute '{node.attr}' is blocked in Code Mode sandbox.")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ValueError(f"Name '{node.id}' is blocked in Code Mode sandbox.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            raise ValueError(f"Call to '{node.func.id}' is blocked in Code Mode sandbox.")
    return tree


def _serialize_safe(val: Any) -> Any:
    try:
        json.dumps(val)
        return val
    except Exception:
        return repr(val)


def _run_sandbox_in_current_process(code: str, base_url: str) -> dict[str, Any]:
    """Executed inside the isolated child subprocess."""
    tree = validate_code_ast(code)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body[-1].value
        tree.body[-1] = ast.Assign(targets=[ast.Name(id="_last_expr", ctx=ast.Store())], value=last_expr)
        ast.fix_missing_locations(tree)

    compiled = compile(tree, "<wsp_code_mode>", "exec")
    out_chunks: list[str] = []
    out_len = 0
    truncated = False

    def _safe_print(*args, sep: str = " ", end: str = "\n") -> None:
        nonlocal out_len, truncated
        if truncated:
            return
        line = sep.join(str(a)[:MAX_OUTPUT_CHARS] for a in args) + end
        if out_len + len(line) > MAX_OUTPUT_CHARS:
            remain = max(0, MAX_OUTPUT_CHARS - out_len)
            if remain:
                out_chunks.append(line[:remain])
            out_chunks.append("\n... [truncated]")
            out_len = MAX_OUTPUT_CHARS
            truncated = True
        else:
            out_chunks.append(line)
            out_len += len(line)

    builtins_map = dict(_SAFE_BUILTINS)
    builtins_map["print"] = _safe_print
    client = WspClient(base_url=base_url)
    safe_math = SimpleNamespace(**{k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
    safe_json = SimpleNamespace(dumps=json.dumps, loads=json.loads)
    env: dict[str, Any] = {
        "__builtins__": builtins_map,
        "wsp": client.make_sandbox_proxy(),
        "math": safe_math,
        "json": safe_json,
    }
    exec(compiled, env, env)
    out_val = env["result"] if "result" in env else env.get("_last_expr")
    res_json = _serialize_safe(out_val)
    res_str = json.dumps(res_json, ensure_ascii=False)
    if len(res_str) > MAX_OUTPUT_CHARS:
        res_json = res_str[:MAX_OUTPUT_CHARS] + "... [truncated]"
    return {"ok": True, "stdout": "".join(out_chunks), "result": res_json}


def execute_code(code: str, wsp: WspClient, timeout_s: float = 120.0) -> dict[str, Any]:
    """Run Code Mode Python in an isolated, killable child subprocess (zero weightd memory/secret exposure)."""
    src = (code or "").strip()
    if not src:
        return {"ok": False, "elapsed_s": 0.0, "error": "ValueError: Code cannot be empty."}
    if len(src) > 16000:
        return {"ok": False, "elapsed_s": 0.0, "error": "ValueError: Code block exceeds 16 KB limit."}

    t0 = time.time()
    try:
        validate_code_ast(src)
    except Exception as exc:
        return {"ok": False, "elapsed_s": round(time.time() - t0, 2), "error": f"{type(exc).__name__}: {exc}"}

    payload = json.dumps({"code": src, "base_url": wsp.base_url}, ensure_ascii=False)
    # Strict minimal OS + Python site-packages env allowlist (zero API keys/tokens/credentials)
    _ENV_ALLOW = {
        "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "TEMP", "TMP",
        "PATHEXT", "LANG", "LC_ALL", "PYTHONUTF8",
        "APPDATA", "LOCALAPPDATA", "USERPROFILE", "HOME", "PYTHONUSERBASE", "VIRTUAL_ENV", "PYTHONPATH",
    }
    clean_env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOW}
    clean_env["PYTHONIOENCODING"] = "utf-8"

    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(os.path.abspath(__file__)), "--sandbox-exec"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
            env=clean_env,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "elapsed_s": round(time.time() - t0, 2),
            "error": f"TimeoutError: Code Mode execution exceeded {timeout_s:.0f}s and was terminated.",
        }

    elapsed = round(time.time() - t0, 2)
    raw_out = (proc.stdout or "").strip()
    if raw_out:
        try:
            data = json.loads(raw_out.splitlines()[-1])
            if isinstance(data, dict):
                data["elapsed_s"] = elapsed
                return data
        except Exception:
            pass
    err_txt = (proc.stderr or raw_out or f"Sandbox exited with code {proc.returncode}").strip()
    return {"ok": False, "elapsed_s": elapsed, "error": err_txt[:2000]}


if __name__ == "__main__" and "--sandbox-exec" in sys.argv:
    try:
        req = json.loads(sys.stdin.read())
        res = _run_sandbox_in_current_process(str(req["code"]), str(req["base_url"]))
    except Exception as exc:
        res = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
    sys.stdout.flush()
