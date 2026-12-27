"""Persistent FastAPI worker daemon for WEIGHT.LAB (3D Web UI, CLI, MCP, and Co-Pilot)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from code_mode import WspClient, execute_code, search_sdk_docs
from copilot import run_copilot_chat, verify_api_connection
from ops import ModelSession, SessionStateError, detect_hardware, download_hf_model
from store import ChatStore, ConfigStore, HistoryStore, REPO_ROOT

# Cap CPU intra-op threads to physical cores to avoid P+E core thrashing on hybrid CPUs
torch.set_num_threads(min(6, os.cpu_count() or 6))

WEB_DIR = REPO_ROOT / "web"
SKILL_PATH = REPO_ROOT / "skills" / "weight-lab" / "SKILL.md"
MCP_SCRIPT_PATH = REPO_ROOT / "mcp_server.py"

app = FastAPI(title="WEIGHT.LAB Worker", version="1.0.0")

_config = ConfigStore()
_history = HistoryStore()
_chats = ChatStore()
_init_hw = _config.get_hardware()
torch.set_num_threads(max(1, min(int(_init_hw.get("cpu_threads", 6)), os.cpu_count() or 6)))
_session = ModelSession(model_roots_fn=_config.get_model_roots)
_lock = threading.Lock()
_download_lock = threading.Lock()
_sync_lock = threading.Lock()
_bound_host = "127.0.0.1"
_bound_port = 8742
_op_progress: dict[str, Any] = {"active": False, "stage": "", "pct": 0, "current": 0, "total": 0, "detail": ""}
_dl_progress: dict[str, Any] = {"active": False, "stage": "", "pct": 0, "current": 0, "total": 0, "detail": ""}
_download_op: str | None = None
_download_since: float | None = None


def _set_progress(stage: str, current: int, total: int, detail: str = "") -> None:
    pct = int(round((current / total) * 100)) if total > 0 else 0
    target = _dl_progress if stage == "download" else _op_progress
    with _sync_lock:
        target["active"] = True
        target["stage"] = stage
        target["pct"] = max(0, min(100, pct))
        target["current"] = current
        target["total"] = total
        target["detail"] = detail


def _clear_progress(stage: str | None = None) -> None:
    target = _dl_progress if stage == "download" else _op_progress
    with _sync_lock:
        target["active"] = False
        target["stage"] = ""
        target["pct"] = 0
        target["current"] = 0
        target["total"] = 0
        target["detail"] = ""


def _internal_worker_url() -> str:
    h = _bound_host
    if h in ("0.0.0.0", "", "localhost"):
        h = "127.0.0.1"
    elif ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"http://{h}:{_bound_port}"


@app.middleware("http")
async def _local_origin_guard(request: Request, call_next):
    host = (request.headers.get("host") or "").strip().lower()
    host_only = host.rsplit(":", 1)[0] if (":" in host and not host.endswith("]")) else host
    allowed_hosts = {"127.0.0.1", "localhost", "[::1]", _bound_host.lower()}
    if host_only and host_only not in allowed_hosts:
        return JSONResponse({"detail": "Forbidden Host header."}, status_code=403)
    origin = (request.headers.get("origin") or "").strip().lower()
    if origin and request.method not in ("GET", "HEAD", "OPTIONS"):
        if not (
            origin.startswith("http://127.0.0.1:")
            or origin.startswith("http://localhost:")
            or origin.startswith("http://[::1]:")
            or origin in ("http://127.0.0.1", "http://localhost", "http://[::1]")
        ):
            return JSONResponse({"detail": "Forbidden cross-origin request."}, status_code=403)
    return await call_next(request)

_busy_op: str | None = None
_busy_since: float | None = None
_sync_version: int = 0
_last_event: dict[str, Any] = {"version": 0, "op": "init", "ts": 0.0, "detail": "Worker ready"}
_shared_cache: dict[str, Any] = {
    "neurons": None,
    "lens": None,
    "weights": None,
    "cartograph": None,
    "kl": None,
}
_active_history_ids: list[str] = []


def _bump_sync_locked(
    op: str,
    detail: str = "",
    clear_all: bool = False,
    extra_cache: dict[str, Any] | None = None,
) -> None:
    global _sync_version, _last_event
    with _sync_lock:
        if clear_all:
            for k in _shared_cache:
                _shared_cache[k] = None
        if extra_cache:
            _shared_cache.update(extra_cache)
        _sync_version += 1
        _last_event = {"version": _sync_version, "op": op, "ts": round(time.time(), 2), "detail": detail}


def _record_history_locked(
    label: str,
    kind: str,
    summary: str = "",
    concept: str | None = None,
    replay: dict[str, Any] | None = None,
    patch_path: str | None = None,
    save_sparse_snap: bool = False,
) -> dict[str, Any] | None:
    if not _session.model_name:
        return None
    snap_path = patch_path
    if save_sparse_snap and snap_path is None:
        try:
            snap_path = _session.save_last_step_snapshot(_history.make_snapshot_path(_session.model_name))
        except Exception:
            snap_path = None
    item = _history.record(
        model_name=_session.model_name,
        label=label,
        kind=kind,
        summary=summary,
        concept=concept,
        replay=replay,
        patch_path=snap_path,
    )
    _active_history_ids.append(item["id"])
    return item


class LoadReq(BaseModel):
    model: str
    dtype: Optional[str] = None
    device: Optional[str] = None


class HardwareConfigReq(BaseModel):
    device: Optional[str] = None
    dtype: Optional[str] = None
    cpu_threads: Optional[int] = Field(default=None, ge=1, le=256)


class KeybindsReq(BaseModel):
    keybinds: Optional[dict[str, str]] = None
    reset: bool = False


class ExportModelReq(BaseModel):
    name: str


class ChatSysPromptReq(BaseModel):
    scope: str
    system_prompt: str = ""


class ChatSaveThreadReq(BaseModel):
    scope: str
    thread_id: Optional[str] = None
    title: Optional[str] = None
    messages: list[dict[str, Any]]


class DownloadReq(BaseModel):
    repo_id: str
    hf_token: Optional[str] = None


class ModelDirReq(BaseModel):
    path: str


class HfTokenReq(BaseModel):
    token: str = ""


class ApiConfigReq(BaseModel):
    provider: Optional[str] = None
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model: Optional[str] = None
    clear_key: bool = False


class NeuronsReq(BaseModel):
    prompt_a: str
    prompt_b: Optional[str] = None
    top_k: int = Field(default=24, ge=1, le=200)


class ScanReq(BaseModel):
    prompt_a: str
    prompt_b: Optional[str] = None
    top_k: int = Field(default=24, ge=1, le=200)
    lens_top_k: int = Field(default=4, ge=1, le=50)


class LensReq(BaseModel):
    prompt: str
    top_k: int = Field(default=4, ge=1, le=50)


class WeightsReq(BaseModel):
    layer: int = Field(ge=0)
    param: str = "mlp.down_proj.weight"
    grid_w: int = Field(default=48, ge=1, le=256)
    grid_h: int = Field(default=8, ge=1, le=64)
    svd_k: int = Field(default=16, ge=1, le=128)


class PatchReq(BaseModel):
    op: str
    param: str
    factor: float = 1.0
    delta: float = 0.0
    vector: Optional[list[float]] = None
    side: str = "auto"
    rows: Optional[list[int]] = None
    cols: Optional[list[int]] = None
    head_idx: Optional[int] = None
    layer_idx: Optional[int] = None
    label: Optional[str] = None


class PatchBatchItem(BaseModel):
    op: str = "set_scale"
    param: str
    factor: float = 1.0
    delta: float = 0.0
    rows: Optional[list[int]] = None
    cols: Optional[list[int]] = None
    head_idx: Optional[int] = None
    layer_idx: Optional[int] = None


class PatchBatchReq(BaseModel):
    items: list[PatchBatchItem]
    label: Optional[str] = None
    concept: Optional[str] = None


class EraseConceptReq(BaseModel):
    good_prompt: str
    bad_prompt: str
    layer_idx: Optional[int] = Field(default=None, ge=0)
    strength: float = Field(default=1.5, ge=-3.0, le=3.0)
    num_layers: int = Field(default=3, ge=1, le=8)


class MapConceptReq(BaseModel):
    concept: str
    opposite: Optional[str] = None
    top_k: int = Field(default=64, ge=1, le=256)


class SteerConceptReq(BaseModel):
    strength: float = Field(default=1.0, ge=-3.0, le=3.0)
    layers: Optional[list[int]] = None


class ChatMsg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    messages: list[ChatMsg]
    max_new_tokens: int = Field(default=48, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42


class CopilotChatReq(BaseModel):
    messages: list[ChatMsg]
    max_rounds: int = Field(default=6, ge=1, le=12)


class CodeSearchReq(BaseModel):
    query: str = ""


class CodeExecReq(BaseModel):
    code: str


class SavePatchReq(BaseModel):
    filename: str
    notes: str = ""


class LoadPatchReq(BaseModel):
    path: str
    scale: float = 1.0
    force_model_mismatch: bool = False


class EvalReq(BaseModel):
    prompts: list[str]
    max_new_tokens: int = Field(default=40, ge=1, le=256)
    stochastic_temp: float = Field(default=0.6, ge=0.0, le=2.0)


class GenerateReq(BaseModel):
    prompt: str
    max_new_tokens: int = Field(default=48, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42


class CartographReq(BaseModel):
    good_prompt: str
    bad_prompt: str
    target_token: Optional[str] = None
    top_candidates: int = Field(default=8, ge=1, le=64)


def _run(
    op_name: str,
    fn,
    *args,
    sync_op: str | None = None,
    sync_detail: Any = None,
    cache_key: str | None = None,
    clear_all: bool = False,
    **kwargs,
):
    global _busy_op, _busy_since
    with _lock:
        _busy_op = op_name
        _busy_since = time.time()
        try:
            result = fn(*args, **kwargs)
            if sync_op is not None:
                detail = sync_detail(result) if callable(sync_detail) else (sync_detail or sync_op)
                extra = {cache_key: result} if cache_key else None
                _bump_sync_locked(sync_op, str(detail), clear_all=clear_all, extra_cache=extra)
            return result
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from None
        except SessionStateError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except (KeyError, ValueError, IndexError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from None
        finally:
            _busy_op = None
            _busy_since = None
            _clear_progress()


def _status_snapshot() -> dict[str, Any]:
    st = _session.status(cached=True)
    with _sync_lock:
        prog = dict(_op_progress) if _op_progress["active"] else dict(_dl_progress)
    active_op = _busy_op or _download_op
    active_since = _busy_since or _download_since
    st["busy"] = active_op is not None
    st["busy_op"] = active_op
    st["busy_elapsed_s"] = round(time.time() - active_since, 1) if active_since else 0.0
    st["progress"] = prog
    st["copilot_verified"] = _config.is_copilot_verified()
    return st


@app.get("/health")
def health():
    return {"ok": True, "pid": os.getpid(), "busy": _busy_op is not None, "busy_op": _busy_op}


@app.get("/status")
def status():
    return _status_snapshot()


@app.get("/sync")
def sync_state(snapshot: bool = False):
    with _sync_lock:
        ver = _sync_version
        ev = dict(_last_event)
        cache_copy = dict(_shared_cache) if snapshot else None
    out: dict[str, Any] = {"version": ver, "last_event": ev, "status": _status_snapshot()}
    if snapshot:
        out["cache"] = cache_copy
    return out


# ==================== CONFIG, MODELS & DOWNLOADS ====================


@app.get("/config")
def get_config():
    return _config.public_view()


@app.post("/config/model_dir")
def add_model_dir(req: ModelDirReq):
    try:
        cfg = _config.add_model_dir(req.path)
        _bump_sync_locked("config", f"Added model directory {req.path}")
        return cfg
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/config/model_dir/remove")
def remove_model_dir(req: ModelDirReq):
    cfg = _config.remove_model_dir(req.path)
    _bump_sync_locked("config", "Removed model directory")
    return cfg


@app.post("/config/hf_token")
def set_hf_token(req: HfTokenReq):
    return _config.set_hf_token(req.token)


@app.get("/hardware")
def get_hardware():
    info = detect_hardware()
    info["configured"] = _config.get_hardware()
    st = _session.status(cached=True)
    info["active_device"] = st.get("device")
    info["active_dtype"] = st.get("dtype")
    info["active_cpu_threads"] = torch.get_num_threads()
    return info


@app.post("/config/hardware")
def update_hardware_config(req: HardwareConfigReq):
    try:
        cfg = _config.update_hardware(device=req.device, dtype=req.dtype, cpu_threads=req.cpu_threads)
        if req.cpu_threads is not None:
            torch.set_num_threads(max(1, min(req.cpu_threads, os.cpu_count() or 64)))
        _bump_sync_locked("config", "Updated hardware settings")
        return cfg
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/config/keybinds")
def update_keybinds_config(req: KeybindsReq):
    try:
        cfg = _config.update_keybinds(updates=req.keybinds, reset=req.reset)
        _bump_sync_locked("config", "Updated keybinds")
        return cfg
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/config/api")
def update_api_config(req: ApiConfigReq):
    try:
        cfg = _config.update_api(
            provider=req.provider,
            base_url=req.base_url,
            api_key=req.api_key,
            model=req.model,
            clear_key=req.clear_key,
        )
        _bump_sync_locked("config", "Updated API settings")
        return cfg
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.get("/models")
def list_models():
    return _session.list_available_models()


@app.post("/models/download")
def download_model(req: DownloadReq):
    global _download_op, _download_since
    with _download_lock:
        _download_op = f"download:{req.repo_id}"
        _download_since = time.time()
        _set_progress("download", 1, 2, f"Downloading {req.repo_id} (.safetensors)...")
        try:
            tok = (req.hf_token or "").strip() or _config.get_hf_token()
            if req.hf_token and req.hf_token.strip():
                _config.set_hf_token(req.hf_token.strip())
            res = download_hf_model(req.repo_id, _config.get_primary_download_dir(), token=tok)
            _bump_sync_locked("download", f"Downloaded {res['name']} ({res['size_gb']} GB)")
            return res
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from None
        finally:
            _download_op = None
            _download_since = None
            _clear_progress("download")


@app.post("/load")
def load_model(req: LoadReq):
    def _do_load():
        hw = _config.get_hardware()
        dtype = req.dtype or hw.get("dtype") or "bfloat16"
        device = req.device or hw.get("device") or "auto"
        res = _session.load(req.model, dtype=dtype, device=device, progress_cb=_set_progress)
        _active_history_ids.clear()
        return res
    return _run(
        f"load:{req.model}",
        _do_load,
        sync_op="load",
        sync_detail=f"Loaded {req.model}",
        clear_all=True,
    )


# ==================== INSPECTION & SURGERY ====================


@app.post("/scan")
def quick_scan(req: ScanReq):
    def _do_scan():
        res = _session.quick_scan(req.prompt_a, req.prompt_b, req.top_k, req.lens_top_k)
        _bump_sync_locked(
            "scan",
            f"Scanned '{req.prompt_a[:36]}'",
            extra_cache={"neurons": res["neurons"], "lens": res["lens"]},
        )
        return res
    return _run("scan", _do_scan)


@app.post("/neurons")
def neurons(req: NeuronsReq):
    return _run(
        "neurons",
        _session.neuron_map,
        req.prompt_a,
        req.prompt_b,
        req.top_k,
        sync_op="neurons",
        sync_detail=f"Scan '{req.prompt_a[:36]}'",
        cache_key="neurons",
    )


@app.post("/lens")
def lens(req: LensReq):
    return _run(
        "lens",
        _session.logit_lens,
        req.prompt,
        req.top_k,
        sync_op="lens",
        sync_detail=f"Lens '{req.prompt[:36]}'",
        cache_key="lens",
    )


@app.post("/weights")
def weights(req: WeightsReq):
    return _run(
        "weights",
        _session.weight_inspect,
        req.layer,
        req.param,
        req.grid_w,
        req.grid_h,
        req.svd_k,
        sync_op="weights",
        sync_detail=f"Weights L{req.layer:02d} {req.param}",
        cache_key="weights",
    )


@app.post("/patch")
def patch(req: PatchReq):
    def _do_patch():
        res = _session.apply_patch(
            req.op,
            req.param,
            req.factor,
            req.delta,
            req.vector,
            req.side,
            req.rows,
            req.cols,
            req.head_idx,
            req.layer_idx,
            req.label,
        )
        if not res.get("noop"):
            _record_history_locked(
                label=res.get("label", req.op),
                kind="neurons",
                summary=f"{res.get('modified_elements', 0):,} weights",
                save_sparse_snap=True,
            )
            _bump_sync_locked("patch", res.get("label", req.op), clear_all=True)
        return res
    return _run(f"patch:{req.op}", _do_patch)


@app.post("/patch_batch")
def patch_batch(req: PatchBatchReq):
    items = [it.model_dump() for it in req.items]

    def _do_batch():
        res = _session.apply_patch_batch(items, req.label)
        if not res.get("noop"):
            _record_history_locked(
                label=res.get("label", f"batch({len(items)})"),
                kind="neurons",
                concept=req.concept,
                summary=f"{len(items)} targets · {res.get('modified_elements', 0):,} weights",
                save_sparse_snap=True,
            )
            _bump_sync_locked("patch", res.get("label", f"batch({len(items)})"), clear_all=True)
        return res
    return _run("patch_batch", _do_batch)


@app.post("/erase_concept")
def erase_concept(req: EraseConceptReq):
    def _do_erase():
        res = _session.erase_concept(
            req.good_prompt,
            req.bad_prompt,
            req.layer_idx,
            req.strength,
            req.num_layers,
        )
        layers_str = ", ".join(f"L{l}" for l in res.get("layers", []))
        _record_history_locked(
            label=f"Erase direction ({layers_str})",
            kind="erase",
            summary=f"{req.good_prompt[:32]} vs {req.bad_prompt[:24]}",
            replay={
                "type": "erase_concept",
                "good_prompt": req.good_prompt,
                "bad_prompt": req.bad_prompt,
                "layer_idx": req.layer_idx,
                "strength": req.strength,
                "num_layers": req.num_layers,
            },
        )
        _bump_sync_locked("patch", res.get("label", "erase_concept"), clear_all=True)
        return res
    return _run("erase_concept", _do_erase)


@app.post("/map_concept")
def map_concept(req: MapConceptReq):
    def _do_map():
        res = _session.map_concept(req.concept, req.opposite, req.top_k, progress_cb=_set_progress)
        _bump_sync_locked(
            "map_concept",
            f"Mapped concept '{res['concept']}'",
            extra_cache={"neurons": res["neurons"]},
        )
        return res
    return _run("map_concept", _do_map)


@app.post("/steer_concept")
def steer_concept(req: SteerConceptReq):
    def _do_steer():
        cmap = _session._last_concept_map
        opp = cmap.get("opposite") if isinstance(cmap, dict) else None
        res = _session.steer_concept(req.strength, req.layers)
        if res.get("mode") != "noop":
            c_name = res.get("concept", "concept")
            mode = res.get("mode", "steer")
            layers = res.get("layers", [])
            span = f"L{min(layers)}-L{max(layers)}" if layers else ""
            pretty = (
                f'Boost "{c_name}" ({req.strength:+.1f}x)'
                if mode == "boost"
                else f'Dual-erase "{c_name}"'
            )
            _record_history_locked(
                label=pretty,
                kind="steer" if mode == "boost" else "erase",
                concept=c_name,
                summary=f"{span} · {len(res.get('modified_tensors', []))} tensors",
                replay={
                    "type": "steer_concept",
                    "concept": c_name,
                    "opposite": opp,
                    "strength": req.strength,
                    "layers": req.layers,
                },
            )
            _bump_sync_locked("patch", res.get("label", "steer_concept"), clear_all=True)
        return res
    return _run("steer_concept", _do_steer)


@app.post("/chat")
def chat(req: ChatReq):
    msgs = [m.model_dump() for m in req.messages]
    return _run("chat", _session.chat_reply, msgs, req.max_new_tokens, req.temperature, req.seed)


@app.post("/undo")
def undo():
    def _do_undo():
        res = _session.undo()
        if res.get("ok"):
            if _active_history_ids:
                _active_history_ids.pop()
            _bump_sync_locked("undo", f"Undid {res.get('reverted', 'last edit')}", clear_all=True)
        return res
    return _run("undo", _do_undo)


@app.post("/undo_to/{step}")
def undo_to_step(step: int):
    def _do_undo_to():
        res = _session.undo_to(step)
        del _active_history_ids[step:]
        _bump_sync_locked("undo", f"Reverted to checkpoint {step}", clear_all=True)
        return res
    return _run(f"undo_to:{step}", _do_undo_to)


@app.post("/revert")
def revert():
    def _do_revert():
        res = _session.revert_all()
        _active_history_ids.clear()
        _bump_sync_locked("revert", f"Reset all ({res.get('reverted_steps', 0)} edits)", clear_all=True)
        return res
    return _run("revert", _do_revert)


@app.get("/kl")
def kl():
    def _do_kl():
        res = _session.compute_baseline_kl()
        if _session.model_name and _active_history_ids and res.get("mean_kl") is not None:
            _history.update_kl(_session.model_name, _active_history_ids[-1], res.get("mean_kl"))
        _bump_sync_locked("kl", f"Health KL={res.get('mean_kl')}", extra_cache={"kl": res})
        return res
    return _run("kl", _do_kl)


@app.get("/patches")
def list_patches():
    pdir = _session.patch_dir
    if not pdir.is_dir():
        return []
    out = []
    for f in sorted(pdir.glob("*.wsp.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
        out.append({
            "name": f.name,
            "path": str(f),
            "size_kb": round(f.stat().st_size / 1024.0, 2),
            "mtime": round(f.stat().st_mtime, 2),
        })
    return out


@app.get("/patches/download/{filename}")
def download_patch_file(filename: str):
    pdir = _session.patch_dir.resolve()
    safe = Path(filename).name
    target = (pdir / safe).resolve()
    if not target.is_file() or pdir not in target.parents or not target.name.endswith(".wsp.pt"):
        raise HTTPException(status_code=404, detail="Patch file not found.")
    return FileResponse(str(target), media_type="application/octet-stream", filename=target.name)


@app.post("/patches/upload")
async def upload_patch_file(request: Request, apply: bool = True, scale: float = 1.0):
    max_bytes = 256 * 1024 * 1024
    cl_raw = request.headers.get("content-length")
    if cl_raw:
        try:
            if int(cl_raw) > max_bytes:
                raise HTTPException(status_code=413, detail="Patch file exceeds 256 MB limit.")
        except ValueError:
            pass

    raw_name = request.headers.get("x-patch-name") or f"imported_{int(time.time())}.wsp.pt"
    from ops import _sanitize_patch_name
    try:
        safe_name = _sanitize_patch_name(raw_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    _session.patch_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = _session.patch_dir / f".upload_{uuid.uuid4().hex[:10]}.tmp"
    dest = _session.patch_dir / safe_name

    total = 0
    try:
        with tmp_path.open("wb") as fh:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail="Patch file exceeds 256 MB limit.")
                fh.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Empty patch file upload.")

        if not apply:
            def _validate_only():
                try:
                    payload = torch.load(tmp_path, map_location="cpu", weights_only=True)
                except Exception as exc:
                    raise ValueError(f"Invalid .wsp.pt patch file: {exc}") from None
                if not isinstance(payload, dict) or not isinstance(payload.get("patches"), dict):
                    raise ValueError("Invalid .wsp.pt patch format: missing 'patches' dict.")
                os.replace(tmp_path, dest)
                return {"ok": True, "name": safe_name, "path": str(dest), "applied": False}
            return await run_in_threadpool(_run, "upload_patch", _validate_only)

        def _do_apply_up():
            res = _session.load_sparse_patch(str(tmp_path), scale=scale, display_name=safe_name)
            os.replace(tmp_path, dest)
            if res.get("applied_weights", 0) > 0:
                _record_history_locked(
                    label=f"Imported {safe_name}",
                    kind="patch",
                    summary=f"{res.get('applied_weights', 0):,} weights",
                    patch_path=str(dest.resolve()),
                )
                _bump_sync_locked("load_patch", f"Imported {safe_name}", clear_all=True)
            return {"ok": True, "name": safe_name, "path": str(dest), "applied": True, "detail": res}

        return await run_in_threadpool(_run, "upload_patch", _do_apply_up)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


@app.post("/export_model")
def export_model(req: ExportModelReq):
    def _do_export():
        res = _session.export_modified_model(req.name, _config.get_primary_download_dir(), progress_cb=_set_progress)
        _bump_sync_locked("export", f"Exported modified model '{res['name']}' ({res['size_gb']} GB)")
        return res
    return _run(f"export:{req.name}", _do_export)


@app.post("/save_patch")
def save_patch(req: SavePatchReq):
    def _do_save():
        res = _session.save_sparse_patch(req.filename, req.notes)
        fname = Path(res["path"]).name
        res["filename"] = fname
        res["download_url"] = f"/patches/download/{fname}"
        _history.record(
            model_name=_session.model_name or "model",
            label=f"Saved patch: {fname}",
            kind="patch",
            summary=f"{res['size_kb']} KB · {res['total_changed']:,} weights",
            patch_path=res["path"],
        )
        _bump_sync_locked("save", f"Saved patch {fname}")
        return res
    return _run("save_patch", _do_save)


@app.post("/load_patch")
def load_patch(req: LoadPatchReq):
    def _do_load_patch():
        res = _session.load_sparse_patch(req.path, req.scale, req.force_model_mismatch)
        if res.get("applied_weights", 0) > 0:
            resolved = res.get("resolved_path") or req.path
            _record_history_locked(
                label=res.get("label", f"Load {Path(resolved).name}"),
                kind="patch",
                summary=f"{res.get('applied_weights', 0):,} weights",
                patch_path=resolved,
            )
            _bump_sync_locked("load_patch", res.get("label", "load_patch"), clear_all=True)
        return res
    return _run("load_patch", _do_load_patch)


@app.post("/eval")
def dual_eval(req: EvalReq):
    return _run("eval", _session.dual_temp_eval, req.prompts, req.max_new_tokens, req.stochastic_temp)


@app.post("/generate")
def generate(req: GenerateReq):
    return _run(
        "generate",
        lambda: {"text": _session.generate_text(req.prompt, req.max_new_tokens, req.temperature, req.seed)},
    )


@app.post("/cartograph")
def cartograph(req: CartographReq):
    return _run(
        "cartograph",
        _session.cartograph,
        req.good_prompt,
        req.bad_prompt,
        req.target_token,
        req.top_candidates,
        progress_cb=_set_progress,
        sync_op="cartograph",
        sync_detail=f"Cartograph '{req.good_prompt[:32]}'",
        cache_key="cartograph",
    )


# ==================== PERSISTENT PER-MODEL HISTORY ====================


@app.get("/history")
def get_history(model: Optional[str] = None):
    st = _session.status(cached=True)
    loaded_name = st.get("model_name") or ""
    mname = (model or "").strip() or loaded_name
    active = []
    if loaded_name and mname == loaded_name:
        cps = st.get("undo_checkpoints")
        if isinstance(cps, list):
            active = list(cps)
        else:
            for i, lbl in enumerate(st.get("undo_labels") or []):
                active.append({"step": i + 1, "label": lbl})
    saved = _history.list_entries(mname) if mname else []
    return {"model_name": mname, "active": active, "saved": saved}


@app.post("/history/replay/{entry_id}")
def replay_history_entry(entry_id: str, clean: bool = False):
    def _do_replay():
        if not _session.model_name:
            raise SessionStateError("No model loaded.")
        entry = _history.get_entry(_session.model_name, entry_id)
        if not entry:
            raise FileNotFoundError(f"History entry not found: {entry_id}")
        patch_path = entry.get("patch_path")
        replay = entry.get("replay")
        has_patch = bool(patch_path and Path(patch_path).is_file())
        rtype = replay.get("type") if isinstance(replay, dict) else None
        has_recipe = rtype in ("steer_concept", "erase_concept")
        if not has_patch and not has_recipe:
            raise ValueError("This history item has no valid snapshot or replay recipe available.")

        # Pre-validate patch readability & model compatibility before wiping RAM edits
        if has_patch:
            try:
                payload = torch.load(Path(patch_path), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ValueError(f"Saved snapshot is unreadable: {exc}") from None
            if not isinstance(payload, dict) or not isinstance(payload.get("patches"), dict):
                raise ValueError("Saved snapshot has invalid format.")
            saved_m = payload.get("model_name")
            if saved_m and saved_m != _session.model_name:
                raise ValueError(f"Snapshot was saved for '{saved_m}', not '{_session.model_name}'.")

        reverted_first = False
        if clean and _session.undo_stack:
            _session.revert_all()
            _active_history_ids.clear()
            reverted_first = True

        try:
            if has_patch:
                res = _session.load_sparse_patch(patch_path, scale=1.0)
                if res.get("applied_weights", 0) > 0:
                    _active_history_ids.append("")
                    _bump_sync_locked("patch", f"Re-applied {entry['label']}", clear_all=True)
                elif reverted_first:
                    _bump_sync_locked("revert", f"Restored baseline for {entry['label']}", clear_all=True)
                return {"ok": True, "replayed": entry["label"], "clean": clean, "detail": res}
            if rtype == "steer_concept":
                _session.map_concept(replay["concept"], replay.get("opposite"), top_k=64, progress_cb=_set_progress)
                res = _session.steer_concept(float(replay.get("strength", 1.0)), replay.get("layers"))
                if res.get("mode") != "noop":
                    _active_history_ids.append("")
                    _bump_sync_locked("patch", f"Re-applied {entry['label']}", clear_all=True)
                elif reverted_first:
                    _bump_sync_locked("revert", f"Restored baseline for {entry['label']}", clear_all=True)
                return {"ok": True, "replayed": entry["label"], "clean": clean, "detail": res}
            if rtype == "erase_concept":
                res = _session.erase_concept(
                    replay["good_prompt"],
                    replay["bad_prompt"],
                    replay.get("layer_idx"),
                    float(replay.get("strength", 1.5)),
                    int(replay.get("num_layers", 3)),
                )
                _active_history_ids.append("")
                _bump_sync_locked("patch", f"Re-applied {entry['label']}", clear_all=True)
                return {"ok": True, "replayed": entry["label"], "clean": clean, "detail": res}
        except Exception:
            if reverted_first:
                _bump_sync_locked("revert", "Reverted baseline before failed replay", clear_all=True)
            raise
    return _run(f"replay:{entry_id}", _do_replay)


# ==================== PERSISTENT CHAT THREADS & SYSTEM PROMPT ====================


@app.get("/chats")
def get_chats(scope: Optional[str] = None):
    sc = (scope or "").strip() or (_session.model_name or "default")
    return _chats.get_scope(sc)


@app.post("/chats/system_prompt")
def set_chat_system_prompt(req: ChatSysPromptReq):
    return _chats.set_system_prompt(req.scope, req.system_prompt)


@app.post("/chats/save")
def save_chat_thread(req: ChatSaveThreadReq):
    try:
        return _chats.save_thread(req.scope, req.messages, req.thread_id, req.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.delete("/chats/{thread_id}")
def delete_chat_thread(thread_id: str, scope: Optional[str] = None):
    sc = (scope or "").strip() or (_session.model_name or "default")
    if not _chats.delete_thread(sc, thread_id):
        raise HTTPException(status_code=404, detail="Chat thread not found.")
    return {"ok": True, "deleted": thread_id}


@app.delete("/history/{entry_id}")
def delete_history_entry(entry_id: str, model: Optional[str] = None):
    mname = (model or "").strip() or _session.model_name or ""
    if not mname:
        raise HTTPException(status_code=400, detail="No model specified or loaded.")
    removed = _history.delete_entry(mname, entry_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"History entry not found: {entry_id}")
    return {"ok": True, "deleted": entry_id}


@app.post("/history/clear")
def clear_history(model: Optional[str] = None):
    mname = (model or "").strip() or _session.model_name or ""
    if not mname:
        raise HTTPException(status_code=400, detail="No model specified or loaded.")
    count = _history.clear_model(mname)
    return {"ok": True, "cleared": count}


# ==================== CO-PILOT, CODE MODE & MCP INFO ====================


@app.post("/copilot/verify")
def copilot_verify():
    api_cfg = _config.get_api_raw()
    try:
        res = verify_api_connection(api_cfg)
        _config.set_api_verified(True)
        _bump_sync_locked("config", f"Verified Co-Pilot ({api_cfg.get('model')})")
        return {"ok": True, "verification": res, "config": _config.public_view()}
    except Exception as exc:
        _config.set_api_verified(False)
        _bump_sync_locked("config", "Co-Pilot verification failed")
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/copilot/chat")
def copilot_chat(req: CopilotChatReq):
    api_cfg = _config.get_api_raw()
    if not api_cfg.get("verified"):
        raise HTTPException(status_code=400, detail="Co-Pilot API key is not verified yet. Open Settings to verify.")
    wsp = WspClient(base_url=_internal_worker_url())
    try:
        msgs = [m.model_dump() for m in req.messages]
        return run_copilot_chat(api_cfg, msgs, wsp, max_rounds=req.max_rounds)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@app.post("/code_mode/search")
def code_mode_search(req: CodeSearchReq):
    return {"docs": search_sdk_docs(req.query)}


@app.post("/code_mode/execute")
def code_mode_execute(req: CodeExecReq):
    wsp = WspClient(base_url=_internal_worker_url())
    return execute_code(req.code, wsp)


@app.get("/mcp/info")
def mcp_info():
    py_exe = sys.executable
    mcp_script = str(MCP_SCRIPT_PATH.resolve())
    skill_file = str(SKILL_PATH.resolve())
    worker_url = _internal_worker_url()
    snippet = {
        "mcpServers": {
            "weight-lab": {
                "command": py_exe,
                "args": [mcp_script],
                "env": {"WSP_URL": worker_url},
            }
        }
    }
    return {
        "mode": "code_mode",
        "worker_url": worker_url,
        "python": py_exe,
        "mcp_script": mcp_script,
        "skill_path": skill_file,
        "tools": ["wsp_status", "wsp_search", "wsp_execute"],
        "config_snippet": snippet,
    }


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


def main() -> None:
    global _bound_host, _bound_port
    parser = argparse.ArgumentParser(description="WEIGHT.LAB persistent model worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8742)
    parser.add_argument("--models-dir", default=None, help="Additional local models directory")
    parser.add_argument("--preload", default=None, help="Optional model name/path to preload on startup")
    parser.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", default=None, help="Compute device override (auto, cpu, cuda:0, mps, xpu:0)")
    args = parser.parse_args()

    _bound_host = args.host
    _bound_port = args.port
    if args.models_dir:
        p = Path(args.models_dir)
        if p.is_dir():
            os.environ["WSP_MODELS_DIR"] = str(p.resolve())

    if args.preload:
        def _bg_preload() -> None:
            print(f"[WEIGHT.LAB] Preloading {args.preload}...", flush=True)
            try:
                with _lock:
                    global _busy_op, _busy_since
                    _busy_op = f"load:{args.preload}"
                    _busy_since = time.time()
                    try:
                        hw = _config.get_hardware()
                        eff_dtype = args.dtype or hw.get("dtype") or "bfloat16"
                        eff_dev = args.device or hw.get("device") or "auto"
                        st = _session.load(args.preload, eff_dtype, device=eff_dev, progress_cb=_set_progress)
                        _bump_sync_locked("load", f"Preloaded {st['model_name']}", clear_all=True)
                        print(
                            f"[WEIGHT.LAB] Loaded {st['model_name']} on {st.get('device')} ({st.get('approx_weight_gb', 0)} GB) in {st.get('load_seconds')}s",
                            flush=True,
                        )
                    finally:
                        _busy_op = None
                        _busy_since = None
                        _clear_progress()
            except Exception as exc:
                print(f"[WEIGHT.LAB] Preload failed: {exc}", flush=True)
        threading.Thread(target=_bg_preload, daemon=True).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
