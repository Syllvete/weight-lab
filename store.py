"""Local configuration, persistent per-model surgery history, and saved chat threads."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_DIR = REPO_ROOT / "models"
DEFAULT_HISTORY_DIR = REPO_ROOT / "_history"
DEFAULT_PATCHES_DIR = REPO_ROOT / "_patches"
DEFAULT_CHATS_DIR = REPO_ROOT / "_chats"
CONFIG_PATH = REPO_ROOT / "config.json"

MAX_HISTORY_PER_MODEL = 60
MAX_CHATS_PER_SCOPE = 40

DEFAULT_KEYBINDS: dict[str, str] = {
    "multi_select_mod": "shift",
    "toggle_chat": "c",
    "toggle_concept": "m",
    "grab_circuit": "g",
    "undo": "ctrl+z",
    "apply": "ctrl+enter",
    "focus_prompt": "/",
    "open_settings": ",",
}


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", (name or "").strip()).strip("._")
    return slug or "model"


def _mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 12:
        return "*" * len(s)
    return f"{s[:3]}...{s[-3:]}"


def _norm_path_key(raw: str) -> str:
    cleaned = (raw or "").strip().strip('"')
    if not cleaned:
        return ""
    p = Path(cleaned)
    try:
        if p.exists():
            return str(p.resolve()).lower()
    except OSError:
        pass
    return os.path.normpath(cleaned).rstrip("\\/").lower()


def default_config() -> dict[str, Any]:
    cpu_cnt = os.cpu_count() or 6
    return {
        "model_dirs": [],
        "hf_token": "",
        "hardware": {
            "device": "auto",
            "dtype": "bfloat16",
            "cpu_threads": min(6, cpu_cnt),
        },
        "keybinds": dict(DEFAULT_KEYBINDS),
        "api": {
            "provider": "openai_compat",
            "base_url": "https://api.openai.com/v1",
            "api_key": "",
            "model": "gpt-4o-mini",
            "verified": False,
            "verified_at": None,
        },
    }


class ConfigStore:
    """Thread-safe local config.json store for models, hardware, keybinds, HF token, and Co-Pilot API."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data = self._load()

    def _load(self) -> dict[str, Any]:
        base = default_config()
        if not self.path.is_file():
            return base
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return base
            if isinstance(raw.get("model_dirs"), list):
                base["model_dirs"] = [str(d).strip() for d in raw["model_dirs"] if str(d).strip()]
            if isinstance(raw.get("hf_token"), str):
                base["hf_token"] = raw["hf_token"].strip()
            if isinstance(raw.get("hardware"), dict):
                hw = base["hardware"]
                if isinstance(raw["hardware"].get("device"), str):
                    hw["device"] = raw["hardware"]["device"].strip() or "auto"
                if raw["hardware"].get("dtype") in ("bfloat16", "float16", "float32"):
                    hw["dtype"] = raw["hardware"]["dtype"]
                ct = raw["hardware"].get("cpu_threads")
                if isinstance(ct, int) and 1 <= ct <= max(1, os.cpu_count() or 64):
                    hw["cpu_threads"] = ct
            if isinstance(raw.get("keybinds"), dict):
                kb = base["keybinds"]
                for k in DEFAULT_KEYBINDS:
                    v = raw["keybinds"].get(k)
                    if isinstance(v, str) and v.strip():
                        kb[k] = v.strip().lower()
            if isinstance(raw.get("api"), dict):
                api = base["api"]
                for k in ("provider", "base_url", "api_key", "model"):
                    if isinstance(raw["api"].get(k), str):
                        api[k] = raw["api"][k].strip()
                api["verified"] = bool(raw["api"].get("verified", False))
                va = raw["api"].get("verified_at")
                api["verified_at"] = float(va) if isinstance(va, (int, float)) else None
        except Exception:
            return base
        return base

    def _save(self) -> None:
        _atomic_write_json(self.path, self._data)

    def get_model_roots(self) -> list[Path]:
        with self._lock:
            roots: list[Path] = []
            seen: set[str] = set()

            def _add(p: Path) -> None:
                key = _norm_path_key(str(p))
                if key and key not in seen:
                    seen.add(key)
                    roots.append(p)

            env_dir = os.environ.get("WSP_MODELS_DIR", "").strip()
            if env_dir:
                _add(Path(env_dir))
            for d in self._data.get("model_dirs", []):
                if d:
                    _add(Path(d))
            _add(DEFAULT_MODELS_DIR)
            return roots

    def get_primary_download_dir(self) -> Path:
        with self._lock:
            env_dir = os.environ.get("WSP_MODELS_DIR", "").strip()
            if env_dir and Path(env_dir).is_dir():
                return Path(env_dir)
            for d in self._data.get("model_dirs", []):
                p = Path(d)
                if p.is_dir():
                    return p
            DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
            return DEFAULT_MODELS_DIR

    def get_hf_token(self) -> str:
        with self._lock:
            return self._data.get("hf_token") or os.environ.get("HF_TOKEN", "").strip()

    def get_hardware(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data["hardware"])

    def get_keybinds(self) -> dict[str, str]:
        with self._lock:
            return dict(self._data["keybinds"])

    def get_api_raw(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data["api"])

    def is_copilot_verified(self) -> bool:
        with self._lock:
            return bool(self._data["api"].get("verified", False))

    def public_view(self) -> dict[str, Any]:
        with self._lock:
            api = self._data["api"]
            saved_hf = self._data.get("hf_token", "")
            env_hf = os.environ.get("HF_TOKEN", "").strip()
            eff_hf = saved_hf or env_hf
            return {
                "model_dirs": list(self._data.get("model_dirs", [])),
                "active_roots": [str(p) for p in self.get_model_roots()],
                "download_dir": str(self.get_primary_download_dir()),
                "has_saved_hf_token": bool(saved_hf),
                "has_env_hf_token": bool(env_hf),
                "has_hf_token": bool(eff_hf),
                "hf_token_hint": _mask_secret(eff_hf),
                "hardware": dict(self._data["hardware"]),
                "keybinds": dict(self._data["keybinds"]),
                "default_keybinds": dict(DEFAULT_KEYBINDS),
                "api": {
                    "provider": api["provider"],
                    "base_url": api["base_url"],
                    "model": api["model"],
                    "has_api_key": bool(api.get("api_key")),
                    "api_key_hint": _mask_secret(api.get("api_key", "")),
                    "verified": bool(api.get("verified", False)),
                    "verified_at": api.get("verified_at"),
                },
            }

    def add_model_dir(self, path_str: str) -> dict[str, Any]:
        raw = (path_str or "").strip().strip('"')
        if not raw:
            raise ValueError("Directory path cannot be empty.")
        p = Path(raw)
        if not p.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {raw}")
        resolved = str(p.resolve())
        norm = _norm_path_key(resolved)
        with self._lock:
            dirs = self._data.setdefault("model_dirs", [])
            if not any(_norm_path_key(d) == norm for d in dirs):
                dirs.insert(0, resolved)
                self._save()
            return self.public_view()

    def remove_model_dir(self, path_str: str) -> dict[str, Any]:
        target = _norm_path_key(path_str)
        with self._lock:
            dirs = self._data.get("model_dirs", [])
            self._data["model_dirs"] = [d for d in dirs if _norm_path_key(d) != target]
            self._save()
            return self.public_view()

    def set_hf_token(self, token: str) -> dict[str, Any]:
        with self._lock:
            self._data["hf_token"] = (token or "").strip()
            self._save()
            return self.public_view()

    def update_hardware(
        self,
        device: str | None = None,
        dtype: str | None = None,
        cpu_threads: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            hw = self._data["hardware"]
            if device is not None:
                d = device.strip().lower()
                if not (d in ("auto", "cpu", "mps") or re.fullmatch(r"(cuda|xpu)(:\d+)?", d)):
                    raise ValueError(f"Unsupported device '{device}'. Use auto, cpu, cuda:0, mps, or xpu:0.")
                hw["device"] = d
            if dtype is not None:
                if dtype not in ("bfloat16", "float16", "float32"):
                    raise ValueError(f"Unsupported dtype '{dtype}'. Use bfloat16, float16, or float32.")
                hw["dtype"] = dtype
            if cpu_threads is not None:
                max_t = max(1, os.cpu_count() or 64)
                if not isinstance(cpu_threads, int) or cpu_threads < 1 or cpu_threads > max_t:
                    raise ValueError(f"cpu_threads must be between 1 and {max_t}.")
                hw["cpu_threads"] = cpu_threads
            self._save()
            return self.public_view()

    def update_keybinds(self, updates: dict[str, str] | None = None, reset: bool = False) -> dict[str, Any]:
        with self._lock:
            if reset:
                self._data["keybinds"] = dict(DEFAULT_KEYBINDS)
            elif updates:
                kb = self._data["keybinds"]
                for k, v in updates.items():
                    if k not in DEFAULT_KEYBINDS:
                        continue
                    val = str(v or "").strip().lower()
                    if k == "multi_select_mod":
                        if val not in ("shift", "ctrl", "alt"):
                            raise ValueError("multi_select_mod must be shift, ctrl, or alt.")
                        kb[k] = val
                    elif val and len(val) <= 24:
                        kb[k] = val
            self._save()
            return self.public_view()

    def update_api(
        self,
        provider: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        clear_key: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            api = self._data["api"]
            changed = False
            if provider is not None:
                p = provider.strip()
                if p not in ("openai_compat", "gemini", "anthropic"):
                    raise ValueError(f"Unsupported provider '{p}'. Use openai_compat, gemini, or anthropic.")
                if p != api["provider"]:
                    api["provider"] = p
                    changed = True
            if base_url is not None:
                u = base_url.strip().rstrip("/")
                if u != api["base_url"]:
                    api["base_url"] = u
                    changed = True
            if clear_key:
                if api["api_key"]:
                    api["api_key"] = ""
                    changed = True
            elif api_key is not None and api_key.strip():
                k = api_key.strip()
                if k != api["api_key"]:
                    api["api_key"] = k
                    changed = True
            if model is not None:
                m = model.strip()
                if m != api["model"]:
                    api["model"] = m
                    changed = True

            if changed:
                api["verified"] = False
                api["verified_at"] = None
                self._save()
            return self.public_view()

    def set_api_verified(self, verified: bool) -> dict[str, Any]:
        with self._lock:
            api = self._data["api"]
            api["verified"] = bool(verified)
            api["verified_at"] = round(time.time(), 2) if verified else None
            self._save()
            return self.public_view()


class HistoryStore:
    """Thread-safe per-model edit history persisting across sessions."""

    def __init__(self, root: Path = DEFAULT_HISTORY_DIR):
        self.root = Path(root)
        self.snap_dir = self.root / "snapshots"
        self._lock = threading.RLock()

    def _model_file(self, model_name: str) -> Path:
        return self.root / f"{_safe_slug(model_name)}.json"

    def list_entries(self, model_name: str) -> list[dict[str, Any]]:
        if not model_name:
            return []
        with self._lock:
            f = self._model_file(model_name)
            if not f.is_file():
                return []
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                entries = data.get("entries", []) if isinstance(data, dict) else []
                return entries if isinstance(entries, list) else []
            except Exception:
                return []

    def _write_entries(self, model_name: str, entries: list[dict[str, Any]]) -> None:
        _atomic_write_json(self._model_file(model_name), {"model_name": model_name, "entries": entries})

    def record(
        self,
        model_name: str,
        label: str,
        kind: str,
        summary: str = "",
        concept: str | None = None,
        mean_kl: float | None = None,
        replay: dict[str, Any] | None = None,
        patch_path: str | None = None,
    ) -> dict[str, Any]:
        if not model_name:
            raise ValueError("model_name is required to record history.")
        with self._lock:
            entries = self.list_entries(model_name)
            entry_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            item = {
                "id": entry_id,
                "timestamp": round(time.time(), 2),
                "model_name": model_name,
                "label": label,
                "kind": kind,
                "concept": concept,
                "summary": summary,
                "mean_kl": mean_kl,
                "replay": replay,
                "patch_path": patch_path,
            }
            entries.insert(0, item)
            if len(entries) > MAX_HISTORY_PER_MODEL:
                evicted = entries[MAX_HISTORY_PER_MODEL:]
                entries = entries[:MAX_HISTORY_PER_MODEL]
                for old in evicted:
                    self._remove_owned_snapshot(old.get("patch_path"))
            self._write_entries(model_name, entries)
            return item

    def update_kl(self, model_name: str, entry_id: str, mean_kl: float | None) -> None:
        if not model_name or not entry_id:
            return
        with self._lock:
            entries = self.list_entries(model_name)
            for item in entries:
                if item.get("id") == entry_id:
                    item["mean_kl"] = mean_kl
                    self._write_entries(model_name, entries)
                    return

    def get_entry(self, model_name: str, entry_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self.list_entries(model_name):
                if item.get("id") == entry_id:
                    return item
            return None

    def delete_entry(self, model_name: str, entry_id: str) -> bool:
        with self._lock:
            entries = self.list_entries(model_name)
            kept = []
            removed = False
            for item in entries:
                if item.get("id") == entry_id:
                    self._remove_owned_snapshot(item.get("patch_path"))
                    removed = True
                else:
                    kept.append(item)
            if removed:
                self._write_entries(model_name, kept)
            return removed

    def clear_model(self, model_name: str) -> int:
        with self._lock:
            entries = self.list_entries(model_name)
            for item in entries:
                self._remove_owned_snapshot(item.get("patch_path"))
            f = self._model_file(model_name)
            if f.is_file():
                f.unlink()
            return len(entries)

    def make_snapshot_path(self, model_name: str) -> Path:
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{_safe_slug(model_name)}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.wsp.pt"
        return self.snap_dir / tag

    def _remove_owned_snapshot(self, patch_path: str | None) -> None:
        if not patch_path:
            return
        try:
            p = Path(patch_path).resolve()
            if self.snap_dir.exists() and p.is_file() and self.snap_dir.resolve() in p.parents:
                p.unlink()
        except Exception:
            pass


class ChatStore:
    """Thread-safe persistent multi-thread chat history stored on disk per model (and Co-Pilot)."""

    def __init__(self, root: Path = DEFAULT_CHATS_DIR):
        self.root = Path(root)
        self._lock = threading.RLock()

    def _scope_file(self, scope: str) -> Path:
        if scope == "__copilot__":
            return self.root / "_sys_copilot.json"
        return self.root / f"model_{_safe_slug(scope)}.json"

    def _load_scope(self, scope: str) -> dict[str, Any]:
        f = self._scope_file(scope)
        if not f.is_file():
            return {"scope": scope, "system_prompt": "", "threads": []}
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "scope": scope,
                    "system_prompt": str(data.get("system_prompt") or ""),
                    "threads": data.get("threads", []) if isinstance(data.get("threads"), list) else [],
                }
        except Exception:
            pass
        return {"scope": scope, "system_prompt": "", "threads": []}

    def _save_scope(self, scope: str, data: dict[str, Any]) -> None:
        _atomic_write_json(self._scope_file(scope), data)

    def get_scope(self, scope: str) -> dict[str, Any]:
        with self._lock:
            return self._load_scope(scope)

    def set_system_prompt(self, scope: str, system_prompt: str) -> dict[str, Any]:
        with self._lock:
            data = self._load_scope(scope)
            data["system_prompt"] = (system_prompt or "").strip()[:4000]
            self._save_scope(scope, data)
            return data

    def save_thread(
        self,
        scope: str,
        messages: list[dict[str, Any]],
        thread_id: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        clean = [m for m in messages if isinstance(m, dict) and str(m.get("content", "")).strip()][-80:]
        if not clean:
            raise ValueError("Cannot save an empty chat thread.")
        with self._lock:
            data = self._load_scope(scope)
            threads = data["threads"]
            tid = (thread_id or "").strip() or f"chat_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
            first_user = next((str(m.get("content", "")).strip() for m in clean if m.get("role") == "user"), "Chat")
            auto_title = (title or "").strip() or (first_user[:42] + ("…" if len(first_user) > 42 else ""))
            now = round(time.time(), 2)

            existing = next((t for t in threads if t.get("id") == tid), None)
            if existing is not None:
                existing["title"] = auto_title
                existing["updated_at"] = now
                existing["messages"] = clean
                threads.remove(existing)
                threads.insert(0, existing)
                saved = existing
            else:
                saved = {
                    "id": tid,
                    "title": auto_title,
                    "created_at": now,
                    "updated_at": now,
                    "messages": clean,
                }
                threads.insert(0, saved)
            if len(threads) > MAX_CHATS_PER_SCOPE:
                data["threads"] = threads[:MAX_CHATS_PER_SCOPE]
            self._save_scope(scope, data)
            return saved

    def delete_thread(self, scope: str, thread_id: str) -> bool:
        with self._lock:
            data = self._load_scope(scope)
            before = len(data["threads"])
            data["threads"] = [t for t in data["threads"] if t.get("id") != thread_id]
            if len(data["threads"]) != before:
                self._save_scope(scope, data)
                return True
            return False
