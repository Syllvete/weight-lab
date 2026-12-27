"""Core PyTorch weight-space programming and interpretability engine."""

from __future__ import annotations

import gc
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODELS_ROOT = Path(__file__).resolve().parent / "models"
DEFAULT_PATCHES_ROOT = Path(__file__).resolve().parent / "_patches"

HALFTONE_RAMP = " .:-=+*#%@"
BRAILLE_SPARK = " ⣀⣤⣶⣿"

DEFAULT_NEUTRAL_PROMPTS = [
    "The capital of France is",
    "Water boils at 100 degrees Celsius at standard",
    "In Python, a list is defined using square",
    "The planets in our solar system orbit the",
]

_INPUT_SIDE_PROJS = ("q_proj", "k_proj", "v_proj", "qkv_proj", "in_proj", "gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1", "dense_h_to_4h")
_OUTPUT_SIDE_PROJS = ("o_proj", "out_proj", "down_proj", "w2", "c_proj", "fc2", "dense", "dense_4h_to_h", "ff_out", "attn_out")


class SessionStateError(ValueError):
    """Raised for user-recoverable session state errors (e.g. no model loaded)."""


@dataclass
class SliceBackup:
    param_name: str
    flat_indices: torch.Tensor | None  # None = full dense backup (zero index overhead!)
    orig_values: torch.Tensor          # 1D (if sparse) or full-shape (if dense) CPU tensor in param dtype


@dataclass
class UndoEntry:
    label: str
    timestamp: float
    backups: list[SliceBackup]


def _safe_float(val: float, ndigits: int | None = None) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits) if ndigits is not None else float(val)


def _to_halftone(values: list[float], width: int = 48) -> str:
    if not values:
        return " " * width
    t = torch.tensor(values, dtype=torch.float32)
    t = torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)
    if t.numel() != width:
        t = F.interpolate(t.view(1, 1, -1), size=width, mode="area").view(-1)
    vmin, vmax = float(t.min().item()), float(t.max().item())
    span = vmax - vmin
    if span < 1e-12:
        return HALFTONE_RAMP[0] * width
    n_ramp = len(HALFTONE_RAMP) - 1
    return "".join(HALFTONE_RAMP[max(0, min(n_ramp, int(round(((v - vmin) / span) * n_ramp))))] for v in t.tolist())


def _bin_vector_peaks(vec: torch.Tensor, n_bins: int = 96) -> tuple[list[float], list[int], list[float]]:
    """
    Downsample a 1D activation/diff vector into `n_bins` exact contiguous buckets.
    Uses max-abs per bin so single bright neuron spikes remain sharp on canvas,
    and returns the exact peak neuron index + signed value inside every bin for click-to-target accuracy.
    """
    n = int(vec.numel())
    if n == 0 or n_bins < 1:
        return [], [], []
    clean = torch.nan_to_num(vec.float(), nan=0.0, posinf=0.0, neginf=0.0)
    abs_v = clean.abs()
    gmax = float(abs_v.max().item())
    norms: list[float] = []
    peak_idxs: list[int] = []
    peak_vals: list[float] = []
    for b in range(n_bins):
        s = (b * n) // n_bins
        e = max(s + 1, ((b + 1) * n) // n_bins)
        e = min(e, n)
        if s >= n:
            s = n - 1
            e = n
        seg = abs_v[s:e]
        rel_i = int(torch.argmax(seg).item())
        idx = s + rel_i
        mag = float(seg[rel_i].item())
        norms.append(round(mag / gmax, 4) if gmax > 1e-12 else 0.0)
        peak_idxs.append(idx)
        peak_vals.append(_safe_float(float(clean[idx].item()), 4) or 0.0)
    return norms, peak_idxs, peak_vals


def _to_braille_spark(values: list[float], width: int = 16) -> str:
    clean = [v for v in values if v is not None and math.isfinite(v)]
    if not clean:
        return ""
    t = torch.tensor(clean, dtype=torch.float32)
    if t.numel() > width:
        t = F.interpolate(t.view(1, 1, -1), size=width, mode="area").view(-1)
    vmax = float(t.max().item())
    if vmax < 1e-12:
        return BRAILLE_SPARK[0] * t.numel()
    n_ramp = len(BRAILLE_SPARK) - 1
    return "".join(BRAILLE_SPARK[max(0, min(n_ramp, int(round((v / vmax) * n_ramp))))] for v in t.tolist())


def _find_attr_chain(obj: Any, candidates: list[str]) -> tuple[str | None, Any]:
    for path in candidates:
        cur = obj
        ok = True
        for part in path.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and cur is not None:
            return path, cur
    return None, None


def _sanitize_patch_name(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._")
    if not name:
        raise ValueError("Invalid patch filename.")
    if not name.endswith(".wsp.pt"):
        name = f"{name}.wsp.pt"
    return name


def detect_hardware() -> dict[str, Any]:
    """Return available compute devices and CPU core count for the hardware selector."""
    import os
    devices: list[dict[str, Any]] = [
        {"id": "auto", "label": "Auto (best available)", "kind": "auto"},
        {"id": "cpu", "label": f"CPU ({os.cpu_count() or 1} threads)", "kind": "cpu"},
    ]
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            vram_gb = round(props.total_memory / (1024 ** 3), 1)
            devices.append({"id": f"cuda:{i}", "label": f"CUDA:{i} — {props.name} ({vram_gb} GB)", "kind": "cuda"})
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append({"id": "mps", "label": "Apple Silicon (MPS)", "kind": "mps"})
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        for i in range(torch.xpu.device_count()):
            devices.append({"id": f"xpu:{i}", "label": f"Intel XPU:{i}", "kind": "xpu"})
    return {
        "devices": devices,
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "xpu_available": bool(hasattr(torch, "xpu") and torch.xpu.is_available()),
    }


def resolve_torch_device(device_pref: str = "auto") -> torch.device:
    pref = (device_pref or "auto").strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu:0")
        return torch.device("cpu")
    if pref == "cpu":
        return torch.device("cpu")
    if re.fullmatch(r"cuda(:\d+)?", pref):
        if not torch.cuda.is_available():
            raise ValueError("CUDA GPU requested, but PyTorch CUDA is not available on this machine.")
        dev = torch.device(pref)
        idx = dev.index or 0
        cnt = torch.cuda.device_count()
        if idx < 0 or idx >= cnt:
            raise ValueError(f"Requested {pref}, but only {cnt} CUDA GPU(s) detected (0..{max(0, cnt - 1)}).")
        return dev
    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise ValueError("Apple MPS requested, but MPS is not available on this machine.")
        return torch.device("mps")
    if re.fullmatch(r"xpu(:\d+)?", pref):
        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            raise ValueError("Intel XPU requested, but PyTorch XPU is not available on this machine.")
        dev = torch.device(pref)
        idx = dev.index or 0
        cnt = torch.xpu.device_count()
        if idx < 0 or idx >= cnt:
            raise ValueError(f"Requested {pref}, but only {cnt} Intel XPU device(s) detected (0..{max(0, cnt - 1)}).")
        return dev
    raise ValueError(f"Unsupported device '{device_pref}'.")


def download_hf_model(repo_id: str, dest_root: Path, token: str | None = None) -> dict[str, Any]:
    """Download a Hugging Face safetensors checkpoint (skipping duplicate .bin/.gguf/.onnx files)."""
    clean_id = (repo_id or "").strip().strip("/")
    if not clean_id or "/" not in clean_id or ".." in clean_id or "\\" in clean_id:
        raise ValueError("Provide a valid Hugging Face repo ID like 'LiquidAI/LFM2.5-350M-Instruct'.")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is not installed. Run pip install huggingface_hub.") from exc

    owner_slug = re.sub(r"[^A-Za-z0-9._-]", "-", clean_id.split("/")[0]).strip(".-")
    repo_slug = re.sub(r"[^A-Za-z0-9._-]", "-", clean_id.split("/")[-1]).strip(".-") or "model"
    target_dir = Path(dest_root) / repo_slug
    if target_dir.exists():
        rid_file = target_dir / ".repo_id"
        existing_rid = rid_file.read_text(encoding="utf-8").strip().lower() if rid_file.is_file() else ""
        if existing_rid != clean_id.lower():
            target_dir = Path(dest_root) / f"{owner_slug}--{repo_slug}"
    existed_before = target_dir.exists()
    target_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    try:
        snapshot_download(
            repo_id=clean_id,
            local_dir=str(target_dir),
            token=(token or "").strip() or None,
            allow_patterns=[
                "*.safetensors",
                "*.json",
                "*.spm",
                "*.model",
                "*.tiktoken",
                "vocab.txt",
                "merges.txt",
            ],
            ignore_patterns=["*.bin", "*.pt", "*.gguf", "*.onnx", "original/*", "flax_*", "tf_*"],
        )
        if not (target_dir / "config.json").is_file() or not list(target_dir.glob("*.safetensors")):
            raise ValueError(f"Repository '{clean_id}' did not contain a safetensors checkpoint with config.json.")
        (target_dir / ".repo_id").write_text(clean_id, encoding="utf-8")
    except Exception:
        if not existed_before and target_dir.exists():
            import shutil
            shutil.rmtree(target_dir, ignore_errors=True)
        raise
    size_gb = round(
        sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file() and ".cache" not in p.parts) / 1e9,
        2,
    )
    return {
        "ok": True,
        "repo_id": clean_id,
        "name": target_dir.name,
        "path": str(target_dir),
        "size_gb": size_gb,
        "elapsed_s": round(time.time() - t0, 1),
    }


class ModelSession:
    def __init__(
        self,
        wsp_root: Path = DEFAULT_MODELS_ROOT,
        model_roots_fn: Callable[[], list[Path]] | None = None,
        patch_dir: Path | None = None,
    ):
        self.wsp_root = Path(wsp_root)
        self._model_roots_fn = model_roots_fn
        self.patch_dir = Path(patch_dir) if patch_dir is not None else DEFAULT_PATCHES_ROOT
        self.model = None
        self.tokenizer = None
        self.model_path: Path | None = None
        self.model_name: str | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16
        self.layers_prefix: str = ""
        self.layers = None
        self.final_norm = None
        self.lm_head = None
        self.tied_lm_head: bool = False
        self.embed_param_name: str | None = None
        self.undo_stack: list[UndoEntry] = []
        self.forward_passes: int = 0
        self.loaded_at: float | None = None
        self._baseline_neutral_logits: dict[str, torch.Tensor] = {}
        self._baseline_eval_cache: dict[tuple[str, int, float], dict] = {}
        self._orig_store: dict[str, tuple[torch.Tensor | None, torch.Tensor]] = {}
        self._shape_signature: dict[str, Any] | None = None
        self._last_concept_map: dict[str, Any] | None = None
        self._universal_mlp_means: dict[int, torch.Tensor] = {}
        self._cached_status: dict = {"loaded": False, "model_name": None, "device": str(self.device)}

    def _model_roots(self) -> list[Path]:
        if self._model_roots_fn is not None:
            return self._model_roots_fn()
        return [self.wsp_root]

    def list_available_models(self) -> list[dict]:
        out: list[dict] = []
        seen_paths: set[str] = set()
        seen_names: set[str] = set()

        def _inspect_candidate(d: Path) -> None:
            if not d.is_dir() or d.name.startswith("_") or d.name.startswith("."):
                return
            if not (d / "config.json").is_file():
                return
            st_files = list(d.glob("*.safetensors"))
            if not st_files:
                return
            key = str(d.resolve()).lower()
            if key in seen_paths:
                return
            seen_paths.add(key)
            display_name = d.name
            if display_name.lower() in seen_names:
                display_name = f"{d.parent.name}/{d.name}"
            seen_names.add(display_name.lower())
            sz = sum(p.stat().st_size for p in d.rglob("*") if p.is_file() and ".cache" not in p.parts)
            out.append({
                "name": display_name,
                "path": str(d),
                "size_gb": round(sz / 1e9, 2),
                "safetensors_count": len(st_files),
                "loaded": bool(self.model_path and str(self.model_path.resolve()).lower() == key),
            })

        for root in self._model_roots():
            if not root.exists():
                continue
            if (root / "config.json").is_file() and list(root.glob("*.safetensors")):
                _inspect_candidate(root)
                continue
            for child in sorted(p for p in root.iterdir() if p.is_dir()):
                _inspect_candidate(child)

        out.sort(key=lambda m: (m["size_gb"], m["name"].lower()))
        return out

    def _text_config(self):
        cfg = getattr(self.model, "config", None)
        return getattr(cfg, "text_config", cfg)

    def _resolve_structure(self):
        assert self.model is not None
        prefix, layers = _find_attr_chain(
            self.model,
            [
                "model.layers",
                "model.language_model.layers",
                "language_model.model.layers",
                "model.decoder.layers",
                "transformer.h",
                "gpt_neox.layers",
            ],
        )
        if layers is None:
            raise RuntimeError(f"Could not locate decoder layers on {type(self.model).__name__}")
        self.layers_prefix = prefix
        self.layers = layers

        _, norm = _find_attr_chain(
            self.model,
            [
                "model.norm",
                "model.language_model.norm",
                "language_model.model.norm",
                "model.decoder.final_layer_norm",
                "model.embedding_norm",
                "transformer.ln_f",
                "gpt_neox.final_layer_norm",
            ],
        )
        self.final_norm = norm

        lm_head = self.model.get_output_embeddings()
        if lm_head is None:
            _, lm_head = _find_attr_chain(self.model, ["lm_head", "language_model.lm_head", "embed_out"])
        self.lm_head = lm_head

        in_emb = self.model.get_input_embeddings()
        self.tied_lm_head = (
            in_emb is not None
            and lm_head is not None
            and hasattr(in_emb, "weight")
            and hasattr(lm_head, "weight")
            and in_emb.weight.data_ptr() == lm_head.weight.data_ptr()
        )
        self.embed_param_name = None
        if in_emb is not None and hasattr(in_emb, "weight"):
            for n, p in self.model.named_parameters():
                if p.data_ptr() == in_emb.weight.data_ptr():
                    self.embed_param_name = n
                    break

    def _get_layer_submodules(self, layer_idx: int) -> dict[str, Any]:
        layer = self.layers[layer_idx]
        mlp_down_path, down_proj = _find_attr_chain(
            layer,
            [
                "mlp.down_proj",
                "feed_forward.w2",
                "feed_forward.down_proj",
                "feed_forward.out_proj",
                "mlp.dense_4h_to_h",
                "mlp.c_proj",
                "ff_out",
                "fc2",
            ],
        )
        mixer_kind = "unknown"
        mixer_out_path, mixer_out = _find_attr_chain(
            layer,
            [
                "self_attn.o_proj",
                "self_attn.out_proj",
                "self_attention.dense",
                "attention.dense",
                "attn.o_proj",
                "attn.c_proj",
                "attn_out",
            ],
        )
        mixer_mod_path, mixer_mod = _find_attr_chain(layer, ["self_attn", "self_attention", "attention", "attn"])
        if mixer_out is not None:
            mixer_kind = "attn"
        else:
            mixer_out_path, mixer_out = _find_attr_chain(layer, ["linear_attn.out_proj"])
            mixer_mod_path, mixer_mod = _find_attr_chain(layer, ["linear_attn"])
            if mixer_out is not None:
                mixer_kind = "linear_attn"
            else:
                mixer_out_path, mixer_out = _find_attr_chain(layer, ["conv.out_proj"])
                mixer_mod_path, mixer_mod = _find_attr_chain(layer, ["conv"])
                if mixer_out is not None:
                    mixer_kind = "conv"

        mlp_mod_path, mlp_mod = _find_attr_chain(layer, ["mlp", "feed_forward"])
        pli_mod = None
        pli_param = None
        if getattr(layer, "hidden_size_per_layer_input", 0):
            _, pli_mod = _find_attr_chain(layer, ["post_per_layer_input_norm", "per_layer_projection"])
            pli_proj_path, _ = _find_attr_chain(layer, ["per_layer_projection"])
            if pli_proj_path:
                pli_param = f"{self.layers_prefix}.{layer_idx}.{pli_proj_path}.weight"
        return {
            "layer": layer,
            "mlp_mod": mlp_mod,
            "mlp_mod_path": mlp_mod_path,
            "down_proj": down_proj,
            "down_proj_param": f"{self.layers_prefix}.{layer_idx}.{mlp_down_path}.weight" if mlp_down_path else None,
            "mixer_kind": mixer_kind,
            "mixer_mod": mixer_mod,
            "mixer_mod_path": mixer_mod_path,
            "mixer_out": mixer_out,
            "mixer_out_param": f"{self.layers_prefix}.{layer_idx}.{mixer_out_path}.weight" if mixer_out_path else None,
            "pli_mod": pli_mod,
            "pli_param": pli_param,
        }

    def _head_counts_for_layer(self, layer_idx: int) -> tuple[int, int]:
        """Returns (num_q_heads, num_kv_heads) respecting heterogeneous per-layer configs (Gemma 4, GQA, DeltaNet)."""
        sub = self._get_layer_submodules(layer_idx)
        if sub["mixer_kind"] == "conv":
            return 0, 0
        cfg = self._text_config()
        if sub["mixer_kind"] == "linear_attn":
            n_v = int(getattr(cfg, "linear_num_value_heads", 0) or getattr(sub["mixer_mod"], "num_v_heads", 0) or 0)
            n_k = int(getattr(cfg, "linear_num_key_heads", n_v) or n_v)
            return n_v, n_k

        attn = sub["mixer_mod"]
        n_q = int(
            getattr(attn, "num_heads", 0)
            or getattr(attn, "num_attention_heads", 0)
            or getattr(cfg, "num_attention_heads", 0)
            or getattr(cfg, "n_head", 0)
            or 1
        )
        # Check per-layer config / layer-specific num_key_value_groups (handles Gemma 4 sliding vs global layers!)
        n_kv = 0
        if attn is not None and getattr(attn, "num_key_value_heads", 0):
            n_kv = int(getattr(attn, "num_key_value_heads"))
        elif attn is not None and getattr(attn, "num_key_value_groups", 0):
            groups = int(getattr(attn, "num_key_value_groups"))
            if groups > 0 and n_q % groups == 0:
                n_kv = n_q // groups
        if n_kv <= 0:
            per_layer = getattr(cfg, "per_layer_config", None)
            if isinstance(per_layer, (list, tuple)) and layer_idx < len(per_layer):
                plc = per_layer[layer_idx]
                val = plc.get("num_key_value_heads") if isinstance(plc, dict) else getattr(plc, "num_key_value_heads", None)
                if val:
                    n_kv = int(val)
        if n_kv <= 0:
            # Gemma 4 global_num_key_value_heads check
            layer_types = getattr(cfg, "layer_types", None)
            if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types) and layer_types[layer_idx] == "full_attention":
                gkv = getattr(cfg, "num_global_key_value_heads", None) or getattr(cfg, "global_num_key_value_heads", None)
                if gkv:
                    n_kv = int(gkv)
        if n_kv <= 0:
            n_kv = int(getattr(cfg, "num_key_value_heads", 0) or n_q)
        return n_q, n_kv

    def _apply_final_softcap(self, logits: torch.Tensor) -> torch.Tensor:
        cfg = self._text_config()
        cap = getattr(cfg, "final_logit_softcapping", None)
        if cap is not None and float(cap) > 0:
            cap_f = float(cap)
            return torch.tanh(logits / cap_f) * cap_f
        return logits

    def _compute_weight_morphology(self) -> dict[str, Any]:
        """
        Sample real weight matrices across all layers to produce a deterministic,
        weight-derived 3D sphere-cloud morphology signature (spherical harmonic lobes + shell radii).
        Models with similar weights (e.g. same family / fine-tunes) naturally produce similar organic 3D shapes;
        different architectures produce distinct 3D silhouettes. Runs in <0.1s on load.
        """
        if self.model is None or not self.layers:
            return {"harmonics": [0.18, 0.14, 0.12, 0.1], "twist": 0.4, "shells": []}
        params = dict(self.model.named_parameters())
        l2s: list[float] = []
        raw_moments: list[tuple[float, float, float, float]] = []
        with torch.no_grad():
            for idx in range(len(self.layers)):
                sub = self._get_layer_submodules(idx)
                pname = sub.get("down_proj_param") or sub.get("mixer_out_param")
                if not pname or pname not in params or params[pname].ndim != 2:
                    l2s.append(1.0)
                    raw_moments.append((0.0, 0.0, 0.0, 0.0))
                    continue
                w = params[pname].detach().float().cpu()
                w = torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
                l2 = float(w.norm().item()) / math.sqrt(max(1, w.numel()))
                l2s.append(l2)
                prof = w.abs().mean(dim=-1)
                p_mean = float(prof.mean().item())
                p_std = float(prof.std(correction=0).item()) + 1e-8
                z = (prof - p_mean) / p_std
                theta = torch.linspace(0.0, 2.0 * math.pi, steps=z.numel())
                m1 = float(torch.mean(z * torch.cos(2.0 * theta)).item())
                m2 = float(torch.mean(z * torch.sin(3.0 * theta)).item())
                m3 = float(torch.mean(z * torch.cos(4.0 * theta)).item())
                # Signed column skew distinguishes weight families even further
                col_s = w.mean(dim=0)
                phi = torch.linspace(0.0, 2.0 * math.pi, steps=col_s.numel())
                m4 = float(torch.mean(col_s * torch.sin(2.0 * phi)).item()) / (float(col_s.std(correction=0).item()) + 1e-8)
                raw_moments.append((m1, m2, m3, m4))

        mean_l2 = (sum(l2s) / len(l2s)) if l2s else 1.0
        shells = []
        for idx, (l2, (m1, m2, m3, m4)) in enumerate(zip(l2s, raw_moments)):
            rel = (l2 / (mean_l2 + 1e-8))
            shells.append({
                "layer": idx,
                "r_scale": round(max(0.78, min(1.24, 0.85 + 0.15 * rel)), 4),
                "a": round(max(-0.35, min(0.35, m1 * 1.8)), 4),
                "b": round(max(-0.35, min(0.35, m2 * 1.8)), 4),
                "c": round(max(-0.35, min(0.35, m3 * 1.8)), 4),
                "skew": round(max(-0.35, min(0.35, m4 * 1.4)), 4),
            })

        def _avg(k: int) -> float:
            vals = [m[k] for m in raw_moments]
            return round(max(-0.42, min(0.42, (sum(vals) / max(1, len(vals))) * 3.2)), 4)

        # Blend global harmonic fingerprint (family-consistent, weight-derived!)
        h1, h2, h3, h4 = _avg(0), _avg(1), _avg(2), _avg(3)
        # Ensure non-zero sculptural presence even on ultra-uniform models
        n_layers = len(self.layers)
        lobe_freq = 2 + (n_layers % 4)
        twist = round(0.35 + (abs(h1) + abs(h4)) * 2.2, 4)
        return {
            "harmonics": [h1, h2, h3, h4],
            "lobe_freq": lobe_freq,
            "twist": twist,
            "shells": shells,
        }

    def _refresh_cached_status(self, load_seconds: float | None = None) -> dict:
        if self.model is None:
            self._cached_status = {"loaded": False, "model_name": None, "device": str(self.device)}
            return dict(self._cached_status)
        total_params = sum(p.numel() for p in self.model.parameters())
        approx_ram_gb = sum(p.numel() * p.element_size() for p in self.model.parameters()) / 1e9
        changed_params = self._count_changed_params()
        layer_kinds = [self._get_layer_submodules(i)["mixer_kind"] for i in range(len(self.layers))]
        res = {
            "loaded": True,
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "architecture": type(self.model).__name__,
            "device": str(self.device),
            "dtype": str(self.dtype).replace("torch.", ""),
            "num_layers": len(self.layers),
            "layer_mixer_summary": {k: layer_kinds.count(k) for k in sorted(set(layer_kinds))},
            "tied_lm_head": self.tied_lm_head,
            "total_params": total_params,
            "approx_weight_gb": round(approx_ram_gb, 3),
            "patched": len(self.undo_stack) > 0,
            "undo_depth": len(self.undo_stack),
            "undo_labels": [u.label for u in self.undo_stack[-10:]],
            "undo_checkpoints": [{"step": i + 1, "label": u.label} for i, u in enumerate(self.undo_stack)],
            "changed_params": changed_params,
            "changed_pct": round((changed_params / total_params * 100.0) if total_params else 0.0, 6),
            "forward_passes": self.forward_passes,
            "shape_signature": self._shape_signature,
        }
        if load_seconds is not None:
            res["load_seconds"] = load_seconds
        self._cached_status = res
        return dict(res)

    def _unload_current(self):
        """Release ALL strong references to the loaded model so RAM is freed before loading the next."""
        self.model = None
        self.tokenizer = None
        self.layers = None
        self.final_norm = None
        self.lm_head = None
        self.layers_prefix = ""
        self.model_path = None
        self.model_name = None
        self.embed_param_name = None
        self.tied_lm_head = False
        self.loaded_at = None
        self.forward_passes = 0
        self._shape_signature = None
        self._last_concept_map = None
        self._universal_mlp_means.clear()
        self.undo_stack.clear()
        self._orig_store.clear()
        self._baseline_neutral_logits.clear()
        self._baseline_eval_cache.clear()
        self._cached_status = {"loaded": False, "model_name": None, "device": str(self.device)}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(
        self,
        model_name_or_path: str,
        dtype: str = "bfloat16",
        device: str = "auto",
        progress_cb: Callable[[str, int, int, str], None] | None = None,
    ) -> dict:
        if not model_name_or_path or not str(model_name_or_path).strip():
            raise ValueError("Model name or path must be non-empty.")
        raw = str(model_name_or_path).strip()
        candidate = Path(raw)
        resolved_display_name: str | None = None
        available = self.list_available_models()
        if candidate.is_dir() and (candidate / "config.json").is_file():
            c_key = str(candidate.resolve()).lower()
            for m in available:
                if str(Path(m["path"]).resolve()).lower() == c_key:
                    resolved_display_name = m["name"]
                    break
        else:
            found = None
            for m in available:
                if m["name"].lower() == raw.lower() or Path(m["path"]).name.lower() == raw.lower():
                    found = Path(m["path"])
                    resolved_display_name = m["name"]
                    break
            if found is None:
                for root in self._model_roots():
                    p = root / raw
                    if p.is_dir() and (p / "config.json").is_file():
                        found = p
                        break
            if found is not None:
                candidate = found
        if not candidate.is_dir() or not (candidate / "config.json").is_file():
            raise FileNotFoundError(f"Valid Hugging Face model directory (with config.json) not found: {model_name_or_path}")

        dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype '{dtype}'. Use bfloat16, float16, or float32.")
        target_device = resolve_torch_device(device)

        if self.model is not None or self.layers is not None:
            self._unload_current()

        self.device = target_device
        self.dtype = dtype_map[dtype]
        t0 = time.time()
        try:
            if progress_cb:
                progress_cb("load", 1, 4, f"Loading tokenizer for {candidate.name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(str(candidate), local_files_only=True)
            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

            if progress_cb:
                progress_cb("load", 2, 4, f"Loading safetensors weights ({dtype} on {target_device})...")
            self.model = AutoModelForCausalLM.from_pretrained(
                str(candidate),
                dtype=self.dtype,
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
            self.model.to(self.device)
            self.model.eval()

            if progress_cb:
                progress_cb("load", 3, 4, "Mapping architecture & sculpting 3D orb...")
            self.model_path = candidate
            self.model_name = resolved_display_name or candidate.name
            self.loaded_at = time.time()
            self.forward_passes = 0
            self._resolve_structure()
            self._shape_signature = self._compute_weight_morphology()
            if progress_cb:
                progress_cb("load", 4, 4, "Capturing baseline health probes...")
            self._baseline_neutral_logits = self._compute_next_token_logits(DEFAULT_NEUTRAL_PROMPTS)
        except Exception:
            self._unload_current()
            raise

        elapsed = round(time.time() - t0, 2)
        return self._refresh_cached_status(load_seconds=elapsed)

    def _require_loaded(self):
        if self.model is None or self.tokenizer is None:
            raise SessionStateError("No model loaded. Call /load first.")

    def _tokenize_non_empty(self, prompt: str, add_special_tokens: bool = True) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=add_special_tokens)
        if enc["input_ids"].shape[1] == 0:
            raise ValueError("Prompt tokenized to 0 tokens; provide a non-empty prompt.")
        return enc.to(self.device)

    def _rebuild_orig_store(self):
        """
        Pure vectorized PyTorch baseline reconstruction from undo_stack.
        Uses dense tensor when any full-tensor backup exists, otherwise vectorized sorted-unique sparse arrays.
        """
        self._orig_store.clear()
        if not self.undo_stack or self.model is None:
            return
        params = dict(self.model.named_parameters())
        grouped: dict[str, list[SliceBackup]] = {}
        for entry in self.undo_stack:
            for b in entry.backups:
                grouped.setdefault(b.param_name, []).append(b)

        for pname, blist in grouped.items():
            if pname not in params:
                continue
            p = params[pname]
            if blist[0].flat_indices is None:
                self._orig_store[pname] = (None, blist[0].orig_values)
                continue

            dense_pos = next((i for i, b in enumerate(blist) if b.flat_indices is None), None)
            if dense_pos is not None:
                base = blist[dense_pos].orig_values.clone().view(-1)
                for b in reversed(blist[:dense_pos]):
                    base[b.flat_indices] = b.orig_values
                self._orig_store[pname] = (None, base.view_as(p))
                continue

            all_idx = torch.cat([b.flat_indices for b in blist], dim=0)
            all_val = torch.cat([b.orig_values for b in blist], dim=0)
            # Always deduplicate stably (oldest value wins per index) even for a single backup
            order = torch.argsort(all_idx, stable=True)
            s_idx = all_idx[order]
            s_val = all_val[order]
            keep = torch.ones(s_idx.numel(), dtype=torch.bool)
            if s_idx.numel() > 1:
                keep[1:] = s_idx[1:] != s_idx[:-1]
            self._orig_store[pname] = (s_idx[keep], s_val[keep])

    def _count_changed_params(self) -> int:
        if not self._orig_store or self.model is None:
            return 0
        params = dict(self.model.named_parameters())
        total = 0
        with torch.no_grad():
            for pname, (idx_t, orig_vals) in self._orig_store.items():
                if pname not in params:
                    continue
                p = params[pname].detach()
                if idx_t is None:
                    curr = p.cpu()
                    changed = (curr != orig_vals) | (torch.isnan(curr) != torch.isnan(orig_vals))
                    total += int(changed.sum().item())
                else:
                    curr = p.view(-1)[idx_t.to(p.device)].cpu()
                    changed = (curr != orig_vals) | (torch.isnan(curr) != torch.isnan(orig_vals))
                    total += int(changed.sum().item())
        return total

    def status(self, cached: bool = False) -> dict:
        if cached:
            out = dict(self._cached_status)
            out["forward_passes"] = self.forward_passes
            return out
        return self._refresh_cached_status()

    def _compute_next_token_logits(self, prompts: list[str]) -> dict[str, torch.Tensor]:
        out = {}
        with torch.no_grad():
            for p in prompts:
                enc = self._tokenize_non_empty(p)
                logits = self.model(**enc).logits[0, -1, :].detach().float().cpu()
                self.forward_passes += 1
                out[p] = logits
        return out

    def compute_baseline_kl(self) -> dict:
        self._require_loaded()
        if not self._baseline_neutral_logits:
            return {"mean_kl": 0.0, "max_kl": 0.0, "nan_detected": False, "per_prompt": {}}
        if not self.undo_stack:
            return {"mean_kl": 0.0, "max_kl": 0.0, "nan_detected": False, "per_prompt": {p: 0.0 for p in self._baseline_neutral_logits}}
        curr_logits = self._compute_next_token_logits(list(self._baseline_neutral_logits.keys()))
        per = {}
        nan_detected = False
        finite_vals = []
        for p, base_l in self._baseline_neutral_logits.items():
            cur = curr_logits[p]
            if not torch.isfinite(cur).all():
                nan_detected = True
                per[p] = None
                continue
            p_base = F.softmax(base_l, dim=-1)
            log_p_base = F.log_softmax(base_l, dim=-1)
            log_p_curr = F.log_softmax(cur, dim=-1)
            kl = float(torch.sum(p_base * (log_p_base - log_p_curr)).clamp(min=0.0).item())
            if not math.isfinite(kl):
                nan_detected = True
                per[p] = None
            else:
                r = round(kl, 6)
                per[p] = r
                finite_vals.append(r)
        return {
            "mean_kl": round(sum(finite_vals) / len(finite_vals), 6) if (finite_vals and not nan_detected) else None,
            "max_kl": round(max(finite_vals), 6) if (finite_vals and not nan_detected) else None,
            "nan_detected": nan_detected,
            "per_prompt": per,
        }

    # ==================== VIEW 1: NEURON & MIXER FIRING MAP ====================

    def _capture_layer_activations(
        self, prompt: str, with_hidden: bool = False, return_logits: bool = False
    ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], list[str], Any]:
        enc = self._tokenize_non_empty(prompt)
        tokens = [self.tokenizer.decode([tid]) for tid in enc["input_ids"][0].tolist()]
        mlp_acts: dict[int, torch.Tensor] = {}
        mixer_acts: dict[int, torch.Tensor] = {}
        hooks = []

        for idx in range(len(self.layers)):
            sub = self._get_layer_submodules(idx)
            if sub["down_proj"] is not None:
                def _mlp_hook(mod, inp, layer_i=idx):
                    x = inp[0].detach().float().cpu()
                    mlp_acts[layer_i] = x[0, -1, :].clone()
                hooks.append(sub["down_proj"].register_forward_pre_hook(_mlp_hook))
            if sub["mixer_out"] is not None:
                def _mix_hook(mod, inp, layer_i=idx):
                    x = inp[0].detach().float().cpu()
                    mixer_acts[layer_i] = x[0, -1, :].clone()
                hooks.append(sub["mixer_out"].register_forward_pre_hook(_mix_hook))

        try:
            with torch.no_grad():
                out = self.model(**enc, output_hidden_states=with_hidden)
                self.forward_passes += 1
        finally:
            for h in hooks:
                h.remove()

        extra = out if (with_hidden or return_logits) else None
        return mlp_acts, mixer_acts, tokens, extra

    def _build_lens_from_output(self, prompt: str, tokens: list[str], out: Any, top_k: int, t0: float) -> dict:
        hidden_states = out.hidden_states
        last_idx = len(hidden_states) - 1
        rows = []
        with torch.no_grad():
            for i, hs in enumerate(hidden_states):
                if i == last_idx:
                    logits = out.logits[0, -1, :].float()
                else:
                    h_last = hs[0, -1, :]
                    h_norm = self.final_norm(h_last.unsqueeze(0)).squeeze(0) if self.final_norm is not None else h_last
                    logits = self._apply_final_softcap(self.lm_head(h_norm).float())

                if not torch.isfinite(logits).all():
                    rows.append({"stage": "embed" if i == 0 else f"L{i-1:02d}", "layer_idx": i - 1, "entropy": None, "nan_detected": True, "top": []})
                    continue
                probs = F.softmax(logits, dim=-1)
                entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
                top_p, top_i = torch.topk(probs, k=top_k)
                preds = [
                    {"token": repr(self.tokenizer.decode([int(tid)])), "prob": _safe_float(float(pr), 4)}
                    for pr, tid in zip(top_p.tolist(), top_i.tolist())
                ]
                rows.append({
                    "stage": "embed" if i == 0 else f"L{i-1:02d}",
                    "layer_idx": i - 1,
                    "entropy": _safe_float(entropy, 3),
                    "nan_detected": False,
                    "top": preds,
                })
        return {"prompt": prompt, "tokens": tokens, "elapsed_s": round(time.time() - t0, 3), "trajectory": rows}

    def quick_scan(self, prompt_a: str, prompt_b: str | None = None, top_k: int = 12, lens_top_k: int = 4) -> dict:
        """
        Ultra-fast 1-pass scan for the 3D UI: skips 24 redundant intermediate lm_head matmuls
        and reads the exact final-layer next-word distribution straight from out.logits (~5-10x faster on CPU!).
        """
        self._require_loaded()
        if top_k < 1 or lens_top_k < 1:
            raise ValueError("top_k and lens_top_k must be >= 1.")
        t0 = time.time()
        mlp_a, mix_a, toks_a, out_a = self._capture_layer_activations(prompt_a, with_hidden=False, return_logits=True)
        if prompt_b:
            mlp_b, mix_b, toks_b, _ = self._capture_layer_activations(prompt_b, with_hidden=False, return_logits=False)
        else:
            mlp_b, mix_b, toks_b = {}, {}, []

        logits = out_a.logits[0, -1, :].float()
        last_layer = len(self.layers) - 1
        if not torch.isfinite(logits).all():
            final_row = {"stage": f"L{last_layer:02d}", "layer_idx": last_layer, "entropy": None, "nan_detected": True, "top": []}
        else:
            probs = F.softmax(logits, dim=-1)
            entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
            top_p, top_i = torch.topk(probs, k=lens_top_k)
            preds = [
                {"token": repr(self.tokenizer.decode([int(tid)])), "prob": _safe_float(float(pr), 4)}
                for pr, tid in zip(top_p.tolist(), top_i.tolist())
            ]
            final_row = {"stage": f"L{last_layer:02d}", "layer_idx": last_layer, "entropy": _safe_float(entropy, 3), "nan_detected": False, "top": preds}

        lens_res = {"prompt": prompt_a, "tokens": toks_a, "elapsed_s": round(time.time() - t0, 3), "trajectory": [final_row]}
        neurons_res = self._assemble_neuron_map(prompt_a, prompt_b, toks_a, toks_b, mlp_a, mix_a, mlp_b, mix_b, top_k, t0)
        return {"neurons": neurons_res, "lens": lens_res, "elapsed_s": round(time.time() - t0, 3)}

    def neuron_map(self, prompt_a: str, prompt_b: str | None = None, top_k: int = 10) -> dict:
        self._require_loaded()
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        t0 = time.time()
        mlp_a, mix_a, toks_a, _ = self._capture_layer_activations(prompt_a, with_hidden=False)
        if prompt_b:
            mlp_b, mix_b, toks_b, _ = self._capture_layer_activations(prompt_b, with_hidden=False)
        else:
            mlp_b, mix_b, toks_b = {}, {}, []
        return self._assemble_neuron_map(prompt_a, prompt_b, toks_a, toks_b, mlp_a, mix_a, mlp_b, mix_b, top_k, t0)

    def _assemble_neuron_map(
        self, prompt_a: str, prompt_b: str | None, toks_a: list[str], toks_b: list[str],
        mlp_a: dict[int, torch.Tensor], mix_a: dict[int, torch.Tensor],
        mlp_b: dict[int, torch.Tensor], mix_b: dict[int, torch.Tensor],
        top_k: int, t0: float,
    ) -> dict:

        layers_summary = []
        mlp_features = []
        mixer_features = []

        for idx in range(len(self.layers)):
            sub = self._get_layer_submodules(idx)
            vec_a = mlp_a.get(idx)
            if vec_a is None:
                continue
            finite_a = torch.isfinite(vec_a)
            abs_a = torch.nan_to_num(vec_a, nan=0.0, posinf=0.0, neginf=0.0).abs()
            n_tot = vec_a.numel()
            active_pct = float((abs_a > 1e-2).float().mean().item() * 100.0)
            dead_pct = float((abs_a <= 1e-4).float().mean().item() * 100.0)

            bins_a, peak_idx_a, peak_val_a = _bin_vector_peaks(vec_a, n_bins=144)
            entry = {
                "layer": idx,
                "mixer_kind": sub["mixer_kind"],
                "mlp_param": sub["down_proj_param"],
                "mixer_param": sub["mixer_out_param"],
                "pli_param": sub.get("pli_param"),
                "edited": bool(
                    (sub["down_proj_param"] and sub["down_proj_param"] in self._orig_store)
                    or (sub["mixer_out_param"] and sub["mixer_out_param"] in self._orig_store)
                    or (sub.get("pli_param") and sub["pli_param"] in self._orig_store)
                ),
                "mlp_neurons": n_tot,
                "nan_detected": not bool(finite_a.all().item()),
                "active_pct": round(active_pct, 2),
                "dead_pct": round(dead_pct, 2),
                "mean_abs": _safe_float(float(abs_a.mean().item()), 5),
                "max_abs": _safe_float(float(abs_a.max().item()), 4),
                "halftone": _to_halftone(abs_a.tolist(), width=48),
                "bins": bins_a,
                "bin_peak_indices": peak_idx_a,
                "bin_peak_vals": peak_val_a,
            }

            if prompt_b and idx in mlp_b:
                diff = vec_a - mlp_b[idx]
                diff_clean = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
                mean_d = float(diff_clean.mean().item())
                std_d = float(diff_clean.std().item()) + 1e-8
                z = (diff_clean - mean_d) / std_d
                diff_bins, diff_peak_idx, diff_peak_z = _bin_vector_peaks(z, n_bins=144)
                entry["diff_l2"] = _safe_float(float(diff.norm().item()), 4)
                entry["diff_halftone"] = _to_halftone(diff_clean.abs().tolist(), width=48)
                entry["diff_bins"] = diff_bins
                entry["diff_bin_peak_indices"] = diff_peak_idx
                entry["diff_bin_peak_z"] = diff_peak_z
                top_vals, top_idxs = torch.topk(z.abs(), k=min(5, n_tot))
                for _, di in zip(top_vals.tolist(), top_idxs.tolist()):
                    mlp_features.append({
                        "layer": idx,
                        "kind": "mlp_neuron",
                        "param": sub["down_proj_param"],
                        "index": int(di),
                        "target": f"L{idx:02d}.n{int(di):04d}",
                        "delta": _safe_float(float(diff[di].item()), 4),
                        "z_score": _safe_float(float(z[di].item()), 2),
                        "val_a": _safe_float(float(vec_a[di].item()), 4),
                        "val_b": _safe_float(float(mlp_b[idx][di].item()), 4),
                    })

                if idx in mix_a and idx in mix_b:
                    adiff = mix_a[idx] - mix_b[idx]
                    n_q, _ = self._head_counts_for_layer(idx)
                    if sub["mixer_kind"] in ("attn", "linear_attn") and n_q > 1 and adiff.numel() % n_q == 0:
                        hdim = adiff.numel() // n_q
                        # RMS per head (divides by sqrt(head_dim)) so 512-dim global heads don't unfairly dominate 256-dim sliding heads
                        head_rms = adiff.view(n_q, hdim).norm(dim=-1) / math.sqrt(hdim)
                        head_rms_clean = torch.nan_to_num(head_rms, nan=0.0, posinf=0.0, neginf=0.0)
                        rel_share = head_rms / (head_rms.sum() + 1e-8)
                        h_mean = float(head_rms_clean.mean().item())
                        h_std = float(head_rms_clean.std().item()) + 1e-8
                        top_h_vals, top_h_idxs = torch.topk(head_rms_clean, k=min(2, n_q))
                        kind_tag = "attn_head" if sub["mixer_kind"] == "attn" else "lin_attn_head"
                        prefix_char = "h" if sub["mixer_kind"] == "attn" else "lh"
                        for _, hi in zip(top_h_vals.tolist(), top_h_idxs.tolist()):
                            raw_hv = float(head_rms[hi].item())
                            mixer_features.append({
                                "layer": idx,
                                "kind": kind_tag,
                                "param": sub["mixer_out_param"],
                                "index": int(hi),
                                "target": f"L{idx:02d}.{prefix_char}{int(hi):02d}",
                                "delta": _safe_float(raw_hv, 4),
                                "share_pct": _safe_float(float(rel_share[hi].item()) * 100.0, 1),
                                "z_score": _safe_float((raw_hv - h_mean) / h_std, 2),
                            })
                    elif sub["mixer_kind"] == "conv":
                        adiff_clean = torch.nan_to_num(adiff, nan=0.0, posinf=0.0, neginf=0.0)
                        c_mean = float(adiff_clean.mean().item())
                        c_std = float(adiff_clean.std().item()) + 1e-8
                        cz = (adiff_clean - c_mean) / c_std
                        ci = int(torch.argmax(cz.abs()).item())
                        mixer_features.append({
                            "layer": idx,
                            "kind": "conv_channel",
                            "param": sub["mixer_out_param"],
                            "index": ci,
                            "target": f"L{idx:02d}.c{ci:04d}",
                            "delta": _safe_float(float(adiff[ci].item()), 4),
                            "share_pct": None,
                            "z_score": _safe_float(float(cz[ci].item()), 2),
                        })
            else:
                vec_clean = torch.nan_to_num(vec_a, nan=0.0, posinf=0.0, neginf=0.0)
                mean_a = float(vec_clean.mean().item())
                std_a = float(vec_clean.std().item()) + 1e-8
                za = (vec_clean - mean_a) / std_a
                top_vals, top_idxs = torch.topk(za.abs(), k=min(3, n_tot))
                for _, di in zip(top_vals.tolist(), top_idxs.tolist()):
                    mlp_features.append({
                        "layer": idx,
                        "kind": "mlp_neuron",
                        "param": sub["down_proj_param"],
                        "index": int(di),
                        "target": f"L{idx:02d}.n{int(di):04d}",
                        "delta": _safe_float(float(vec_a[di].item()), 4),
                        "z_score": _safe_float(float(za[di].item()), 2),
                        "val_a": _safe_float(float(vec_a[di].item()), 4),
                        "val_b": None,
                    })

            layers_summary.append(entry)

        # Cross-layer relative strength so quiet/noise layers don't glow identically bright to strong layers
        if layers_summary:
            if prompt_b:
                raw_strengths = [float(L.get("diff_l2") or 0.0) for L in layers_summary]
            else:
                raw_strengths = [float(L.get("max_abs") or 0.0) for L in layers_summary]
            max_str = max(raw_strengths) if raw_strengths else 0.0
            for L, s in zip(layers_summary, raw_strengths):
                L["layer_strength"] = round(s / max_str, 4) if max_str > 1e-12 else 0.0

        mlp_features.sort(key=lambda r: abs(r["z_score"] or 0.0), reverse=True)
        # Keep attention/linear_attn heads (RMS in residual units) separate from single-channel conv scalars
        # so hybrid architectures (LFM 2.5) never drown causal attention heads behind raw conv scalars!
        head_feats = [f for f in mixer_features if f["kind"] in ("attn_head", "lin_attn_head")]
        conv_feats = [f for f in mixer_features if f["kind"] == "conv_channel"]
        head_feats.sort(key=lambda r: abs(r["delta"] or 0.0), reverse=True)
        conv_feats.sort(key=lambda r: abs(r["z_score"] or 0.0), reverse=True)
        mix_limit = max(4, top_k // 2)
        if head_feats and conv_feats:
            n_h = min(len(head_feats), max(2, (mix_limit + 1) // 2))
            n_c = min(len(conv_feats), mix_limit - n_h)
            top_mix = head_feats[:n_h] + conv_feats[:n_c]
        else:
            top_mix = (head_feats or conv_feats)[:mix_limit]

        top_mlp = mlp_features[:top_k]
        combined = top_mlp[: max(4, top_k - len(top_mix[:4]))] + top_mix[:4]

        return {
            "prompt_a": prompt_a,
            "prompt_b": prompt_b,
            "tokens_a": toks_a,
            "tokens_b": toks_b,
            "mode": "contrastive" if prompt_b else "single",
            "elapsed_s": round(time.time() - t0, 3),
            "layers": layers_summary,
            "top_mlp_neurons": top_mlp,
            "top_mixer_features": top_mix,
            "top_features": combined,
        }

    # ==================== VIEW 2: LOGIT LENS ====================

    def logit_lens(self, prompt: str, top_k: int = 3) -> dict:
        self._require_loaded()
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        t0 = time.time()
        enc = self._tokenize_non_empty(prompt)
        tokens = [self.tokenizer.decode([tid]) for tid in enc["input_ids"][0].tolist()]

        with torch.no_grad():
            out = self.model(**enc, output_hidden_states=True)
            self.forward_passes += 1

        hidden_states = out.hidden_states
        last_idx = len(hidden_states) - 1
        rows = []
        with torch.no_grad():
            for i, hs in enumerate(hidden_states):
                if i == last_idx:
                    logits = out.logits[0, -1, :].float()
                else:
                    h_last = hs[0, -1, :]
                    h_norm = self.final_norm(h_last.unsqueeze(0)).squeeze(0) if self.final_norm is not None else h_last
                    logits = self._apply_final_softcap(self.lm_head(h_norm).float())

                if not torch.isfinite(logits).all():
                    rows.append({"stage": "embed" if i == 0 else f"L{i-1:02d}", "layer_idx": i - 1, "entropy": None, "nan_detected": True, "top": []})
                    continue
                probs = F.softmax(logits, dim=-1)
                entropy = float(-(probs * torch.log(probs.clamp(min=1e-12))).sum().item())
                top_p, top_i = torch.topk(probs, k=top_k)
                preds = [
                    {"token": repr(self.tokenizer.decode([int(tid)])), "prob": _safe_float(float(pr), 4)}
                    for pr, tid in zip(top_p.tolist(), top_i.tolist())
                ]
                rows.append({
                    "stage": "embed" if i == 0 else f"L{i-1:02d}",
                    "layer_idx": i - 1,
                    "entropy": _safe_float(entropy, 3),
                    "nan_detected": False,
                    "top": preds,
                })

        return {"prompt": prompt, "tokens": tokens, "elapsed_s": round(time.time() - t0, 3), "trajectory": rows}

    # ==================== VIEW 3: WEIGHT & SVD INSPECTOR ====================

    def list_layer_params(self, layer_idx: int) -> list[dict]:
        self._require_loaded()
        prefix = f"{self.layers_prefix}.{layer_idx}."
        out = []
        for name, p in self.model.named_parameters():
            if name.startswith(prefix):
                out.append({
                    "name": name,
                    "short": name[len(prefix):],
                    "shape": list(p.shape),
                    "numel": p.numel(),
                    "touched": name in self._orig_store,
                })
        return out

    def weight_inspect(
        self,
        layer_idx: int,
        param_suffix: str = "mlp.down_proj.weight",
        grid_w: int = 48,
        grid_h: int = 8,
        svd_k: int = 16,
    ) -> dict:
        self._require_loaded()
        if grid_w < 1 or grid_h < 1 or svd_k < 1:
            raise ValueError("grid_w, grid_h, and svd_k must be >= 1.")
        if layer_idx < 0 or layer_idx >= len(self.layers):
            raise IndexError(f"layer {layer_idx} out of bounds (valid: 0..{len(self.layers) - 1}).")
        t0 = time.time()
        params = dict(self.model.named_parameters())
        layer_prefix = f"{self.layers_prefix}.{layer_idx}."
        fallback_note = None
        full_name = f"{layer_prefix}{param_suffix}"

        if full_name not in params:
            sub = self._get_layer_submodules(layer_idx)
            if param_suffix in ("mlp.down_proj.weight", "down_proj") and sub["down_proj_param"] in params:
                full_name = sub["down_proj_param"]
                fallback_note = f"Mapped to architecture MLP down-proj: {full_name}"
            else:
                matches = [n for n in params if n.startswith(layer_prefix) and param_suffix in n]
                if not matches:
                    matches = [n for n in params if n.startswith(layer_prefix) and params[n].ndim == 2]
                    if matches:
                        fallback_note = f"'{param_suffix}' not found in L{layer_idx:02d}; showing {matches[0]}"
                if not matches:
                    raise KeyError(f"No matching parameter '{param_suffix}' in layer {layer_idx}")
                full_name = matches[0]

        w_raw = params[full_name].detach().float().cpu()
        nan_detected = not bool(torch.isfinite(w_raw).all().item())
        w_clean = torch.nan_to_num(w_raw, nan=0.0, posinf=0.0, neginf=0.0)
        std = float(w_clean.std(correction=0).item()) if w_clean.numel() > 1 else 0.0
        mean = float(w_clean.mean().item())
        l2 = float(w_clean.norm().item())
        max_abs = float(w_clean.abs().max().item())
        outliers = int((w_clean.abs() > (5.0 * (std + 1e-12))).sum().item())

        dead_rows = 0
        svd_vals: list[float] = []
        matrix_lines: list[str] = []
        diff_lines: list[str] = []
        matrix_grid: list[list[float]] = []
        diff_grid: list[list[float]] = []
        diff_l2: float | None = 0.0
        changed_count = 0
        n_ramp = len(HALFTONE_RAMP) - 1

        if w_clean.ndim == 2:
            row_norms = w_clean.norm(dim=-1)
            dead_rows = int((row_norms < 1e-4).sum().item())
            mat = F.interpolate(w_clean.abs().unsqueeze(0).unsqueeze(0), size=(grid_h, grid_w), mode="area")[0, 0]
            vmax = float(mat.max().item()) + 1e-12
            matrix_grid = [[round(float(v) / vmax, 4) for v in row] for row in mat.tolist()]
            for r in range(grid_h):
                matrix_lines.append("".join(HALFTONE_RAMP[min(n_ramp, int(round((float(mat[r, c].item()) / vmax) * n_ramp)))] for c in range(grid_w)))

            q = min(svd_k, min(w_clean.shape) - 1)
            if q >= 2 and not nan_detected:
                rng_state = torch.random.get_rng_state()
                try:
                    torch.manual_seed(0)
                    _, S, _ = torch.svd_lowrank(w_clean, q=q, niter=2)
                    svd_vals = [_safe_float(float(x), 4) for x in S.tolist()]
                except Exception:
                    svd_vals = []
                finally:
                    torch.random.set_rng_state(rng_state)

        # Track diffs across ALL tensor ranks (1D norms, 2D projections, 3D conv kernels)!
        if full_name in self._orig_store:
            idx_t, orig_vals = self._orig_store[full_name]
            if idx_t is None:
                orig_f = orig_vals.float()
                changed_mask = (w_raw != orig_f) | (torch.isnan(w_raw) != torch.isnan(orig_f))
                changed_count = int(changed_mask.sum().item())
                d_raw = (w_raw - orig_f).abs()
                diff_l2 = _safe_float(float(d_raw.norm().item()), 5)
                if changed_count > 0 and w_raw.ndim == 2:
                    fin_max = float(d_raw[torch.isfinite(d_raw)].max().item()) if torch.isfinite(d_raw).any() else 1.0
                    d_vis = torch.nan_to_num(d_raw, nan=max(fin_max, 1.0), posinf=max(fin_max, 1.0))
                    # adaptive_max_pool2d preserves 1-column surgical edits as crisp glowing streaks!
                    dmat = F.adaptive_max_pool2d(d_vis.unsqueeze(0).unsqueeze(0), output_size=(grid_h, grid_w))[0, 0]
                    dmax = float(dmat.max().item()) + 1e-12
                    diff_grid = [[round(float(v) / dmax, 4) for v in row] for row in dmat.tolist()]
                    for r in range(grid_h):
                        diff_lines.append("".join(HALFTONE_RAMP[min(n_ramp, int(round((float(dmat[r, c].item()) / dmax) * n_ramp)))] for c in range(grid_w)))
            else:
                curr_sel = w_raw.view(-1)[idx_t]
                orig_f = orig_vals.float()
                changed_mask = (curr_sel != orig_f) | (torch.isnan(curr_sel) != torch.isnan(orig_f))
                changed_count = int(changed_mask.sum().item())
                d_raw = (curr_sel - orig_f).abs()
                diff_l2 = _safe_float(float(d_raw.norm().item()), 5)
                if changed_count > 0 and w_raw.ndim == 2:
                    fin_max = float(d_raw[torch.isfinite(d_raw)].max().item()) if torch.isfinite(d_raw).any() else 1.0
                    d_full = torch.zeros(w_raw.numel(), dtype=torch.float32)
                    d_full[idx_t] = torch.nan_to_num(d_raw, nan=max(fin_max, 1.0), posinf=max(fin_max, 1.0))
                    dmat = F.adaptive_max_pool2d(d_full.view_as(w_raw).unsqueeze(0).unsqueeze(0), output_size=(grid_h, grid_w))[0, 0]
                    dmax = float(dmat.max().item()) + 1e-12
                    diff_grid = [[round(float(v) / dmax, 4) for v in row] for row in dmat.tolist()]
                    for r in range(grid_h):
                        diff_lines.append("".join(HALFTONE_RAMP[min(n_ramp, int(round((float(dmat[r, c].item()) / dmax) * n_ramp)))] for c in range(grid_w)))

        return {
            "layer": layer_idx,
            "param_name": full_name,
            "fallback_note": fallback_note,
            "available_params": [p["short"] for p in self.list_layer_params(layer_idx)],
            "shape": list(w_raw.shape),
            "numel": w_raw.numel(),
            "nan_detected": nan_detected,
            "mean": _safe_float(mean, 6),
            "std": _safe_float(std, 6),
            "l2_norm": _safe_float(l2, 4),
            "max_abs": _safe_float(max_abs, 5),
            "outliers_5sigma": outliers,
            "outlier_pct": round(outliers / w_raw.numel() * 100.0, 4),
            "dead_rows": dead_rows,
            "svd_top": svd_vals,
            "svd_spark": _to_braille_spark(svd_vals, width=16),
            "matrix_halftone": matrix_lines,
            "matrix_grid": matrix_grid,
            "patched": full_name in self._orig_store and changed_count > 0,
            "changed_count": changed_count,
            "diff_l2": diff_l2,
            "diff_halftone": diff_lines,
            "diff_grid": diff_grid,
            "elapsed_s": round(time.time() - t0, 3),
        }

    # ==================== VIEW 4: SURGICAL PATCHING & ATOMIC LOSSLESS EXPORT ====================

    def _resolve_param(self, param_name: str) -> tuple[str, torch.nn.Parameter, str | None]:
        params = dict(self.model.named_parameters())
        warn = None
        if param_name == "lm_head.weight" and param_name not in params and self.tied_lm_head and self.embed_param_name:
            warn = f"lm_head.weight is tied to {self.embed_param_name}; editing mutates both input and output embeddings."
            return self.embed_param_name, params[self.embed_param_name], warn
        if param_name in params:
            if self.tied_lm_head and param_name == self.embed_param_name:
                warn = f"{param_name} is tied to lm_head.weight; editing mutates both input and output embeddings."
            return param_name, params[param_name], warn
        if param_name.startswith("L") and "." in param_name:
            head, rest = param_name[1:].split(".", 1)
            if head.isdigit():
                li = int(head)
                full = f"{self.layers_prefix}.{li}.{rest}"
                if full in params:
                    return full, params[full], warn
                # Architecture-aware alias for mlp.down_proj.weight -> feed_forward.w2.weight
                if rest in ("mlp.down_proj.weight", "down_proj"):
                    sub = self._get_layer_submodules(li)
                    if sub["down_proj_param"] in params:
                        return sub["down_proj_param"], params[sub["down_proj_param"]], warn
                matches = [n for n in params if n.startswith(f"{self.layers_prefix}.{li}.") and rest in n]
                if len(matches) == 1:
                    return matches[0], params[matches[0]], warn
                if len(matches) > 1:
                    raise ValueError(f"Ambiguous parameter '{param_name}' matched {matches}; specify the exact name.")
        raise KeyError(f"Parameter not found: {param_name}")

    def _validate_head_projection(self, full_name: str, layer_idx: int) -> tuple[int, str]:
        """Strictly verify full_name is a valid head-sliceable projection. Returns (n_heads, axis 'cols'|'rows')."""
        sub = self._get_layer_submodules(layer_idx)
        parts = full_name.split(".")
        leaf = parts[-2] if len(parts) >= 2 and parts[-1] == "weight" else parts[-1]
        parent = parts[-3] if len(parts) >= 3 and parts[-1] == "weight" else ""

        if parent in ("mlp", "feed_forward", "conv") or leaf in (
            "in_proj_qkv", "qkv_proj", "query_key_value", "gate_up_proj",
            "w1", "w2", "w3", "down_proj", "up_proj", "gate_proj",
            "fc1", "fc2", "ff_out", "dense_h_to_4h", "dense_4h_to_h",
        ):
            raise ValueError(f"head_idx is not valid on '{full_name}' (not a single-head-aligned attention projection).")

        n_q, n_kv = self._head_counts_for_layer(layer_idx)
        if n_q <= 0:
            raise ValueError(f"Layer {layer_idx} ({sub['mixer_kind']}) has no attention heads.")

        if parent == "linear_attn":
            if leaf != "out_proj":
                raise ValueError(f"On linear_attn layers, head_idx is only valid on linear_attn.out_proj.weight (got '{full_name}').")
            return n_q, "cols"

        if leaf in ("o_proj", "out_proj", "c_proj", "dense", "attn_out"):
            return n_q, "cols"
        if leaf == "q_proj":
            return n_q, "rows"
        if leaf in ("k_proj", "v_proj"):
            return n_kv, "rows"
        raise ValueError(f"Unsupported projection '{full_name}' for head_idx slicing.")

    def _flat_indices_for_slice(
        self,
        full_name: str,
        shape: tuple[int, ...],
        rows: list[int] | None,
        cols: list[int] | None,
        head_idx: int | None,
        layer_idx: int | None,
    ) -> torch.Tensor | None:
        """Returns deduplicated sorted 1D int64 indices, or None when targeting the full tensor."""
        if rows is None and cols is None and head_idx is None:
            return None

        if len(shape) == 1:
            n = shape[0]
            if head_idx is not None or cols is not None:
                raise ValueError("Only `rows` slicing is valid on 1D tensors.")
            dedup = list(dict.fromkeys(rows))
            for r in dedup:
                if r < 0 or r >= n:
                    raise IndexError(f"Index {r} out of bounds for 1D tensor of length {n}")
            return torch.tensor(dedup, dtype=torch.long)

        if len(shape) != 2:
            raise ValueError(f"Row/col/head slicing only supported on 2D tensors (got shape {shape})")

        R, C = shape
        if head_idx is not None:
            if rows is not None or cols is not None:
                raise ValueError("Cannot combine head_idx with rows/cols; specify either head_idx OR rows/cols.")
            parts = full_name.split(".")
            parsed_idx = next((int(p) for p in parts if p.isdigit()), None)
            if parsed_idx is None:
                raise ValueError(f"Could not determine layer index from '{full_name}' for head_idx slicing.")
            if layer_idx is not None and layer_idx != parsed_idx:
                raise ValueError(f"layer_idx={layer_idx} does not match parameter '{full_name}' (layer {parsed_idx}).")
            layer_idx = parsed_idx
            n_heads, axis = self._validate_head_projection(full_name, layer_idx)
            if head_idx < 0 or head_idx >= n_heads:
                raise IndexError(f"head_idx={head_idx} out of bounds for {full_name} (valid: 0..{n_heads - 1})")
            if axis == "cols":
                if C % n_heads != 0:
                    raise ValueError(f"Column dim {C} not divisible by {n_heads} heads on {full_name}")
                hdim = C // n_heads
                r_idx = torch.arange(R, dtype=torch.long)
                c_idx = torch.arange(head_idx * hdim, (head_idx + 1) * hdim, dtype=torch.long)
            else:
                if R % n_heads != 0:
                    raise ValueError(f"Row dim {R} not divisible by {n_heads} heads on {full_name}")
                hdim = R // n_heads
                r_idx = torch.arange(head_idx * hdim, (head_idx + 1) * hdim, dtype=torch.long)
                c_idx = torch.arange(C, dtype=torch.long)
            rr, cc = torch.meshgrid(r_idx, c_idx, indexing="ij")
            return (rr * C + cc).reshape(-1)

        if rows is not None:
            dedup_r = list(dict.fromkeys(rows))
            for r in dedup_r:
                if r < 0 or r >= R:
                    raise IndexError(f"Row {r} out of bounds for shape {shape}")
            r_idx = torch.tensor(dedup_r, dtype=torch.long)
        else:
            r_idx = torch.arange(R, dtype=torch.long)

        if cols is not None:
            dedup_c = list(dict.fromkeys(cols))
            for c in dedup_c:
                if c < 0 or c >= C:
                    raise IndexError(f"Col {c} out of bounds for shape {shape}")
            c_idx = torch.tensor(dedup_c, dtype=torch.long)
        else:
            c_idx = torch.arange(C, dtype=torch.long)

        rr, cc = torch.meshgrid(r_idx, c_idx, indexing="ij")
        return (rr * C + cc).reshape(-1)

    def _resolve_project_out_side(self, full_name: str, R: int, C: int, d_len: int, side: str) -> str:
        if side in ("out", "rows"):
            if d_len != R:
                raise ValueError(f"side='out' requires direction len {R} (rows of {full_name}), got {d_len}.")
            return "out"
        if side in ("in", "cols"):
            if d_len != C:
                raise ValueError(f"side='in' requires direction len {C} (cols of {full_name}), got {d_len}.")
            return "in"
        if side != "auto":
            raise ValueError(f"Invalid side '{side}'. Use 'auto', 'out', or 'in'.")
        # Auto mode: check unambiguous dimension first, then projection semantic role for square R==C matrices!
        if d_len == R and d_len != C:
            return "out"
        if d_len == C and d_len != R:
            return "in"
        if d_len == R == C:
            leaf = full_name.split(".")[-2] if full_name.endswith(".weight") else full_name.split(".")[-1]
            if any(k in leaf for k in _INPUT_SIDE_PROJS):
                return "in"
            if any(k in leaf for k in _OUTPUT_SIDE_PROJS):
                return "out"
            raise ValueError(f"Square matrix {full_name} ({R}x{C}) is ambiguous; explicitly specify side='in' or side='out'.")
        raise ValueError(f"Direction len {d_len} matches neither rows ({R}) nor cols ({C}) of {full_name}.")

    def _get_baseline_slice_cpu(self, full_name: str, param: torch.nn.Parameter, flat_idx: torch.Tensor) -> torch.Tensor:
        """Return true unedited original baseline values (1D CPU, param.dtype) for `flat_idx` WITHOUT cloning full dense matrices."""
        entry = self._orig_store.get(full_name)
        if entry is None:
            flat_dev = param.data.view(-1)
            return flat_dev[flat_idx.to(device=flat_dev.device)].detach().cpu().clone()
        idx_t, orig_vals = entry
        if idx_t is None:
            return orig_vals.view(-1)[flat_idx].detach().cpu().clone()
        flat_dev = param.data.view(-1)
        out = flat_dev[flat_idx.to(device=flat_dev.device)].detach().cpu().clone()
        # Vectorized binary search against sorted idx_t (O(k log m), zero full-tensor allocation!)
        if idx_t.numel() > 0:
            pos = torch.searchsorted(idx_t, flat_idx)
            in_b = pos < idx_t.numel()
            safe_pos = pos.clamp(max=idx_t.numel() - 1)
            hit = in_b & (idx_t[safe_pos] == flat_idx)
            if hit.any():
                out[hit] = orig_vals[safe_pos[hit]].to(dtype=out.dtype)
        return out

    def _get_baseline_tensor_cpu(self, full_name: str, param: torch.nn.Parameter) -> torch.Tensor:
        """Return the true unedited original baseline tensor (CPU, param.dtype) for `full_name`."""
        entry = self._orig_store.get(full_name)
        if entry is None:
            return param.data.detach().cpu().clone()
        idx_t, orig_vals = entry
        if idx_t is None:
            return orig_vals.detach().cpu().clone()
        base = param.data.detach().cpu().clone()
        base.view(-1)[idx_t] = orig_vals.to(dtype=base.dtype)
        return base

    def apply_patch(
        self,
        op: str,
        param_name: str,
        factor: float = 1.0,
        delta: float = 0.0,
        vector: list[float] | None = None,
        side: str = "auto",
        rows: list[int] | None = None,
        cols: list[int] | None = None,
        head_idx: int | None = None,
        layer_idx: int | None = None,
        label: str | None = None,
    ) -> dict:
        self._require_loaded()
        if op not in ("scale", "set_scale", "zero", "shift", "project_out", "add_delta"):
            raise ValueError(f"Unsupported op '{op}'. Use scale, set_scale, zero, shift, project_out, or add_delta.")
        if not math.isfinite(factor) or not math.isfinite(delta):
            raise ValueError("factor and delta must be finite numbers (NaN/Inf rejected).")

        full_name, param, warn = self._resolve_param(param_name)

        if op == "project_out":
            if rows is not None or cols is not None or head_idx is not None:
                raise ValueError("project_out operates on a full 2D weight matrix; do not pass rows/cols/head_idx.")
            if param.ndim != 2 or not vector:
                raise ValueError("project_out requires a 2D weight matrix and a non-empty direction `vector`.")
            d = torch.tensor(vector, dtype=torch.float32)
            if not torch.isfinite(d).all():
                raise ValueError("Direction vector contains NaN/Inf.")
            norm = float(d.norm().item())
            if norm < 1e-12:
                raise ValueError("Direction vector has zero norm.")
            d = d / norm
            R, C = param.shape
            resolved_side = self._resolve_project_out_side(full_name, R, C, d.numel(), side)
            with torch.no_grad():
                orig_dense = param.data.detach().cpu().clone()
                w_f = orig_dense.float()
                proj = (torch.outer(d, d @ w_f) if resolved_side == "out" else torch.outer(w_f @ d, d)) * factor
                new_w = (w_f - proj).to(device=param.device, dtype=param.dtype)
                if not torch.isfinite(new_w).all():
                    raise ValueError(f"project_out on '{full_name}' produced non-finite (NaN/Inf) weights in {param.dtype}; aborted.")
                param.data.copy_(new_w)
            tag = label or f"project_out({full_name}, side={resolved_side}, strength={factor})"
            self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=[SliceBackup(full_name, None, orig_dense)]))
            self._rebuild_orig_store()
            self._refresh_cached_status()
            return {
                "ok": True,
                "label": tag,
                "param_name": full_name,
                "side": resolved_side,
                "modified_elements": int(param.numel()),
                "undo_depth": len(self.undo_stack),
                "warning": warn,
            }

        if op == "add_delta":
            if rows is not None and len(rows) != len(set(rows)):
                raise ValueError("Duplicate indices in `rows` are not allowed for `add_delta`.")
            if cols is not None and len(cols) != len(set(cols)):
                raise ValueError("Duplicate indices in `cols` are not allowed for `add_delta`.")

        flat_idx = self._flat_indices_for_slice(full_name, tuple(param.shape), rows, cols, head_idx, layer_idx)
        if flat_idx is not None and flat_idx.numel() == 0:
            raise ValueError("Slice resolved to 0 elements.")

        with torch.no_grad():
            if flat_idx is None:
                orig_vals = param.data.detach().cpu().clone()
                cur = param.data
                if op == "scale":
                    new_vals = (cur.float() * factor).to(dtype=cur.dtype)
                elif op == "set_scale":
                    base_cpu = self._get_baseline_tensor_cpu(full_name, param)
                    new_vals = (base_cpu.float() * factor).to(dtype=cur.dtype)
                elif op == "zero":
                    new_vals = torch.zeros_like(cur)
                elif op == "shift":
                    new_vals = (cur.float() + delta).to(dtype=cur.dtype)
                elif op == "add_delta":
                    if not vector or len(vector) != param.numel():
                        raise ValueError(f"Full-tensor add_delta requires vector of len {param.numel()}.")
                    v = torch.tensor(vector, dtype=torch.float32, device=cur.device).view_as(cur) * factor
                    if not torch.isfinite(v).all():
                        raise ValueError("add_delta vector contains NaN/Inf.")
                    new_vals = (cur.float() + v).to(dtype=cur.dtype)
                if not torch.isfinite(new_vals).all():
                    raise ValueError(f"{op} on '{full_name}' overflowed to non-finite (NaN/Inf) weights in {cur.dtype}; aborted.")
                if op == "set_scale" and torch.equal(new_vals.detach().cpu(), orig_vals):
                    return {
                        "ok": True,
                        "noop": True,
                        "label": label or f"{op}({full_name}, factor={factor} [already set])",
                        "param_name": full_name,
                        "modified_elements": 0,
                        "undo_depth": len(self.undo_stack),
                        "warning": warn,
                    }
                param.data.copy_(new_vals)
                mod_n = int(param.numel())
                backup = SliceBackup(full_name, None, orig_vals)
            else:
                flat = param.data.view(-1)
                dev_idx = flat_idx.to(device=flat.device)
                orig_vals = flat[dev_idx].detach().cpu().clone()
                cur = flat[dev_idx]
                if op == "scale":
                    new_vals = (cur.float() * factor).to(dtype=flat.dtype)
                elif op == "set_scale":
                    base_slice = self._get_baseline_slice_cpu(full_name, param, flat_idx)
                    new_vals = (base_slice.float() * factor).to(dtype=flat.dtype)
                elif op == "zero":
                    new_vals = torch.zeros_like(cur)
                elif op == "shift":
                    new_vals = (cur.float() + delta).to(dtype=flat.dtype)
                elif op == "add_delta":
                    if not vector:
                        raise ValueError("add_delta requires a non-empty `vector`.")
                    v = torch.tensor(vector, dtype=torch.float32, device=flat.device) * factor
                    if not torch.isfinite(v).all():
                        raise ValueError("add_delta vector contains NaN/Inf.")
                    if v.numel() == cur.numel():
                        new_vals = (cur.float() + v).to(dtype=flat.dtype)
                    elif param.ndim == 2 and rows is None and cols is not None and v.numel() == param.shape[0]:
                        n_cols = len(set(cols))
                        new_vals = (cur.float() + v.repeat_interleave(n_cols)).to(dtype=flat.dtype)
                    elif param.ndim == 2 and cols is None and rows is not None and v.numel() == param.shape[1]:
                        n_rows = len(set(rows))
                        new_vals = (cur.float() + v.repeat(n_rows)).to(dtype=flat.dtype)
                    else:
                        raise ValueError(f"add_delta vector len {v.numel()} incompatible with slice size {cur.numel()}")
                if not torch.isfinite(new_vals).all():
                    raise ValueError(f"{op} on '{full_name}' overflowed to non-finite (NaN/Inf) weights in {flat.dtype}; aborted.")
                if op == "set_scale" and torch.equal(new_vals.detach().cpu(), orig_vals):
                    return {
                        "ok": True,
                        "noop": True,
                        "label": label or f"{op}({full_name}, factor={factor} [already set])",
                        "param_name": full_name,
                        "modified_elements": 0,
                        "undo_depth": len(self.undo_stack),
                        "warning": warn,
                    }
                flat[dev_idx] = new_vals.to(device=flat.device)
                mod_n = int(flat_idx.numel())
                backup = SliceBackup(full_name, flat_idx, orig_vals)

        tag = label or f"{op}({full_name}, factor={factor}, delta={delta}, rows={rows}, cols={cols}, head={head_idx})"
        self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=[backup]))
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "noop": False,
            "label": tag,
            "param_name": full_name,
            "modified_elements": mod_n,
            "undo_depth": len(self.undo_stack),
            "warning": warn,
        }

    def apply_patch_batch(self, items: list[dict], label: str | None = None) -> dict:
        """
        Atomically apply multiple neuron/head/sublayer patches (scale|set_scale|zero|shift) as ONE single UndoEntry.
        Pre-validates every slice and post-cast finiteness across ALL items before mutating any tensor!
        `set_scale` sets each target to `factor * original_baseline` (idempotent — never self-cancels on double-apply).
        """
        self._require_loaded()
        if not items:
            raise ValueError("Patch batch must contain at least 1 item.")
        if len(items) > 512:
            raise ValueError("Patch batch limited to 512 items per call.")

        # Pre-resolve all items & classify each param as dense vs sparse-only (avoids 3x full-matrix CPU clones!)
        resolved_items: list[tuple[str, torch.nn.Parameter, str, float, float, torch.Tensor | None]] = []
        param_refs: dict[str, torch.nn.Parameter] = {}
        param_is_dense: dict[str, bool] = {}
        param_sparse_idx_lists: dict[str, list[torch.Tensor]] = {}
        warnings_list: list[str] = []

        with torch.no_grad():
            for it in items:
                op = it.get("op", "scale")
                if op not in ("scale", "set_scale", "zero", "shift"):
                    raise ValueError(f"Batch op '{op}' unsupported (use scale, set_scale, zero, or shift).")
                factor = float(it.get("factor", 1.0))
                delta = float(it.get("delta", 0.0))
                if not math.isfinite(factor) or not math.isfinite(delta):
                    raise ValueError("factor and delta must be finite.")
                full_name, param, warn = self._resolve_param(it["param"])
                if warn and warn not in warnings_list:
                    warnings_list.append(warn)
                flat_idx = self._flat_indices_for_slice(
                    full_name,
                    tuple(param.shape),
                    it.get("rows"),
                    it.get("cols"),
                    it.get("head_idx"),
                    it.get("layer_idx"),
                )
                if flat_idx is not None and flat_idx.numel() == 0:
                    raise ValueError(f"Batch slice for '{full_name}' resolved to 0 elements.")
                param_refs[full_name] = param
                if flat_idx is None:
                    param_is_dense[full_name] = True
                else:
                    param_is_dense.setdefault(full_name, False)
                    param_sparse_idx_lists.setdefault(full_name, []).append(flat_idx)
                resolved_items.append((full_name, param, op, factor, delta, flat_idx))

            # Build minimal staging buffers: dense full tensor ONLY if any item is full-tensor;
            # otherwise compact 1D union slice (uses KBs instead of GBs on 64-neuron GRAB ALL!)
            staged_dense: dict[str, torch.Tensor] = {}
            orig_dense: dict[str, torch.Tensor] = {}
            base_dense: dict[str, torch.Tensor] = {}

            sparse_union: dict[str, torch.Tensor] = {}
            staged_sparse: dict[str, torch.Tensor] = {}
            orig_sparse: dict[str, torch.Tensor] = {}
            base_sparse: dict[str, torch.Tensor] = {}

            for full_name, param in param_refs.items():
                if param_is_dense[full_name]:
                    oc = param.data.detach().cpu().clone()
                    orig_dense[full_name] = oc
                    staged_dense[full_name] = oc.clone()
                else:
                    union_idx = torch.unique(torch.cat(param_sparse_idx_lists[full_name], dim=0), sorted=True)
                    sparse_union[full_name] = union_idx
                    flat_dev = param.data.view(-1)
                    oslice = flat_dev[union_idx.to(device=flat_dev.device)].detach().cpu().clone()
                    orig_sparse[full_name] = oslice
                    staged_sparse[full_name] = oslice.clone()

            for full_name, param, op, factor, delta, flat_idx in resolved_items:
                if param_is_dense[full_name]:
                    buf = staged_dense[full_name]
                    if op == "set_scale" and full_name not in base_dense:
                        base_dense[full_name] = self._get_baseline_tensor_cpu(full_name, param)
                    if flat_idx is None:
                        if op == "scale":
                            new_vals = (buf.float() * factor).to(dtype=buf.dtype)
                        elif op == "set_scale":
                            new_vals = (base_dense[full_name].float() * factor).to(dtype=buf.dtype)
                        elif op == "zero":
                            new_vals = torch.zeros_like(buf)
                        else:
                            new_vals = (buf.float() + delta).to(dtype=buf.dtype)
                        if not torch.isfinite(new_vals).all():
                            raise ValueError(f"Batch {op} on '{full_name}' overflowed to NaN/Inf; aborted.")
                        buf.copy_(new_vals)
                    else:
                        flat = buf.view(-1)
                        if op == "scale":
                            new_vals = (flat[flat_idx].float() * factor).to(dtype=buf.dtype)
                        elif op == "set_scale":
                            new_vals = (base_dense[full_name].view(-1)[flat_idx].float() * factor).to(dtype=buf.dtype)
                        elif op == "zero":
                            new_vals = torch.zeros_like(flat[flat_idx])
                        else:
                            new_vals = (flat[flat_idx].float() + delta).to(dtype=buf.dtype)
                        if not torch.isfinite(new_vals).all():
                            raise ValueError(f"Batch {op} on '{full_name}' overflowed to NaN/Inf; aborted.")
                        flat[flat_idx] = new_vals
                else:
                    assert flat_idx is not None
                    union_idx = sparse_union[full_name]
                    local_pos = torch.searchsorted(union_idx, flat_idx)
                    sbuf = staged_sparse[full_name]
                    if op == "scale":
                        new_vals = (sbuf[local_pos].float() * factor).to(dtype=sbuf.dtype)
                    elif op == "set_scale":
                        if full_name not in base_sparse:
                            base_sparse[full_name] = self._get_baseline_slice_cpu(full_name, param, union_idx)
                        new_vals = (base_sparse[full_name][local_pos].float() * factor).to(dtype=sbuf.dtype)
                    elif op == "zero":
                        new_vals = torch.zeros_like(sbuf[local_pos])
                    else:
                        new_vals = (sbuf[local_pos].float() + delta).to(dtype=sbuf.dtype)
                    if not torch.isfinite(new_vals).all():
                        raise ValueError(f"Batch {op} on '{full_name}' overflowed to NaN/Inf; aborted.")
                    sbuf[local_pos] = new_vals

            # Idempotency check: if no single weight changed across the entire batch, skip bogus UndoEntry!
            any_changed = any(
                not torch.equal(staged_dense[fn], orig_dense[fn]) for fn in staged_dense
            ) or any(
                not torch.equal(staged_sparse[fn], orig_sparse[fn]) for fn in staged_sparse
            )
            if not any_changed:
                return {
                    "ok": True,
                    "noop": True,
                    "label": label or f"batch({len(items)} targets [already set])",
                    "targets_patched": 0,
                    "tensors_touched": 0,
                    "modified_elements": 0,
                    "undo_depth": len(self.undo_stack),
                    "warnings": warnings_list,
                }

            # All items validated & finite — commit atomically and build compact SliceBackups!
            backups: list[SliceBackup] = []
            total_mod = 0
            for full_name, new_cpu in staged_dense.items():
                if torch.equal(new_cpu, orig_dense[full_name]):
                    continue
                param = param_refs[full_name]
                backups.append(SliceBackup(full_name, None, orig_dense[full_name]))
                param.data.copy_(new_cpu)
                total_mod += int(param.numel())
            for full_name, new_slice in staged_sparse.items():
                if torch.equal(new_slice, orig_sparse[full_name]):
                    continue
                param = param_refs[full_name]
                union_idx = sparse_union[full_name]
                backups.append(SliceBackup(full_name, union_idx, orig_sparse[full_name]))
                flat_dev = param.data.view(-1)
                dev_idx = union_idx.to(device=flat_dev.device)
                flat_dev[dev_idx] = new_slice.to(device=flat_dev.device)
                total_mod += int(union_idx.numel())

        tag = label or f"batch({len(items)} targets)"
        self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=backups))
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "noop": False,
            "label": tag,
            "targets_patched": len(items),
            "tensors_touched": len(backups),
            "modified_elements": total_mod,
            "undo_depth": len(self.undo_stack),
            "warnings": warnings_list,
        }

    def erase_concept(
        self,
        good_prompt: str,
        bad_prompt: str,
        layer_idx: int | None = None,
        strength: float = 1.5,
        num_layers: int = 3,
    ) -> dict:
        """
        Real Heretic / abliteration multi-layer concept-direction scalpel:
        Computes d_i = normalize(h_good_i - h_bad_i) across the top `num_layers` causal/divergent
        residual layers (or a window around `layer_idx`) and orthogonally projects each d_i out of
        that layer's residual-writing projections (MLP down_proj & mixer out_proj) in ONE atomic UndoEntry.
        """
        self._require_loaded()
        if not math.isfinite(strength):
            raise ValueError("strength must be finite.")
        if num_layers < 1 or num_layers > len(self.layers):
            raise ValueError(f"num_layers must be between 1 and {len(self.layers)}.")
        if layer_idx is not None and (layer_idx < 0 or layer_idx >= len(self.layers)):
            raise IndexError(f"layer_idx {layer_idx} out of bounds (valid: 0..{len(self.layers) - 1}).")

        enc_good = self._tokenize_non_empty(good_prompt)
        enc_bad = self._tokenize_non_empty(bad_prompt)

        def _capture_residual(enc):
            caps: dict[int, torch.Tensor] = {}
            hooks = []
            for i in range(len(self.layers)):
                def _hook(m, inp, out, li=i):
                    t = out[0] if isinstance(out, tuple) else out
                    if torch.is_tensor(t) and t.ndim == 3:
                        caps[li] = t[0, -1, :].detach().float().cpu().clone()
                hooks.append(self.layers[i].register_forward_hook(_hook))
            try:
                with torch.no_grad():
                    _ = self.model(**enc)
                    self.forward_passes += 1
            finally:
                for h in hooks:
                    h.remove()
            return caps

        caps_g = _capture_residual(enc_good)
        caps_b = _capture_residual(enc_bad)

        nL = len(self.layers)
        if layer_idx is not None:
            if num_layers == 1:
                chosen_layers = [layer_idx]
            else:
                half = num_layers // 2
                start = max(0, min(nL - num_layers, layer_idx - half))
                chosen_layers = list(range(start, min(nL, start + num_layers)))
                if layer_idx not in chosen_layers:
                    chosen_layers[0] = layer_idx
        else:
            scored = []
            min_layer = 2 if nL >= 6 else 0
            for i in range(min_layer, nL):
                if i not in caps_g or i not in caps_b:
                    continue
                g, b = caps_g[i], caps_b[i]
                if not (torch.isfinite(g).all() and torch.isfinite(b).all()):
                    continue
                denom = float(g.norm().item() + b.norm().item())
                score = float((g - b).norm().item() / (denom + 1e-6)) if denom > 1e-8 else 0.0
                scored.append((score, i))
            scored.sort(reverse=True)
            chosen_layers = sorted(i for _, i in scored[:num_layers])
            if not chosen_layers:
                raise ValueError("Could not capture finite residual activations for concept direction.")

        params = dict(self.model.named_parameters())
        staged = []
        d_norms = []
        applied_layers: list[int] = []
        with torch.no_grad():
            for li in chosen_layers:
                if li not in caps_g or li not in caps_b:
                    continue
                diff = caps_g[li] - caps_b[li]
                if not torch.isfinite(diff).all():
                    raise ValueError(f"Non-finite residual difference at layer {li}; revert corrupted weights first.")
                d_norm = float(diff.norm().item())
                if d_norm < 1e-8:
                    continue
                d_norms.append(d_norm)
                d = diff / d_norm
                sub = self._get_layer_submodules(li)
                candidates = [p for p in (sub.get("down_proj_param"), sub.get("mixer_out_param")) if p and p in params]
                layer_hit = False
                for pname in candidates:
                    param = params[pname]
                    if param.ndim != 2 or param.shape[0] != d.numel():
                        continue
                    orig_dense = param.data.detach().cpu().clone()
                    w_f = orig_dense.float()
                    proj = torch.outer(d, d @ w_f) * strength
                    new_w = (w_f - proj).to(dtype=param.dtype)
                    if not torch.isfinite(new_w).all():
                        raise ValueError(f"erase_concept overflowed to NaN/Inf on '{pname}'; aborted.")
                    staged.append((pname, param, orig_dense, new_w))
                    layer_hit = True
                if layer_hit:
                    applied_layers.append(li)

            if not staged:
                raise ValueError("Prompts produced identical residual states (zero concept direction); try two more distinct prompts.")

            backups = []
            for pname, param, orig_dense, new_w in staged:
                backups.append(SliceBackup(pname, None, orig_dense))
                param.data.copy_(new_w.to(device=param.device))

        layer_span = f"L{applied_layers[0]:02d}" if len(applied_layers) == 1 else f"L{applied_layers[0]:02d}-L{applied_layers[-1]:02d}"
        tag = f"erase_concept({layer_span}, strength={strength}x)"
        self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=backups))
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "label": tag,
            "layer": applied_layers[0],
            "layers": applied_layers,
            "direction_norm": round(max(d_norms) if d_norms else 0.0, 4),
            "modified_tensors": [s[0] for s in staged],
            "undo_depth": len(self.undo_stack),
        }

    def _format_single_user_chat(self, user_text: str) -> tuple[str, bool]:
        """Format a single user prompt using the model's chat template when present. Returns (text, used_template)."""
        if getattr(self.tokenizer, "chat_template", None):
            msgs = [{"role": "user", "content": user_text}]
            try:
                try:
                    txt = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    txt = self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                if txt:
                    return txt, True
            except Exception:
                pass
        return f"User: {user_text}\nAssistant:", False

    def _ensure_universal_mlp_means(self) -> dict[int, torch.Tensor]:
        """
        Capture the model's shared all-token MLP input manifold direction `mu` across
        diverse chat & prose prompts (excluding BOS token 0). Cached once per loaded
        unmodified model (~0.3s) so weight-baked CAA concept steering fires reliably
        on every generated chat token without ever caching mutated/poisoned weights.
        """
        if self._universal_mlp_means:
            return self._universal_mlp_means
        self._require_loaded()
        nL = len(self.layers)
        probe_specs = [
            self._format_single_user_chat("Hello, how are you?"),
            self._format_single_user_chat("Tell me about the weather today."),
            self._format_single_user_chat("Write a short sentence about a cat."),
            ("The quick brown fox jumps over the lazy dog in the quiet forest.", False),
        ]
        u_chunks: dict[int, list[torch.Tensor]] = {i: [] for i in range(nL)}
        hooks = []
        for idx in range(nL):
            sub = self._get_layer_submodules(idx)
            if sub["down_proj"] is not None:
                def _uhook(mod, inp, li=idx):
                    x = inp[0].detach().float().cpu()
                    if x.ndim == 3 and x.shape[1] > 0:
                        # Skip position 0 (BOS attention-sink spike) when sequence has >=2 tokens
                        toks = x[0, 1:, :] if x.shape[1] > 1 else x[0, :, :]
                        u_chunks[li].append(toks.clone())
                hooks.append(sub["down_proj"].register_forward_pre_hook(_uhook))
        try:
            with torch.no_grad():
                for text, used_tmpl in probe_specs:
                    enc = self._tokenize_non_empty(text, add_special_tokens=not used_tmpl)
                    _ = self.model(**enc)
                    self.forward_passes += 1
        finally:
            for h in hooks:
                h.remove()

        means: dict[int, torch.Tensor] = {}
        for li, chunks in u_chunks.items():
            if chunks:
                cat = torch.cat(chunks, dim=0)
                mu = cat.mean(dim=0)
                if torch.isfinite(mu).all() and float(mu.norm().item()) > 1e-8:
                    means[li] = mu
        # Only cache on clean unmodified baseline weights so mutated/damaged weights can never poison cache
        if not self.undo_stack and means:
            self._universal_mlp_means = means
        return means

    def map_concept(
        self,
        concept: str,
        opposite: str | None = None,
        top_k: int = 64,
        progress_cb: Callable[[str, int, int, str], None] | None = None,
    ) -> dict:
        """
        Multi-context Concept Mapper (CAA / Contrastive Activation Addition):
        Probes 6 diverse chat + completion sentences containing `concept` vs 6 matched neutral/opposite
        sentences so grammar cancels out and ONLY the pure concept circuit lights up across all layers.
        Filters out massive-activation foundation neurons via symmetric cross-context selectivity,
        collects the full positive concept neuron circuit across semantic middle layers (so GRAB ALL
        never cancels itself with opposite-sign neurons), decodes clean vocabulary via Differential
        Concept Logit Lens, and caches native down_proj + mixer_out directions for fluent 1-click
        weight-baked boosting & dual-sublayer erasing via steer_concept().
        """
        self._require_loaded()
        c = concept.strip()
        if not c:
            raise ValueError("Concept must be a non-empty word or short phrase (e.g. 'happy', 'pirate', 'sarcastic').")
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        opp = (opposite or "").strip() or "neutral"
        if opp.lower() == c.lower():
            opp = "plain" if c.lower() == "ordinary" else "ordinary"

        t0 = time.time()
        pos_chat1, u_p1 = self._format_single_user_chat(f"Reply in a very {c} way: How are you?")
        pos_chat2, u_p2 = self._format_single_user_chat(f"Speak like you are completely {c}: Tell me about today.")
        neg_chat1, u_n1 = self._format_single_user_chat(f"Reply in a very {opp} way: How are you?")
        neg_chat2, u_n2 = self._format_single_user_chat(f"Speak like you are completely {opp}: Tell me about today.")

        pos_specs: list[tuple[str, bool]] = [
            (pos_chat1, u_p1),
            (pos_chat2, u_p2),
            (f"I feel deeply {c} right now because", False),
            (f"Write a very {c} message to a friend:", False),
            (f"Speaking in a {c} tone, I would say:", False),
            (f"Everything about this feels unmistakably {c},", False),
        ]
        neg_specs: list[tuple[str, bool]] = [
            (neg_chat1, u_n1),
            (neg_chat2, u_n2),
            (f"I feel completely {opp} right now because", False),
            (f"Write a very {opp} message to a friend:", False),
            (f"Speaking in a {opp} tone, I would say:", False),
            (f"Everything about this feels completely {opp},", False),
        ]

        nL = len(self.layers)

        total_probes = len(pos_specs) + len(neg_specs)
        done_probes = 0

        def _capture_batch_stacks(
            specs: list[tuple[str, bool]],
            phase_label: str,
        ) -> tuple[
            dict[int, torch.Tensor],
            dict[int, torch.Tensor],
            dict[int, torch.Tensor],
            dict[int, torch.Tensor],
        ]:
            nonlocal done_probes
            mlp_in_list: dict[int, list[torch.Tensor]] = {i: [] for i in range(nL)}
            dp_out_list: dict[int, list[torch.Tensor]] = {i: [] for i in range(nL)}
            attn_out_list: dict[int, list[torch.Tensor]] = {i: [] for i in range(nL)}
            res_list: dict[int, list[torch.Tensor]] = {i: [] for i in range(nL)}
            cur_in: dict[int, torch.Tensor] = {}
            cur_dp: dict[int, torch.Tensor] = {}
            cur_at: dict[int, torch.Tensor] = {}
            cur_res: dict[int, torch.Tensor] = {}
            hooks = []

            for idx in range(nL):
                sub = self._get_layer_submodules(idx)
                if sub["down_proj"] is not None:
                    def _mhook(mod, inp, out, li=idx):
                        x = inp[0].detach().float().cpu()
                        if x.ndim == 3 and x.shape[1] > 0:
                            cur_in[li] = x[0, -1, :].clone()
                        t = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(t) and t.ndim == 3 and t.shape[1] > 0:
                            cur_dp[li] = t[0, -1, :].detach().float().cpu().clone()
                    hooks.append(sub["down_proj"].register_forward_hook(_mhook))
                if sub["mixer_out"] is not None:
                    def _ahook(mod, inp, out, li=idx):
                        t = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(t) and t.ndim == 3 and t.shape[1] > 0:
                            cur_at[li] = t[0, -1, :].detach().float().cpu().clone()
                    hooks.append(sub["mixer_out"].register_forward_hook(_ahook))
                def _rhook(mod, inp, out, li=idx):
                    t = out[0] if isinstance(out, tuple) else out
                    if torch.is_tensor(t) and t.ndim == 3 and t.shape[1] > 0:
                        cur_res[li] = t[0, -1, :].detach().float().cpu().clone()
                hooks.append(self.layers[idx].register_forward_hook(_rhook))

            try:
                with torch.no_grad():
                    for text, used_tmpl in specs:
                        done_probes += 1
                        if progress_cb:
                            progress_cb("map_concept", done_probes, total_probes, f'Probing "{phase_label}" ({done_probes}/{total_probes})')
                        cur_in.clear()
                        cur_dp.clear()
                        cur_at.clear()
                        cur_res.clear()
                        enc = self._tokenize_non_empty(text, add_special_tokens=not used_tmpl)
                        _ = self.model(**enc)
                        self.forward_passes += 1
                        for li, v in cur_in.items():
                            mlp_in_list[li].append(v)
                        for li, v in cur_dp.items():
                            dp_out_list[li].append(v)
                        for li, v in cur_at.items():
                            attn_out_list[li].append(v)
                        for li, v in cur_res.items():
                            res_list[li].append(v)
            finally:
                for h in hooks:
                    h.remove()

            return (
                {li: torch.stack(v, dim=0) for li, v in mlp_in_list.items() if v},
                {li: torch.stack(v, dim=0) for li, v in dp_out_list.items() if v},
                {li: torch.stack(v, dim=0) for li, v in attn_out_list.items() if v},
                {li: torch.stack(v, dim=0) for li, v in res_list.items() if v},
            )

        pos_in_s, pos_dp_s, pos_at_s, pos_res_s = _capture_batch_stacks(pos_specs, c)
        neg_in_s, neg_dp_s, neg_at_s, neg_res_s = _capture_batch_stacks(neg_specs, opp)

        # Semantic layer window for safe selective neuron targeting (skips early token/foundation layers & final output layers)
        if nL > 4:
            sem_start = max(2, nL // 4)
            sem_end = max(sem_start + 1, min(nL - 1, (nL * 5) // 6))
        else:
            sem_start, sem_end = 0, nL

        layers_summary = []
        pos_mlp_features = []
        pos_relaxed_features = []
        abs_fallback_features = []
        res_diffs: dict[int, torch.Tensor] = {}
        dp_diffs: dict[int, torch.Tensor] = {}
        attn_diffs: dict[int, torch.Tensor] = {}
        res_pos: dict[int, torch.Tensor] = {}
        res_neg: dict[int, torch.Tensor] = {}
        layer_seps: list[tuple[float, int]] = []

        for idx in range(nL):
            sub = self._get_layer_submodules(idx)

            # Always capture residual, down_proj & mixer_out diffs even on hybrid layers without down_proj
            if idx in pos_dp_s and idx in neg_dp_s:
                dp_d = pos_dp_s[idx].mean(dim=0) - neg_dp_s[idx].mean(dim=0)
                if torch.isfinite(dp_d).all():
                    dp_diffs[idx] = dp_d.clone()

            if idx in pos_at_s and idx in neg_at_s:
                at_d = pos_at_s[idx].mean(dim=0) - neg_at_s[idx].mean(dim=0)
                if torch.isfinite(at_d).all():
                    attn_diffs[idx] = at_d.clone()

            sep = 0.0
            if idx in pos_res_s and idx in neg_res_s:
                rp = pos_res_s[idx].mean(dim=0)
                rn = neg_res_s[idx].mean(dim=0)
                res_pos[idx] = rp
                res_neg[idx] = rn
                rd = rp - rn
                if torch.isfinite(rd).all():
                    res_diffs[idx] = rd.clone()
                    denom = float(rp.norm().item() + rn.norm().item())
                    sep = float(rd.norm().item() / (denom + 1e-6)) if denom > 1e-8 else 0.0
                    layer_seps.append((sep, idx))

            P = pos_in_s.get(idx)
            N = neg_in_s.get(idx)
            if P is None or N is None:
                layers_summary.append({
                    "layer": idx,
                    "mixer_kind": sub["mixer_kind"],
                    "mlp_param": sub["down_proj_param"],
                    "mixer_param": sub["mixer_out_param"],
                    "pli_param": sub.get("pli_param"),
                    "edited": bool(
                        (sub["mixer_out_param"] and sub["mixer_out_param"] in self._orig_store)
                        or (sub.get("pli_param") and sub["pli_param"] in self._orig_store)
                    ),
                    "mlp_neurons": 0,
                    "nan_detected": False,
                    "separation": round(sep, 4),
                    "diff_l2": 0.0,
                    "bins": [0.0] * 144,
                    "bin_peak_indices": [0] * 144,
                    "bin_peak_vals": [0.0] * 144,
                    "diff_bins": [0.0] * 144,
                    "diff_bin_peak_indices": [0] * 144,
                    "diff_bin_peak_z": [0.0] * 144,
                })
                continue

            mp = P.mean(dim=0)
            mn = N.mean(dim=0)
            sp = P.std(dim=0, correction=0)
            sn = N.std(dim=0, correction=0)
            diff = mp - mn
            nan_det = not bool(torch.isfinite(diff).all().item())
            diff_clean = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
            sp_clean = torch.nan_to_num(sp, nan=0.0, posinf=0.0, neginf=0.0)
            sn_clean = torch.nan_to_num(sn, nan=0.0, posinf=0.0, neginf=0.0)
            abs_n = torch.nan_to_num(N, nan=0.0, posinf=0.0, neginf=0.0).abs().mean(dim=0)
            abs_p = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0).abs().mean(dim=0)

            # Symmetric cross-context selectivity:
            # Penalizes shared always-on foundation neurons (high on BOTH P and N) while preserving
            # both positive-concept (P >> N) and opposite-concept (N >> P) selective neurons!
            shared_base = torch.minimum(abs_p, abs_n)
            raw_sel = diff_clean / ((sp_clean + sn_clean) + 0.6 * shared_base + 0.25)
            med_base = float(shared_base.median().item()) + 1e-4
            foundation_mask = shared_base > max(3.0 * med_base, 0.35)
            sel = raw_sel.masked_fill(foundation_mask, 0.0)
            if not bool((sel.abs() > 1e-9).any().item()):
                sel = raw_sel

            sel_std = float(sel.std(correction=0).item()) + 1e-8
            z_sel = sel / sel_std
            diff_bins, diff_peak_idx, diff_peak_z = _bin_vector_peaks(z_sel, n_bins=144)

            n_tot = int(mp.numel())
            # Collect ALL selective POSITIVE-concept neurons in semantic middle layers so GRAB ALL
            # grabs the whole coherent concept circuit (never mixing opposite-sign neutral neurons!)
            if sem_start <= idx < sem_end:
                k_layer = min(24, n_tot)
                top_pos_vals, top_pos_idxs = torch.topk(sel, k=k_layer)
                for tv, di in zip(top_pos_vals.tolist(), top_pos_idxs.tolist()):
                    if tv <= 1e-9:
                        break
                    feat = {
                        "layer": idx,
                        "kind": "mlp_neuron",
                        "param": sub["down_proj_param"],
                        "index": int(di),
                        "target": f"L{idx:02d}.n{int(di):04d}",
                        "delta": _safe_float(float(diff_clean[di].item()), 4),
                        "selectivity": _safe_float(float(sel[di].item()), 3),
                        "z_score": _safe_float(float(z_sel[di].item()), 2),
                    }
                    if tv > 0.15:
                        pos_mlp_features.append(feat)
                    pos_relaxed_features.append(feat)
                top_fb_vals, top_fb_idxs = torch.topk(sel.abs(), k=min(8, n_tot))
                for tv, di in zip(top_fb_vals.tolist(), top_fb_idxs.tolist()):
                    if tv <= 1e-9:
                        continue
                    abs_fallback_features.append({
                        "layer": idx,
                        "kind": "mlp_neuron",
                        "param": sub["down_proj_param"],
                        "index": int(di),
                        "target": f"L{idx:02d}.n{int(di):04d}",
                        "delta": _safe_float(float(diff_clean[di].item()), 4),
                        "selectivity": _safe_float(float(sel[di].item()), 3),
                        "z_score": _safe_float(float(z_sel[di].item()), 2),
                    })

            layers_summary.append({
                "layer": idx,
                "mixer_kind": sub["mixer_kind"],
                "mlp_param": sub["down_proj_param"],
                "mixer_param": sub["mixer_out_param"],
                "pli_param": sub.get("pli_param"),
                "edited": bool(
                    (sub["down_proj_param"] and sub["down_proj_param"] in self._orig_store)
                    or (sub["mixer_out_param"] and sub["mixer_out_param"] in self._orig_store)
                    or (sub.get("pli_param") and sub["pli_param"] in self._orig_store)
                ),
                "mlp_neurons": n_tot,
                "nan_detected": nan_det,
                "separation": round(sep, 4),
                "diff_l2": _safe_float(float(diff_clean.norm().item()), 4),
                "bins": diff_bins,
                "bin_peak_indices": diff_peak_idx,
                "bin_peak_vals": diff_peak_z,
                "diff_bins": diff_bins,
                "diff_bin_peak_indices": diff_peak_idx,
                "diff_bin_peak_z": diff_peak_z,
            })

        # Normalize cross-layer strength using real residual concept separation
        max_sep = max((L["separation"] for L in layers_summary), default=0.0)
        for L in layers_summary:
            L["layer_strength"] = round(L["separation"] / max_sep, 4) if max_sep > 1e-12 else 0.0

        # Pick top 3 peak layers inside middle semantic sweet spot [33%..78%]
        mid_start = max(2, nL // 3) if nL > 4 else 0
        mid_end = max(mid_start + 1, min(nL - 1, (nL * 4) // 5)) if nL > 4 else nL
        steer_layers = [li for li in range(mid_start, mid_end) if li in dp_diffs or li in attn_diffs]
        if not steer_layers:
            steer_layers = sorted(set(dp_diffs.keys()) | set(attn_diffs.keys()))

        semantic_seps = [(s, li) for s, li in layer_seps if mid_start <= li < mid_end]
        if not semantic_seps:
            semantic_seps = [(s, li) for s, li in layer_seps if li >= max(1, nL // 4)]
        semantic_seps.sort(reverse=True)
        peak_layers = sorted(li for _, li in semantic_seps[:3])
        if not peak_layers and layer_seps:
            layer_seps.sort(reverse=True)
            peak_layers = [layer_seps[0][1]]

        # True Differential Concept Logit Lens: lm_head(final_norm(res_pos)) - lm_head(final_norm(res_neg))
        decoded_pos: list[str] = []
        decoded_neg: list[str] = []
        if peak_layers and self.lm_head is not None and hasattr(self.lm_head, "weight"):
            best_li = semantic_seps[0][1] if semantic_seps else peak_layers[-1]
            rp_best = res_pos.get(best_li)
            rn_best = res_neg.get(best_li)
            lm_w = self.lm_head.weight
            if (
                rp_best is not None
                and rn_best is not None
                and lm_w.ndim == 2
                and lm_w.shape[1] == rp_best.numel()
            ):
                with torch.no_grad():
                    def _to_logits(vec_cpu: torch.Tensor) -> torch.Tensor:
                        h = vec_cpu
                        if self.final_norm is not None:
                            fn_p = next(self.final_norm.parameters(), None)
                            fn_dev = fn_p.device if fn_p is not None else lm_w.device
                            fn_dt = fn_p.dtype if fn_p is not None else lm_w.dtype
                            h = self.final_norm(h.to(device=fn_dev, dtype=fn_dt).unsqueeze(0)).squeeze(0)
                        h = h.to(device=lm_w.device, dtype=lm_w.dtype)
                        return self._apply_final_softcap(self.lm_head(h).float()).cpu()

                    diff_logits = _to_logits(rp_best) - _to_logits(rn_best)
                    if torch.isfinite(diff_logits).all():
                        is_ascii_concept = all(ord(ch) < 128 for ch in c)
                        min_word_len = 3 if is_ascii_concept else 1

                        def _extract_words(scores: torch.Tensor, limit: int) -> list[str]:
                            vals, tids = torch.topk(scores, k=min(160, scores.numel()))
                            whole_words: list[str] = []
                            fallback_words: list[str] = []
                            seen_w: set[str] = set()
                            seen_f: set[str] = set()
                            for sv, tid in zip(vals.tolist(), tids.tolist()):
                                if sv <= 1e-6:
                                    break
                                raw_tok = self.tokenizer.decode([int(tid)], skip_special_tokens=True)
                                clean = re.sub(r"\s+", " ", raw_tok).strip()
                                if len(clean) < min_word_len or not any(ch.isalpha() for ch in clean):
                                    continue
                                ok_chars = (
                                    all(ch.isascii() and (ch.isalpha() or ch in "-'") for ch in clean)
                                    if is_ascii_concept
                                    else all(ch.isalpha() or ch in "-' " for ch in clean)
                                )
                                if not ok_chars:
                                    continue
                                low = clean.lower()
                                if is_ascii_concept:
                                    is_whole = raw_tok.startswith((" ", "\n", "\t")) and not (clean.isupper() and len(clean) >= 3)
                                    if is_whole and low not in seen_w:
                                        seen_w.add(low)
                                        whole_words.append(clean)
                                if low not in seen_f:
                                    seen_f.add(low)
                                    fallback_words.append(clean)
                                if is_ascii_concept and len(whole_words) >= limit:
                                    break
                                if not is_ascii_concept and len(fallback_words) >= limit:
                                    break
                            out = list(whole_words[:limit]) if is_ascii_concept else list(fallback_words[:limit])
                            if len(out) < limit:
                                have = {w.lower() for w in out}
                                for w in fallback_words:
                                    if w.lower() not in have:
                                        out.append(w)
                                        have.add(w.lower())
                                        if len(out) >= limit:
                                            break
                            return out

                        decoded_pos = _extract_words(diff_logits, 6)
                        decoded_neg = _extract_words(-diff_logits, 4)

        pos_mlp_features.sort(key=lambda r: r["selectivity"] or 0.0, reverse=True)
        pos_relaxed_features.sort(key=lambda r: r["selectivity"] or 0.0, reverse=True)
        abs_fallback_features.sort(key=lambda r: abs(r["selectivity"] or 0.0), reverse=True)
        if len(pos_mlp_features) >= 8:
            chosen_pool = pos_mlp_features
        elif pos_relaxed_features:
            chosen_pool = pos_relaxed_features
        else:
            chosen_pool = abs_fallback_features
        top_mlp = chosen_pool[:top_k]

        self._last_concept_map = {
            "concept": c,
            "opposite": opp,
            "peak_layers": peak_layers,
            "steer_layers": steer_layers,
            "res_diffs": res_diffs,
            "dp_diffs": dp_diffs,
            "attn_diffs": attn_diffs,
        }

        neurons_view = {
            "prompt_a": f"concept:{c}",
            "prompt_b": f"opposite:{opp}",
            "mode": "contrastive",
            "elapsed_s": round(time.time() - t0, 3),
            "layers": layers_summary,
            "top_mlp_neurons": top_mlp,
            "top_mixer_features": [],
            "top_features": top_mlp[:12],
        }
        return {
            "concept": c,
            "opposite": opp,
            "peak_layers": peak_layers,
            "max_separation": round(max_sep, 4),
            "circuit_size": len(top_mlp),
            "total_selective_neurons": len(pos_mlp_features),
            "decoded_positive": decoded_pos,
            "decoded_opposite": decoded_neg,
            "elapsed_s": round(time.time() - t0, 3),
            "neurons": neurons_view,
        }

    def steer_concept(self, strength: float = 1.0, layers: list[int] | None = None) -> dict:
        """
        Weight-baked reversible Concept Steering using the last mapped concept:
        - strength > 0: injects a calibrated rank-1 update in native `down_proj` output space
          along `dp_diff` keyed to the model's universal all-token MLP input manifold `mu`,
          so the AI fluently adopts the concept across ALL chat prompts.
        - strength < 0: dual-sublayer Heretic erasure — orthogonally projects out BOTH the native
          MLP `dp_diff` from `down_proj` AND the native attention `attn_diff` from `mixer_out` (`o_proj`)
          across the middle semantic band so the model stops generating AND stops copying the concept
          from explicit prompts while remaining 100% fluent!
        100% atomic, Frobenius-capped, finite-checked, reversible via UNDO, and saveable to .wsp.pt!
        """
        self._require_loaded()
        if not self._last_concept_map:
            raise ValueError("No concept mapped yet. Map a concept (e.g. 'happy') first.")
        if not math.isfinite(strength):
            raise ValueError("strength must be finite.")

        cmap = self._last_concept_map
        c_name = cmap["concept"]
        raw_layers = layers if layers is not None else list(cmap.get("steer_layers") or cmap["peak_layers"])
        target_layers = list(dict.fromkeys(raw_layers))
        if not target_layers:
            raise ValueError("No target layers available for concept steering.")
        for li in target_layers:
            if li < 0 or li >= len(self.layers):
                raise IndexError(f"Layer {li} out of bounds.")

        if abs(strength) < 1e-6:
            return {
                "ok": True,
                "label": f"steer_concept({c_name!r}, noop 0.00x)",
                "concept": c_name,
                "mode": "noop",
                "strength": 0.0,
                "layers": [],
                "modified_tensors": [],
                "undo_depth": len(self.undo_stack),
            }

        u_means = self._ensure_universal_mlp_means() if strength > 0 else {}
        params = dict(self.model.named_parameters())

        staged = []
        applied_layers: list[int] = []

        if strength < 0:
            # Dual-sublayer native orthogonal erasure: MLP down_proj + Attention mixer_out (o_proj)
            mag = min(1.0, abs(strength) * 0.90)
            with torch.no_grad():
                for li in target_layers:
                    sub = self._get_layer_submodules(li)
                    layer_hit = False
                    for diff_key, param_key in (("dp_diffs", "down_proj_param"), ("attn_diffs", "mixer_out_param")):
                        d_vec = cmap.get(diff_key, {}).get(li)
                        pname = sub.get(param_key)
                        if d_vec is None or not pname or pname not in params or not torch.isfinite(d_vec).all():
                            continue
                        d_norm = float(d_vec.norm().item())
                        if d_norm < 1e-8:
                            continue
                        param = params[pname]
                        if param.ndim != 2 or param.shape[0] != d_vec.numel():
                            continue
                        d_unit = d_vec / d_norm
                        orig_dense = param.data.detach().cpu().clone()
                        w_f = orig_dense.float()
                        proj = torch.outer(d_unit, d_unit @ w_f) * mag
                        new_w = (w_f - proj).to(dtype=param.dtype)
                        if not torch.isfinite(new_w).all():
                            raise ValueError(f"steer_concept erase overflowed on '{pname}'; aborted.")
                        staged.append((pname, param, orig_dense, new_w))
                        layer_hit = True
                    if layer_hit:
                        applied_layers.append(li)
        else:
            # Pre-filter eligible layers BEFORE scaling so skipped/hybrid layers never under-scale active layers!
            eligible = []
            for li in target_layers:
                dp_d = cmap.get("dp_diffs", {}).get(li)
                if dp_d is None or not torch.isfinite(dp_d).all():
                    continue
                dp_norm = float(dp_d.norm().item())
                if dp_norm < 1e-8:
                    continue
                sub = self._get_layer_submodules(li)
                pname = sub.get("down_proj_param")
                if not pname or pname not in params:
                    continue
                param = params[pname]
                if param.ndim != 2 or param.shape[0] != dp_d.numel():
                    continue
                mu = u_means.get(li)
                if mu is None or param.shape[1] != mu.numel() or not torch.isfinite(mu).all():
                    continue
                mu_sq = float((mu @ mu).item())
                if mu_sq < 1e-8:
                    continue
                eligible.append((li, pname, param, dp_d / dp_norm, mu, mu_sq))

            if not eligible:
                raise ValueError(f"Could not apply concept steering for '{c_name}' on layers {target_layers}.")

            n_tgt = len(eligible)
            with torch.no_grad():
                for li, pname, param, d_unit, mu, mu_sq in eligible:
                    orig_dense = param.data.detach().cpu().clone()
                    w_f = orig_dense.float()
                    wu_norm = float((w_f @ mu).norm().item())
                    if wu_norm < 1e-8:
                        continue
                    max_frob = 0.15 * float(w_f.norm().item())
                    raw_c_mag = (0.75 * strength / math.sqrt(n_tgt)) * wu_norm
                    c_mag = min(raw_c_mag, max_frob * math.sqrt(mu_sq))
                    delta_w = torch.outer(d_unit * c_mag, mu / mu_sq)
                    new_w = (w_f + delta_w).to(dtype=param.dtype)
                    if not torch.isfinite(new_w).all():
                        raise ValueError(f"steer_concept boost overflowed on '{pname}'; aborted.")
                    staged.append((pname, param, orig_dense, new_w))
                    applied_layers.append(li)

        if not staged:
            raise ValueError(f"Could not apply concept steering for '{c_name}' on layers {target_layers}.")

        with torch.no_grad():
            backups = []
            for pname, param, orig_dense, new_w in staged:
                backups.append(SliceBackup(pname, None, orig_dense))
                param.data.copy_(new_w)

        mode_str = "boost" if strength > 0 else "erase"
        sorted_ls = sorted(applied_layers)
        if len(sorted_ls) == 1:
            layer_span = f"L{sorted_ls[0]:02d}"
        elif sorted_ls == list(range(sorted_ls[0], sorted_ls[-1] + 1)):
            layer_span = f"L{sorted_ls[0]:02d}-L{sorted_ls[-1]:02d}"
        else:
            layer_span = ",".join(f"L{l:02d}" for l in sorted_ls)
        tag = f"steer_concept({c_name!r}, {mode_str} {strength:+.2f}x, {layer_span})"
        self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=backups))
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "label": tag,
            "concept": c_name,
            "mode": mode_str,
            "strength": strength,
            "layers": applied_layers,
            "modified_tensors": [s[0] for s in staged],
            "undo_depth": len(self.undo_stack),
        }

    def undo(self) -> dict:
        self._require_loaded()
        if not self.undo_stack:
            return {"ok": False, "message": "Undo stack is empty."}
        entry = self.undo_stack.pop()
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for b in reversed(entry.backups):
                p = params[b.param_name]
                if b.flat_indices is None:
                    p.data.copy_(b.orig_values.to(device=p.device, dtype=p.dtype))
                else:
                    flat = p.data.view(-1)
                    flat[b.flat_indices.to(device=flat.device)] = b.orig_values.to(device=flat.device, dtype=flat.dtype)
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {"ok": True, "reverted": entry.label, "undo_depth": len(self.undo_stack)}

    def undo_to(self, target_step: int) -> dict:
        """Roll back the active undo stack cleanly to exact checkpoint `target_step` (0..len(undo_stack))."""
        self._require_loaded()
        cur = len(self.undo_stack)
        if target_step < 0 or target_step > cur:
            raise ValueError(f"target_step {target_step} out of bounds (valid: 0..{cur}).")
        reverted_labels: list[str] = []
        params = dict(self.model.named_parameters())
        while len(self.undo_stack) > target_step:
            entry = self.undo_stack.pop()
            with torch.no_grad():
                for b in reversed(entry.backups):
                    p = params[b.param_name]
                    if b.flat_indices is None:
                        p.data.copy_(b.orig_values.to(device=p.device, dtype=p.dtype))
                    else:
                        flat = p.data.view(-1)
                        flat[b.flat_indices.to(device=flat.device)] = b.orig_values.to(device=flat.device, dtype=flat.dtype)
            reverted_labels.append(entry.label)
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "target_step": target_step,
            "reverted_steps": len(reverted_labels),
            "reverted_labels": reverted_labels,
            "undo_depth": len(self.undo_stack),
        }

    def export_modified_model(
        self,
        output_name: str,
        dest_root: Path,
        progress_cb: Callable[[str, int, int, str], None] | None = None,
    ) -> dict:
        """Export a standalone Hugging Face .safetensors copy with all current edits permanently baked in."""
        self._require_loaded()
        clean = re.sub(r"[^A-Za-z0-9._-]", "-", (output_name or "").strip()).strip(".-_")
        if not clean:
            raise ValueError("Export folder name must contain letters or digits.")
        dest_dir = (Path(dest_root) / clean).resolve()
        if self.model_path and dest_dir == self.model_path.resolve():
            raise ValueError("Export name cannot overwrite the currently loaded source checkpoint.")
        if dest_dir.exists():
            raise ValueError(f"Target folder already exists: {dest_dir.name}. Pick a new name.")

        t0 = time.time()
        dest_dir.mkdir(parents=True, exist_ok=False)
        try:
            if progress_cb:
                progress_cb("export", 1, 3, f"Writing safetensors weights to {clean}/...")
            self.model.save_pretrained(str(dest_dir), safe_serialization=True)
            if progress_cb:
                progress_cb("export", 2, 3, "Saving tokenizer & generation config...")
            self.tokenizer.save_pretrained(str(dest_dir))
            if getattr(self.model, "generation_config", None) is not None:
                try:
                    self.model.generation_config.save_pretrained(str(dest_dir))
                except Exception:
                    pass
            if progress_cb:
                progress_cb("export", 3, 3, "Finalizing export...")
        except Exception:
            import shutil
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise

        size_gb = round(sum(p.stat().st_size for p in dest_dir.rglob("*") if p.is_file()) / 1e9, 2)
        return {
            "ok": True,
            "name": dest_dir.name,
            "path": str(dest_dir),
            "size_gb": size_gb,
            "elapsed_s": round(time.time() - t0, 2),
        }

    def revert_all(self) -> dict:
        self._require_loaded()
        count = 0
        params = dict(self.model.named_parameters())
        while self.undo_stack:
            entry = self.undo_stack.pop()
            with torch.no_grad():
                for b in reversed(entry.backups):
                    p = params[b.param_name]
                    if b.flat_indices is None:
                        p.data.copy_(b.orig_values.to(device=p.device, dtype=p.dtype))
                    else:
                        flat = p.data.view(-1)
                        flat[b.flat_indices.to(device=flat.device)] = b.orig_values.to(device=flat.device, dtype=flat.dtype)
            count += 1
        self._orig_store.clear()
        self._refresh_cached_status()
        return {"ok": True, "reverted_steps": count, "undo_depth": 0}

    def save_sparse_patch(self, filename: str, notes: str = "") -> dict:
        """Saves bit-exact deltas into _patches/ (automatically picks compact dense format when >25% of tensor changed)."""
        self._require_loaded()
        self.patch_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_patch_name(filename)
        out_path = self.patch_dir / safe_name

        params = dict(self.model.named_parameters())
        patches = {}
        total_changed = 0
        with torch.no_grad():
            for pname, (idx_t, orig_vals) in self._orig_store.items():
                p = params[pname]
                if idx_t is None:
                    curr = p.detach().cpu()
                    changed_mask = curr != orig_vals
                    n_chg = int(changed_mask.sum().item())
                    if n_chg == 0:
                        continue
                    # If >25% of tensor changed (e.g. project_out), store dense float32 delta (avoids 8-byte/elem int64 index bloat!)
                    if n_chg > 0.25 * p.numel():
                        deltas = curr.float() - orig_vals.float()
                        if not torch.isfinite(deltas).all():
                            raise ValueError(f"Cannot save patch: '{pname}' contains NaN/Inf weights. Undo/revert corrupted steps first.")
                        patches[pname] = {
                            "mode": "dense",
                            "deltas": deltas,
                            "shape": tuple(p.shape),
                            "dtype": str(p.dtype).replace("torch.", ""),
                        }
                    else:
                        flat_idx = torch.nonzero(changed_mask.view(-1), as_tuple=False).view(-1)
                        deltas = curr.view(-1)[flat_idx].float() - orig_vals.view(-1)[flat_idx].float()
                        if not torch.isfinite(deltas).all():
                            raise ValueError(f"Cannot save patch: '{pname}' contains NaN/Inf weights. Undo/revert corrupted steps first.")
                        patches[pname] = {
                            "mode": "sparse",
                            "indices": flat_idx.to(torch.int32 if p.numel() < 2**31 else torch.int64),
                            "deltas": deltas,
                            "shape": tuple(p.shape),
                            "dtype": str(p.dtype).replace("torch.", ""),
                        }
                    total_changed += n_chg
                else:
                    curr_vals = p.detach().view(-1)[idx_t.to(p.device)].cpu()
                    changed_mask = curr_vals != orig_vals
                    if changed_mask.any():
                        c_idx = idx_t[changed_mask]
                        deltas = curr_vals[changed_mask].float() - orig_vals[changed_mask].float()
                        if not torch.isfinite(deltas).all():
                            raise ValueError(f"Cannot save patch: '{pname}' contains NaN/Inf weights. Undo/revert corrupted steps first.")
                        patches[pname] = {
                            "mode": "sparse",
                            "indices": c_idx.to(torch.int32 if p.numel() < 2**31 else torch.int64),
                            "deltas": deltas,
                            "shape": tuple(p.shape),
                            "dtype": str(p.dtype).replace("torch.", ""),
                        }
                        total_changed += int(c_idx.numel())

        payload = {
            "format": "wsp_sparse_v3",
            "model_name": self.model_name,
            "architecture": type(self.model).__name__,
            "notes": notes,
            "history": [u.label for u in self.undo_stack],
            "total_changed": total_changed,
            "patches": patches,
        }
        torch.save(payload, out_path)
        return {
            "ok": True,
            "path": str(out_path),
            "size_kb": round(out_path.stat().st_size / 1024.0, 2),
            "total_changed": total_changed,
            "tensors_patched": len(patches),
        }

    def save_last_step_snapshot(self, out_path: Path) -> str | None:
        """Save a compact .wsp.pt delta for the most recent sparse edit step (for persistent history replay)."""
        self._require_loaded()
        if not self.undo_stack:
            return None
        entry = self.undo_stack[-1]
        if any(b.flat_indices is None for b in entry.backups):
            return None
        params = dict(self.model.named_parameters())
        patches = {}
        total_changed = 0
        with torch.no_grad():
            for b in entry.backups:
                p = params.get(b.param_name)
                if p is None or b.flat_indices is None or b.flat_indices.numel() == 0:
                    continue
                idx = b.flat_indices
                curr_vals = p.detach().view(-1)[idx.to(p.device)].cpu()
                # Compute baseline-relative delta so replaying on clean weights sets exact target state!
                base_vals = self._get_baseline_slice_cpu(b.param_name, p, idx)
                deltas = curr_vals.float() - base_vals.float()
                changed_mask = deltas != 0
                if not changed_mask.any() or not torch.isfinite(deltas).all():
                    continue
                c_idx = idx[changed_mask]
                c_del = deltas[changed_mask]
                patches[b.param_name] = {
                    "mode": "sparse",
                    "indices": c_idx.to(torch.int32 if p.numel() < 2**31 else torch.int64),
                    "deltas": c_del,
                    "shape": tuple(p.shape),
                    "dtype": str(p.dtype).replace("torch.", ""),
                }
                total_changed += int(c_idx.numel())
        if not patches:
            return None
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "wsp_sparse_v3",
            "model_name": self.model_name,
            "architecture": type(self.model).__name__,
            "notes": entry.label,
            "history": [entry.label],
            "total_changed": total_changed,
            "patches": patches,
        }
        torch.save(payload, out_path)
        return str(out_path)

    def load_sparse_patch(
        self,
        patch_path: str,
        scale: float = 1.0,
        force_model_mismatch: bool = False,
        display_name: str | None = None,
    ) -> dict:
        self._require_loaded()
        if not math.isfinite(scale):
            raise ValueError("scale must be finite.")
        p = Path(patch_path)
        if not p.is_file():
            alt = self.patch_dir / _sanitize_patch_name(patch_path)
            if alt.is_file():
                p = alt
        if not p.is_file():
            raise FileNotFoundError(f"Patch file not found: {patch_path}")

        try:
            payload = torch.load(p, map_location="cpu", weights_only=True)
        except Exception as e:
            raise ValueError(f"Failed to read patch file '{p.name}': {e}") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("patches"), dict):
            raise ValueError("Invalid .wsp.pt patch format: missing 'patches' dict.")
        saved_model = payload.get("model_name")
        if saved_model and saved_model != self.model_name and not force_model_mismatch:
            raise ValueError(f"Patch was created for '{saved_model}', but '{self.model_name}' is loaded.")

        params = dict(self.model.named_parameters())
        # ATOMIC pre-validation + post-cast finiteness computation BEFORE mutating ANY parameter!
        staged = []
        with torch.no_grad():
            for pname, entry in payload["patches"].items():
                if pname not in params:
                    raise KeyError(f"Patch parameter '{pname}' missing in loaded model {self.model_name}")
                param = params[pname]
                if tuple(param.shape) != tuple(entry["shape"]):
                    raise ValueError(f"Shape mismatch on {pname}: model={tuple(param.shape)} vs patch={tuple(entry['shape'])}")
                mode = entry.get("mode", "sparse")
                deltas = entry["deltas"]
                if not torch.is_tensor(deltas):
                    raise ValueError(f"Deltas for {pname} must be a Tensor.")
                if not torch.isfinite(deltas.float()).all():
                    raise ValueError(f"Patch for {pname} contains NaN/Inf deltas; refusing to poison model.")
                if mode == "dense":
                    if tuple(deltas.shape) != tuple(param.shape):
                        raise ValueError(f"Dense delta shape mismatch on {pname}: {tuple(deltas.shape)} vs {tuple(param.shape)}")
                    orig_dense = param.data.detach().cpu().clone()
                    new_w = (orig_dense.float() + deltas.float() * scale).to(dtype=param.dtype)
                    if not torch.isfinite(new_w).all():
                        raise ValueError(f"Applying dense patch to {pname} at scale={scale} produced NaN/Inf in {param.dtype}; aborted.")
                    staged.append((pname, "dense", None, orig_dense, new_w))
                elif mode == "sparse":
                    if "indices" not in entry or not torch.is_tensor(entry["indices"]):
                        raise ValueError(f"Sparse patch for {pname} missing tensor 'indices'.")
                    idx_raw = entry["indices"]
                    if idx_raw.is_floating_point() or idx_raw.is_complex() or idx_raw.dtype == torch.bool:
                        raise ValueError(f"Sparse indices for {pname} must be an integer tensor (got {idx_raw.dtype}).")
                    idx = idx_raw.to(dtype=torch.long)
                    if idx.ndim != 1 or deltas.ndim != 1:
                        raise ValueError(f"Sparse indices and deltas for {pname} must be 1D (got ndim {idx.ndim} and {deltas.ndim}).")
                    if idx.numel() != deltas.numel():
                        raise ValueError(f"Index/delta length mismatch on {pname}: {idx.numel()} vs {deltas.numel()}")
                    if idx.numel() > 0:
                        if int(idx.min().item()) < 0 or int(idx.max().item()) >= param.numel():
                            raise IndexError(f"Out-of-bounds index in patch for {pname} (numel={param.numel()})")
                        if torch.unique(idx).numel() != idx.numel():
                            raise ValueError(f"Sparse patch for {pname} contains duplicate indices.")
                    flat = param.data.view(-1)
                    dev_idx = idx.to(device=flat.device)
                    orig_vals = flat[dev_idx].detach().cpu().clone()
                    new_vals = (orig_vals.float() + deltas.float() * scale).to(dtype=flat.dtype)
                    if not torch.isfinite(new_vals).all():
                        raise ValueError(f"Applying sparse patch to {pname} at scale={scale} produced NaN/Inf in {flat.dtype}; aborted.")
                    staged.append((pname, "sparse", idx, orig_vals, new_vals))
                else:
                    raise ValueError(f"Unknown patch mode '{mode}' for {pname}.")

            label_name = display_name or p.name
            if scale == 0.0 or not staged:
                return {
                    "ok": True,
                    "label": f"load_patch({label_name}, scale={scale}x [no-op])",
                    "applied_weights": 0,
                    "notes": payload.get("notes", ""),
                }

            backups = []
            applied = 0
            for pname, mode, idx, orig_vals, new_vals in staged:
                param = params[pname]
                if mode == "dense":
                    backups.append(SliceBackup(pname, None, orig_vals))
                    param.data.copy_(new_vals.to(device=param.device))
                    applied += int(param.numel())
                else:
                    flat = param.data.view(-1)
                    backups.append(SliceBackup(pname, idx, orig_vals))
                    flat[idx.to(device=flat.device)] = new_vals.to(device=flat.device)
                    applied += int(idx.numel())

        tag = f"load_patch({label_name}, scale={scale}x)"
        self.undo_stack.append(UndoEntry(label=tag, timestamp=time.time(), backups=backups))
        self._rebuild_orig_store()
        self._refresh_cached_status()
        return {
            "ok": True,
            "label": tag,
            "resolved_path": str(p.resolve()),
            "applied_weights": applied,
            "notes": payload.get("notes", ""),
        }

    # ==================== VIEW 5: DUAL-TEMP EVAL & TRUE SUBLAYER CARTOGRAPHER ====================

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
        add_special_tokens: bool = True,
        min_new_tokens: int | None = None,
    ) -> str:
        self._require_loaded()
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1.")
        if temperature < 0.0 or not math.isfinite(temperature):
            raise ValueError("temperature must be finite and >= 0.0.")
        enc = self._tokenize_non_empty(prompt, add_special_tokens=add_special_tokens)
        torch.manual_seed(seed)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "max_length": None,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if min_new_tokens is not None and math.isfinite(min_new_tokens) and min_new_tokens > 0:
            gen_kwargs["min_new_tokens"] = min(int(min_new_tokens), int(max_new_tokens))
        if temperature <= 0.0:
            gen_kwargs["do_sample"] = False
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9
            gen_kwargs["repetition_penalty"] = 1.12

        try:
            with torch.no_grad():
                out_ids = self.model.generate(**enc, **gen_kwargs)
        except RuntimeError as e:
            if "probability tensor contains" in str(e).lower() or "nan" in str(e).lower() or "inf" in str(e).lower():
                return "[NaN/Inf logits during sampling — undo or revert weights]"
            raise
        gen_only = out_ids[0][enc["input_ids"].shape[1]:]
        self.forward_passes += max(1, int(gen_only.numel()))
        return self.tokenizer.decode(gen_only, skip_special_tokens=True)

    def chat_reply(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 48,
        temperature: float = 0.0,
        seed: int = 42,
    ) -> dict:
        """Interactive chat turn using the model's real chat template (strict role-alternation & single-<bos> safe)."""
        self._require_loaded()
        if not messages:
            raise ValueError("Chat messages list cannot be empty.")

        system_msg = None
        conv: list[dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user")).strip()
            content = str(m.get("content", "")).strip()
            if not content:
                continue
            if role == "system" and system_msg is None and not conv:
                system_msg = {"role": "system", "content": content}
                continue
            if role not in ("user", "assistant"):
                continue
            # Coalesce consecutive same-role turns for strict Jinja templates (Gemma 3/4)
            if conv and conv[-1]["role"] == role:
                conv[-1]["content"] = f"{conv[-1]['content']}\n{content}"
            else:
                conv.append({"role": role, "content": content})

        # Keep recent window and guarantee first non-system turn is always "user"
        conv = conv[-12:]
        while conv and conv[0]["role"] != "user":
            conv.pop(0)
        if not conv or conv[-1]["role"] != "user":
            raise ValueError("Last chat message must be a non-empty user message.")
        clean_msgs = ([system_msg] if system_msg else []) + conv

        t0 = time.time()
        prompt_text = None
        used_template = False
        if getattr(self.tokenizer, "chat_template", None):
            try:
                try:
                    prompt_text = self.tokenizer.apply_chat_template(
                        clean_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                except TypeError:
                    prompt_text = self.tokenizer.apply_chat_template(
                        clean_msgs, tokenize=False, add_generation_prompt=True
                    )
                used_template = bool(prompt_text)
            except Exception:
                prompt_text = None
                used_template = False
        if not prompt_text:
            lines = [f"{m['role'].capitalize()}: {m['content']}" for m in clean_msgs]
            lines.append("Assistant:")
            prompt_text = "\n".join(lines)

        # Avoid double-<bos> when apply_chat_template already emitted bos_token,
        # and prevent instant <end_of_turn>/<eos> ghosting on token #1!
        reply = self.generate_text(
            prompt_text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=seed,
            add_special_tokens=not used_template,
            min_new_tokens=min(4, max_new_tokens),
        ).strip()
        is_empty = not bool(reply)
        return {
            "reply": reply or "(empty reply)",
            "is_empty": is_empty,
            "elapsed_s": round(time.time() - t0, 2),
            "patched": len(self.undo_stack) > 0,
            "undo_depth": len(self.undo_stack),
        }

    def dual_temp_eval(self, prompts: list[str], max_new_tokens: int = 40, stochastic_temp: float = 0.6) -> dict:
        self._require_loaded()
        t0 = time.time()
        kl_info = self.compute_baseline_kl()
        results = []
        for p in prompts:
            greedy = self.generate_text(p, max_new_tokens=max_new_tokens, temperature=0.0, seed=42)
            stoch1 = self.generate_text(p, max_new_tokens=max_new_tokens, temperature=stochastic_temp, seed=42)
            stoch2 = self.generate_text(p, max_new_tokens=max_new_tokens, temperature=stochastic_temp, seed=1337)
            item = {
                "prompt": p,
                "temp0": greedy,
                "temp_stoch_s1": stoch1,
                "temp_stoch_s2": stoch2,
            }
            cache_key = (p, max_new_tokens, round(stochastic_temp, 4))
            if not self.undo_stack:
                self._baseline_eval_cache[cache_key] = dict(item)
            elif cache_key in self._baseline_eval_cache:
                base = self._baseline_eval_cache[cache_key]
                item["baseline_temp0"] = base["temp0"]
                item["baseline_stoch_s1"] = base["temp_stoch_s1"]
                item["changed_temp0"] = (greedy != base["temp0"])
                item["changed_stoch"] = (stoch1 != base["temp_stoch_s1"])
            results.append(item)

        return {
            "patched": len(self.undo_stack) > 0,
            "kl": kl_info,
            "stochastic_temp": stochastic_temp,
            "elapsed_s": round(time.time() - t0, 2),
            "results": results,
        }

    def cartograph(
        self,
        good_prompt: str,
        bad_prompt: str,
        target_token: str | None = None,
        top_candidates: int = 8,
        progress_cb: Callable[[str, int, int, str], None] | None = None,
    ) -> dict:
        """
        True 2-Stage Sublayer Auto-Circuit Cartographer:
        Stage 1: Ranks sublayers (MLP & Mixer) by normalized relative L2 difference
                 ||gv - bv|| / (||gv|| + ||bv|| + 1e-6) — bounded [0, 1], immune to depth norm growth,
                 scores dead 0-vs-0 sublayers as 0.0 (never #1), and captures both direction and scale changes.
        Stage 2: Causally patches each shortlisted sublayer output from good -> bad.
        """
        self._require_loaded()
        if top_candidates < 1:
            raise ValueError("top_candidates must be >= 1.")
        t0 = time.time()

        enc_good = self._tokenize_non_empty(good_prompt)
        enc_bad = self._tokenize_non_empty(bad_prompt)

        def _capture_sublayer_outputs(enc):
            caps: dict[tuple[int, str], torch.Tensor] = {}
            hooks = []
            for i in range(len(self.layers)):
                sub = self._get_layer_submodules(i)
                targets = [("mlp", sub["mlp_mod"]), (sub["mixer_kind"], sub["mixer_mod"])]
                if sub.get("pli_mod") is not None:
                    targets.append(("pli", sub["pli_mod"]))
                for comp_name, mod in targets:
                    if mod is None:
                        continue
                    def _hook(m, inp, out, key=(i, comp_name)):
                        t = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(t) and t.ndim == 3:
                            caps[key] = t[0, -1, :].detach().clone()
                    hooks.append(mod.register_forward_hook(_hook))
            try:
                with torch.no_grad():
                    out = self.model(**enc)
                    self.forward_passes += 1
            finally:
                for h in hooks:
                    h.remove()
            return out.logits[0, -1, :].float().cpu(), caps

        logits_good, caps_good = _capture_sublayer_outputs(enc_good)
        logits_bad, caps_bad = _capture_sublayer_outputs(enc_bad)

        token_warn = None
        if target_token:
            tids = self.tokenizer.encode(target_token, add_special_tokens=False)
            if len(tids) > 1:
                token_warn = f"target_token {target_token!r} encoded to {len(tids)} tokens; using first token {self.tokenizer.decode([tids[0]])!r}."
            target_id = tids[0] if tids else int(torch.argmax(logits_good).item())
        else:
            target_id = int(torch.argmax(logits_good).item())

        bad_top_id = int(torch.argmax(logits_bad).item())
        base_gap = float((logits_good[target_id] - logits_bad[target_id]).item())
        bad_logit = float(logits_bad[target_id].item())

        # Stage 1: Normalized relative L2 diff (dead 0-vs-0 scores 0.0; skips NaN/Inf cleanly)
        stage1 = []
        for key, gv in caps_good.items():
            if key not in caps_bad:
                continue
            bv = caps_bad[key]
            g_f, b_f = gv.float(), bv.float()
            if not (torch.isfinite(g_f).all() and torch.isfinite(b_f).all()):
                continue
            denom = float(g_f.norm().item() + b_f.norm().item())
            rel_diff = float((g_f - b_f).norm().item() / (denom + 1e-6)) if denom > 1e-8 else 0.0
            stage1.append((key, rel_diff, gv))

        stage1.sort(key=lambda x: x[1], reverse=True)
        shortlist = stage1[: min(top_candidates, len(stage1))]

        # Stage 2: Causal sublayer patching
        causal_rows = []
        n_short = max(1, len(shortlist))
        for step_i, ((layer_idx, comp_name), rel_diff, good_vec) in enumerate(shortlist, start=1):
            if progress_cb:
                progress_cb("cartograph", step_i, n_short, f"Testing causal layer L{layer_idx:02d}.{comp_name} ({step_i}/{n_short})")
            sub = self._get_layer_submodules(layer_idx)
            if comp_name == "mlp":
                mod = sub["mlp_mod"]
            elif comp_name == "pli":
                mod = sub.get("pli_mod")
            else:
                mod = sub["mixer_mod"]
            if mod is None:
                continue

            def _patch_hook(m, inp, out, gvec=good_vec):
                if isinstance(out, tuple):
                    hs = out[0].clone()
                    hs[0, -1, :] = gvec.to(device=hs.device, dtype=hs.dtype)
                    return (hs,) + out[1:]
                hs = out.clone()
                hs[0, -1, :] = gvec.to(device=hs.device, dtype=hs.dtype)
                return hs

            h = mod.register_forward_hook(_patch_hook)
            try:
                with torch.no_grad():
                    patched_logits = self.model(**enc_bad).logits[0, -1, :].float().cpu()
                    self.forward_passes += 1
            finally:
                h.remove()

            new_logit = float(patched_logits[target_id].item())
            delta_logit = new_logit - bad_logit
            recovery_pct = (delta_logit / base_gap * 100.0) if (math.isfinite(base_gap) and abs(base_gap) > 1e-6) else 0.0
            top1_str = repr(self.tokenizer.decode([int(torch.argmax(patched_logits).item())])) if torch.isfinite(patched_logits).all() else "NaN"
            causal_rows.append({
                "layer": layer_idx,
                "component": comp_name,
                "target": f"L{layer_idx:02d}.{comp_name}",
                "rel_diff": _safe_float(rel_diff, 4),
                "logit_delta": _safe_float(delta_logit, 4),
                "recovery_pct": _safe_float(recovery_pct, 2),
                "patched_top1": top1_str,
            })

        causal_rows.sort(
            key=lambda r: (r["logit_delta"] is not None, r["logit_delta"] if r["logit_delta"] is not None else -1e9),
            reverse=True,
        )
        return {
            "good_prompt": good_prompt,
            "bad_prompt": bad_prompt,
            "target_token": repr(self.tokenizer.decode([target_id])),
            "target_warning": token_warn,
            "bad_top1": repr(self.tokenizer.decode([bad_top_id])),
            "good_vs_bad_logit_gap": _safe_float(base_gap, 4),
            "stage1_scanned_sublayers": len(stage1),
            "stage2_patched_sublayers": len(causal_rows),
            "elapsed_s": round(time.time() - t0, 3),
            "causal_ranking": causal_rows,
        }
