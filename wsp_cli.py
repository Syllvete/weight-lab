"""Command-line client for the WEIGHT.LAB worker daemon."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from code_mode import DEFAULT_WORKER_URL, WspClient, execute_code, search_sdk_docs


def _parse_int_list(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: list[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            lo, hi = int(a), int(b)
            if hi < lo:
                raise ValueError(f"Invalid range '{p}'")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(p))
    return out


def _parse_vector(spec: str | None) -> list[float] | None:
    if not spec:
        return None
    s = spec.strip()
    if s.startswith("@"):
        data = json.loads(Path(s[1:]).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Vector JSON file must contain a list of floats.")
        return [float(x) for x in data]
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _emit(data: Any, as_json: bool) -> None:
    if as_json or isinstance(data, (dict, list)):
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(data)


def main() -> None:
    parser = argparse.ArgumentParser(prog="wsp", description="WEIGHT.LAB CLI client")
    parser.add_argument("--url", default=os.environ.get("WSP_URL", DEFAULT_WORKER_URL), help="Worker URL")
    parser.add_argument("--json", action="store_true", help="Print raw JSON output")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="List available local safetensors models")
    sub.add_parser("status", help="Show loaded model and edit status")
    sub.add_parser("kl", help="Check baseline KL divergence health")
    sub.add_parser("history", help="Show active and persistent per-model edit history")
    sub.add_parser("undo", help="Undo last edit step")
    sub.add_parser("reset", help="Revert all edits back to baseline")

    p_dl = sub.add_parser("download", help="Download a safetensors model from Hugging Face")
    p_dl.add_argument("repo_id", help="Hugging Face repo ID (e.g. Qwen/Qwen2.5-0.5B-Instruct)")
    p_dl.add_argument("--token", default=None, help="Optional HF_TOKEN for gated repos")

    p_load = sub.add_parser("load", help="Load a local model into the worker")
    p_load.add_argument("model")
    p_load.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"])
    p_load.add_argument("--device", default=None, help="Device override (auto, cpu, cuda:0, mps, xpu:0)")

    p_scan = sub.add_parser("scan", help="Scan neuron activations and top next tokens")
    p_scan.add_argument("prompt_a")
    p_scan.add_argument("--vs", dest="prompt_b", default=None)
    p_scan.add_argument("--top-k", type=int, default=24)

    p_lens = sub.add_parser("lens", help="Run exact Logit Lens across all layers")
    p_lens.add_argument("prompt")
    p_lens.add_argument("--top-k", type=int, default=4)

    p_w = sub.add_parser("weights", help="Inspect layer weight norms, outliers, and SVD spectrum")
    p_w.add_argument("layer", type=int)
    p_w.add_argument("--param", default="mlp.down_proj.weight")
    p_w.add_argument("--svd-k", type=int, default=16)

    p_c = sub.add_parser("cartograph", help="2-stage causal sublayer patching")
    p_c.add_argument("--good", required=True)
    p_c.add_argument("--bad", required=True)
    p_c.add_argument("--target", default=None)
    p_c.add_argument("--top", type=int, default=6)

    p_map = sub.add_parser("map", help="Map a concept across 6 contexts")
    p_map.add_argument("concept")
    p_map.add_argument("--opposite", default=None)
    p_map.add_argument("--top-k", type=int, default=64)

    p_steer = sub.add_parser("steer", help="Boost (>0) or dual-erase (<0) the last mapped concept")
    p_steer.add_argument("--strength", type=float, default=1.0)
    p_steer.add_argument("--layers", default=None, help="Optional layer indices/ranges (e.g. 6-13)")

    p_erase = sub.add_parser("erase", help="Erase a contrastive prompt direction")
    p_erase.add_argument("--good", required=True)
    p_erase.add_argument("--bad", required=True)
    p_erase.add_argument("--layer", type=int, default=None)
    p_erase.add_argument("--strength", type=float, default=1.5)
    p_erase.add_argument("--num-layers", type=int, default=3)

    p_patch = sub.add_parser("patch", help="Apply a surgical weight patch")
    p_patch.add_argument("op", choices=["set_scale", "scale", "zero", "shift", "project_out", "add_delta"])
    p_patch.add_argument("param")
    p_patch.add_argument("--factor", type=float, default=1.0)
    p_patch.add_argument("--delta", type=float, default=0.0)
    p_patch.add_argument("--rows", default=None)
    p_patch.add_argument("--cols", default=None)
    p_patch.add_argument("--head", type=int, default=None)
    p_patch.add_argument("--layer", type=int, default=None)
    p_patch.add_argument("--vector", default=None)
    p_patch.add_argument("--side", default="auto", choices=["auto", "in", "out"])
    p_patch.add_argument("--label", default=None)

    p_chat = sub.add_parser("chat", help="Send a chat message to the loaded target model")
    p_chat.add_argument("message")
    p_chat.add_argument("--max-tokens", type=int, default=48)
    p_chat.add_argument("--temp", type=float, default=0.0)

    p_eval = sub.add_parser("eval", help="Dual-temp evaluation + KL health gate")
    p_eval.add_argument("prompts", nargs="+")
    p_eval.add_argument("--max-tokens", type=int, default=40)
    p_eval.add_argument("--temp", type=float, default=0.6)

    p_save = sub.add_parser("save", help="Save edited weights as a .wsp.pt patch")
    p_save.add_argument("filename")
    p_save.add_argument("--notes", default="")

    p_apply = sub.add_parser("apply", help="Load a saved .wsp.pt patch")
    p_apply.add_argument("path")
    p_apply.add_argument("--scale", type=float, default=1.0)
    p_apply.add_argument("--force-model-mismatch", action="store_true")

    p_replay = sub.add_parser("replay", help="Re-apply a persistent history entry by ID")
    p_replay.add_argument("entry_id")

    p_exec = sub.add_parser("exec", help="Run a Code Mode Python snippet with `wsp` pre-bound")
    p_exec.add_argument("code")

    p_docs = sub.add_parser("docs", help="Search Code Mode Python SDK docs")
    p_docs.add_argument("query", nargs="?", default="")

    args = parser.parse_args()
    wsp = WspClient(base_url=args.url)

    try:
        if args.cmd == "models":
            _emit(wsp.models(), args.json)
        elif args.cmd == "status":
            _emit(wsp.status(), args.json)
        elif args.cmd == "kl":
            _emit(wsp.kl(), args.json)
        elif args.cmd == "history":
            _emit(wsp.history(), args.json)
        elif args.cmd == "undo":
            _emit(wsp.undo(), args.json)
        elif args.cmd == "reset":
            _emit(wsp.reset(), args.json)
        elif args.cmd == "download":
            with httpx.Client(timeout=600.0) as client:
                r = client.post(f"{args.url.rstrip('/')}/models/download", json={"repo_id": args.repo_id, "hf_token": args.token})
                if r.status_code >= 400:
                    raise RuntimeError(r.text)
                _emit(r.json(), args.json)
        elif args.cmd == "load":
            _emit(wsp.load(args.model, args.dtype, args.device), args.json)
        elif args.cmd == "scan":
            _emit(wsp.scan(args.prompt_a, args.prompt_b, top_k=args.top_k), args.json)
        elif args.cmd == "lens":
            _emit(wsp.lens(args.prompt, top_k=args.top_k), args.json)
        elif args.cmd == "weights":
            _emit(wsp.weights(args.layer, args.param, svd_k=args.svd_k), args.json)
        elif args.cmd == "cartograph":
            _emit(wsp.cartograph(args.good, args.bad, args.target, args.top), args.json)
        elif args.cmd == "map":
            _emit(wsp.map_concept(args.concept, args.opposite, args.top_k), args.json)
        elif args.cmd == "steer":
            _emit(wsp.steer(args.strength, _parse_int_list(args.layers)), args.json)
        elif args.cmd == "erase":
            _emit(wsp.erase_prompt(args.good, args.bad, args.layer, args.strength, args.num_layers), args.json)
        elif args.cmd == "patch":
            _emit(
                wsp.patch(
                    args.op,
                    args.param,
                    factor=args.factor,
                    delta=args.delta,
                    rows=_parse_int_list(args.rows),
                    cols=_parse_int_list(args.cols),
                    head_idx=args.head,
                    layer_idx=args.layer,
                    vector=_parse_vector(args.vector),
                    side=args.side,
                    label=args.label,
                ),
                args.json,
            )
        elif args.cmd == "chat":
            _emit(wsp.chat(args.message, args.max_tokens, args.temp), args.json)
        elif args.cmd == "eval":
            _emit(wsp.eval(args.prompts, args.max_tokens, args.temp), args.json)
        elif args.cmd == "save":
            _emit(wsp.save_patch(args.filename, args.notes), args.json)
        elif args.cmd == "apply":
            _emit(wsp.load_patch(args.path, args.scale, args.force_model_mismatch), args.json)
        elif args.cmd == "replay":
            _emit(wsp.replay_history(args.entry_id), args.json)
        elif args.cmd == "exec":
            _emit(execute_code(args.code, wsp), args.json)
        elif args.cmd == "docs":
            print(search_sdk_docs(args.query))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
