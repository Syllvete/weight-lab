---
name: weight-lab
description: Inspect, visualize, and perform zero-backprop reversible Weight-Space Programming (WSP) on local open-weight `.safetensors` language models using the WEIGHT.LAB worker (`weightd.py`), Code Mode MCP (`mcp_server.py`), or CLI (`wsp_cli.py`). Use whenever mapping concepts, inspecting neurons/Logit Lens/SVD, running causal sublayer cartography, boosting or dual-erasing concepts, patching weights with baseline-relative `set_scale`, evaluating KL health, or saving `.wsp.pt` patches.
---

# WEIGHT.LAB — Weight-Space Programming Agent Skill

Use this skill to perform **offline, reversible Weight-Space Programming** on local Hugging Face `.safetensors` Causal LMs while keeping the live 3D Neural Orb UI (`http://127.0.0.1:8742/`) synced in real time.

## Quick Setup
- Ensure the WEIGHT.LAB worker is running (`launch.bat` or `python weightd.py --port 8742`).
- Default worker URL: `http://127.0.0.1:8742` (override via `WSP_URL` env var).
- Local models live in `./models` or any directory added via Settings / `WSP_MODELS_DIR`.

## Preferred Mode: Code Mode (MCP or CLI `exec`)
When connected via `mcp_server.py` (or `python wsp_cli.py exec "..."`), use the 3-tool Cloudflare Code Mode pattern:
1. `wsp_status` — check loaded model, layer mixer types (`attn`, `linear_attn`, `conv`), active edits, and neutral KL.
2. `wsp_search(query)` — look up exact `wsp.*` Python SDK methods on demand.
3. `wsp_execute(code)` — run multi-step inspect → edit → verify → undo loops in a single call with pre-bound `wsp`, `math`, and `json`.

Example Code Mode surgery loop:
```python
m = wsp.map_concept("pirate", opposite="neutral")
print("peaks:", m["peak_layers"], "encodes:", m["decoded_positive"])
wsp.steer(strength=1.0)
kl = wsp.kl()
reply = wsp.chat("Hello! Tell me about the ocean.")
if kl["nan_detected"] or (kl["mean_kl"] or 0) >= 1.5:
    wsp.undo()
result = {"kl": kl["mean_kl"], "reply": reply["reply"]}
```

## CLI Quick Reference (`python wsp_cli.py ...`)
- `models` / `download <owner/repo> [--token ...]` / `load <model>`
- `status` / `kl` / `history` / `replay <entry_id>`
- `scan "<prompt_a>" [--vs "<prompt_b>"] [--top-k 24]`
- `lens "<prompt>" [--top-k 4]`
- `weights <layer> [--param mlp.down_proj.weight] [--svd-k 16]`
- `cartograph --good "<p1>" --bad "<p2>" [--target "<tok>"] [--top 6]`
- `map "<concept>" [--opposite "<opp>"] [--top-k 64]`
- `steer --strength <+1.0|-1.15> [--layers 6-13]` (`+` = universal-manifold boost, `-` = dual-sublayer MLP + attention erase)
- `erase --good "<p1>" --bad "<p2>" [--strength 1.5]`
- `patch set_scale <param> --cols <idx> --factor <f>` (idempotent vs original baseline; also supports `scale`, `zero`, `shift`, `project_out`, `add_delta`)
- `chat "<message>" [--max-tokens 48] [--temp 0.0]`
- `eval "<p1>" "<p2>" [--temp 0.6]`
- `undo` / `reset` / `save <name>` / `apply <path>`

## Architecture Rules
- Always check `status` / `weights <layer>` before patching raw parameter names:
  - **Llama / Qwen 2.5 / Qwen 3 / Gemma 3 / Mistral / Phi-3/4:** `L{i}.mlp.down_proj.weight`, `L{i}.self_attn.o_proj.weight`
  - **LFM 2.5 (hybrid):** `L{i}.feed_forward.w2.weight` (`L{i}.mlp.down_proj.weight` auto-aliases), `self_attn.out_proj.weight`, `conv.out_proj.weight` (no heads)
  - **Qwen 3.5 (hybrid):** `self_attn.o_proj.weight` + `linear_attn.out_proj.weight` (do not pass `--head` to `in_proj_qkv.weight`)
  - **Gemma 4:** `model.language_model.layers`, heterogeneous sliding/global heads, plus per-layer input sublayer (`pli`)
- **QK-Norm warning:** On Gemma 3/4 and Qwen 3/3.5, ablate heads via **`o_proj` / `out_proj`**, not `q_proj` / `k_proj`.
- **Health Gate:** Always check `kl` (`< 0.06` healthy, `0.06–1.5` shifted/fluent, `>= 1.5` or `nan_detected` damaged) and verify real `chat` output before keeping any edit.
