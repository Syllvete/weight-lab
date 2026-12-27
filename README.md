# WEIGHT.LAB

**Interactive Weight-Space Programming (WSP) & Mechanistic Interpretability Lab for Local LLMs**

![WEIGHT.LAB 3D Neural Orb boosting the "pirate" concept in Gemma-3-270M with live before/after chat](assets/pirate-showcase.png)

> **Try this exact 3-click demo yourself (no system prompt, no prompt tricks, 100% reproducible on CPU):**
> 1. Load `google/gemma-3-270m-it` and ask in **CHAT**: *"Say hello and tell me how your day is going in one sentence."* -> Original reply: `"Hello! I'm ready to help you with anything you need."`
> 2. Click **CONCEPT**, type `pirate`, click **MAP**, then click **BOOST "pirate"** (edits layers `L6` to `L13` in RAM while keeping fluency intact).
> 3. Click **NEW** in **CHAT** and ask the exact same question -> Edited brain reply: **`"Ahoy there, matey! Game on! ☀️"`** (and follow up with *"What should we do for fun tonight?"* -> **`"Ahoy there, matey! 🍹 Get ready for some grub and a good laugh! 🍔🍕🍻"`**). Hit **UNDO** anytime to snap right back to the original weights.
>
> *(Bonus 1-click demo: in **PROMPT** mode with `"The capital of France is"`, hit **ERASE CONCEPT** and ask in **CHAT** "What is the capital of France?" -> flips straight from `Paris` to `The capital of France is **Tokyo**.`)*

> **Work in Progress / Early Release (Contributors Welcome!)**
> WEIGHT.LAB is an active, experimental open-source Weight-Space Programming tool. Directly editing neural network weights on small local language models is still wild territory. Things can break, models can act weird when pushed too far, and there is plenty left to improve. Bug reports, UI/UX tweaks, new architecture support, interpretability ideas, and pull requests are very welcome.

---

## What is WEIGHT.LAB?

Most AI apps only let you talk to a model by typing prompts. **WEIGHT.LAB is a local Weight-Space Programming (WSP) workbench that lets you open up an open-weight LLM's brain, inspect which neurons fire for a concept, and edit its weights directly in real time**, with no fine-tuning, no backpropagation, no cloud GPUs, and without ever touching your original `.safetensors` files.

Built for hands-on **mechanistic interpretability**, **model editing**, **concept steering**, **directional ablation (abliteration)**, **Logit Lens**, and **causal tracing** right on your PC:

1. **See the model think in 3D:** Every ring on the 3D orb is a layer of the neural network, shaped from that model's actual weights. Bright diamonds (`◆`) show which neurons are firing right now.
2. **Map any idea inside the model:** Switch to **CONCEPT** mode, type a word like `happy`, `pirate`, `anger`, or `formal`, and WEIGHT.LAB finds the exact layers and neurons encoding that idea.
3. **Edit weights directly and undo safely:** Boost a concept, erase a concept direction, or click individual neurons (`Shift+Click` to select a cluster) and drag the strength slider. Every edit stays reversible in RAM with live health tracking (`MIND HEALTH`) and checkpoint rollback.
4. **Chat with the edited brain right away:** Open the **CHAT** drawer to see how your edits actually changed the model's personality or answers. You can set a **System Prompt**, adjust **Temperature**, and switch between saved **Chat History** threads.
5. **Save tiny patches or export a new model:** Save just the weight changes as a tiny `.wsp.pt` patch file (usually a few kilobytes) to share or reload later, or export a brand-new standalone `.safetensors` Hugging Face model copy with your edits baked in.
6. **Optional AI Co-Pilot & External Agents (MCP):** Want another model (OpenAI, Gemini, Anthropic, OpenRouter, or local Ollama) to help inspect and tune a local model with you? Connect an API key in **SETTINGS → API / CO-PILOT** (the Co-Pilot tab stays hidden until verified), or hook up Claude Desktop, Cursor, or Antigravity via **Code Mode MCP**.

Everything runs **100% offline by default** once you have a local `.safetensors` model folder.

---

## Quick Start (Windows 10 / 11)

It really is one click. You only need **Windows 10 or 11 (x64)** and **Python 3.10+** (installed with "Add Python to PATH"). No GPU required if you start with a tiny model.

### 1. Double-click `launch.bat`
Download or clone this repo, then double-click **`launch.bat`**.

On the first run, it automatically creates a local `.venv`, installs PyTorch and dependencies, starts the local server on `http://127.0.0.1:8742`, and opens the 3D UI in your browser. Every run after that skips install and boots in a few seconds.

*(Optional: if you prefer PowerShell and already have a folder of `.safetensors` models)*
```powershell
.\launch.bat -ModelsDir "D:\MyModels\Safetensors" -Preload "Qwen3-0.6B"
```

### 2. Grab a Super-Small Starter Model
If you don't have a local model yet, WEIGHT.LAB opens the **Models** popup automatically (or click **`+ ADD`** in the top bar). Pick any tiny starter model below and click **DOWNLOAD** (it pulls `.safetensors` + tokenizer only, skipping duplicate formats):

| Starter Model | Size | Access | Why it's great for tinkering |
| :--- | :--- | :--- | :--- |
| **`google/gemma-3-270m-it`** | ~0.58 GB | Free `HF_TOKEN` | Ultra-fast even on a laptop CPU; great for rapid concept surgery loops |
| **`LiquidAI/LFM2.5-350M-Instruct`** | ~0.70 GB | Ungated (no token) | Tiny, fast hybrid conv+attention model; easiest zero-account start |
| **`Qwen/Qwen3-0.6B`** | ~1.20 GB | Ungated (no token) | Smart for its size, clean standard transformer layers, runs nicely on CPU |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | ~1.00 GB | Ungated (no token) | Classic compact instruct model that responds cleanly to weight edits |

Already have local `.safetensors` model folders on disk? Just paste the folder path in **SETTINGS → MODELS** and click **ADD PATH**.

---

## Everyday Guide

### Selecting & Editing Neurons
- **Click** any glowing diamond (`◆`) to select that single neuron (clicking another switches selection; clicking the same one deselects).
- **`Shift + Click`** (rebindable to `Ctrl` or `Alt` in **SETTINGS → KEYBINDS**) to build a multi-neuron cluster.
- **`GRAB CIRCUIT`** / **`GRAB ALL "<concept>"`** grabs the strongest matching neurons automatically.
- **Slider feel tip:** The strength slider is **absolute vs. the original weight** (`100%` = original, `0%` = turned off, `-100%` = inverted, `250%` = 2.5x boosted).
  - **Gentle zone (`50%` to `160%`):** Keeps sentences coherent while shifting behavior.
  - **Extreme zone (`-100%` or `>200%`):** Fun for stress-testing, though on tiny models (270M to 600M) it can cause loops or gibberish. Watch **`MIND HEALTH`** and hit **`UNDO`** if it turns `DAMAGED` or `BROKEN`.

### Live Chat, System Prompt, Temperature & Chat History
- Open **`CHAT`** in the top-right header (or press `C`).
- **`SYS`**: Adjust **Temperature** (`0.0` deterministic greedy decoding up to `1.5` creative; try `0.6` to `0.8` if a small edited model starts repeating itself) and set a persistent **System Prompt** per model.
- **`CHATS`**: Browse, reopen, or delete past conversations saved on disk (`_chats/`). Clicking **`NEW`** starts a fresh chat while keeping your previous thread saved.

### Checkpoints, Undo & Per-Model History
- Click **`EDITS`** in the top-right HUD to open the per-model History popover.
- **Active Checkpoints (`01..N`):** Click **`REVERT HERE`** on any earlier step (or `00 · Clean Baseline`) to jump right back to that state in RAM.
- **Saved Across Sessions:** Past edits persist on disk (`_history/<model>.json`) across restarts. Use **`RESTORE`** to reset to a clean baseline and re-apply that edit cleanly, or **`APPLY`** to stack it onto your current weights.

### Exporting & Importing Your Work
Click **`EXPORT`** in the bottom-right dock:
- **`PATCH (.WSP.PT)` tab:** Save only the sparse weight deltas as a tiny `.wsp.pt` file, download it right in your browser, or upload/import any `.wsp.pt` patch onto the loaded model.
- **`FULL MODEL COPY` tab:** Writes a brand-new standalone Hugging Face folder (`.safetensors` + config + tokenizer) with your modified weights permanently baked in. Your original checkpoint is never touched.

### Hardware & Keybinds
- **`SETTINGS → HARDWARE`:** Detects your CPU threads, NVIDIA CUDA GPUs (with VRAM), Apple MPS, and Intel XPU. Pick a device, precision (`bfloat16` / `float16` / `float32`), and CPU thread count, then click **`APPLY & RELOAD MODEL`**.
- **`SETTINGS → KEYBINDS`:** Rebind your multi-select modifier (`Shift` / `Ctrl` / `Alt`) and global keyboard shortcuts (`C` chat, `M` concept mode, `G` grab circuit, `Ctrl+Z` undo, `Ctrl+Enter` apply, `/` focus prompt, `,` settings).

---

## Technical Deep Dive

### Why Unquantized `.safetensors`?
Quantized formats like GGUF pack weights into compressed integer blocks built for fast inference, not reversible tensor-level math. WEIGHT.LAB operates on raw PyTorch `nn.Linear` parameter tensors (`bfloat16` / `float16` / `float32`), enabling exact rank-1 directional ablation, column/row scaling, attention head surgery, SVD inspection, and sparse delta serialization (`.wsp.pt`) against untouched baseline tensors.

### Supported Model Architectures
WEIGHT.LAB dynamically discovers transformer block lists, MLP down-projections, and attention output projections across standard Hugging Face Causal LM families (dense `nn.Linear` layers):
- **Gemma 2 / 3 / 4** (`google/gemma-3-270m-it`, etc.)
- **Qwen 2.5 / 3 / 3.5** (`Qwen/Qwen3-0.6B`, `Qwen/Qwen2.5-0.5B-Instruct`, etc.)
- **LiquidAI LFM 2.5** (`LiquidAI/LFM2.5-350M-Instruct`, hybrid conv + attention)
- **Llama 3 / SmolLM / Mistral / DeepSeek (dense) / Phi-3 & Phi-4 / OLMo / GPT-NeoX**

*(Note: Quantized 4-bit/8-bit weights, `Conv1D` GPT-2 wrappers, and routed MoE experts are not yet first-class targets. PRs welcome!)*

### Interpretability & Surgery Primitives (`ops.py`)
1. **3D Weight-Sculpted Neural Orb:** Computes a deterministic geometric fingerprint (`shape_signature`) from each layer's weight norms, spectral ratios, and skewness so every model family forms a distinct 3D manifold. Real-time activations map onto 48-node latitude rings per layer.
2. **Contrastive Concept Mapping (`POST /map_concept`):** Runs 6 paired positive/negative contextual sentences (`12` forward passes with live progress streaming) to extract a unit residual concept direction $v_\ell$ per layer, projects $v_\ell$ through `lm_head` to verify semantic alignment (`decoded_positive` / `decoded_opposite`), and scores selective MLP neuron circuits via `down_proj` alignment × contrastive firing gap.
3. **Dual-Subspace Directional Surgery (`POST /steer_concept` & `POST /erase_concept`):**
   - **Erase:** Orthogonalizes both MLP `down_proj` and Attention `o_proj` output matrices against $v_\ell$:
     $$W' = W - \alpha \, v_\ell (v_\ell^\top W)$$
   - **Boost:** Amplifies the $v_\ell$-aligned output subspace across the top causal layers.
4. **Causal Tracing (`POST /cartograph`):** Performs activation patching from clean to corrupt runs across candidate layers and components (`mlp`, `mixer`, `pli`) to rank percentage recovery of the target token probability.
5. **Logit Lens & KL Health Guard (`POST /lens`, `GET /kl`):** Decodes intermediate residual streams through the final norm + unembedding matrix, and measures mean/max KL divergence against cached baseline logits over a fixed neutral calibration suite to flag `HEALTHY` / `SHIFTED` / `DAMAGED` / `BROKEN`.
6. **Reversible Checkpoint Stack & Sparse Deltas (`POST /undo_to/{step}`, `.wsp.pt`):** Every surgery step records exact pre-edit tensor snapshots on an undo stack in RAM. Saving a `.wsp.pt` patch stores only non-zero coordinate-value diffs relative to the pristine baseline weights.

### Cloudflare-Style Code Mode MCP & Subprocess Sandbox
Instead of flooding an agent's context window with 25 rigid tool schemas, WEIGHT.LAB exposes **3 compact Code Mode tools** shared across both the external stdio MCP server (`mcp_server.py`) and the built-in Co-Pilot (`copilot.py`):

| Tool | Purpose |
| :--- | :--- |
| `wsp_status` | Live snapshot of loaded model, device, health, active edits, and progress |
| `wsp_search` | On-demand keyword lookup into the compact `wsp` Python SDK reference |
| `wsp_execute` | Runs multi-step Python scripts against the `wsp` proxy inside an isolated sandbox |

**Security & Isolation (`code_mode.py`, `weightd.py`):**
- `wsp_execute` validates every script with a strict AST allowlist (blocking dunder attributes, `eval`/`exec`, `ast.MatchClass`, imports, format-string escapes, and mutable module leaks) and executes inside a **separate killable child subprocess** with a stripped environment (zero API keys or `HF_TOKEN` exposed) and hard timeout termination.
- `weightd.py` enforces a strict `Host` & `Origin` loopback middleware against DNS rebinding and cross-site browser requests.

### Connecting External MCP Clients
Open **`SETTINGS → MCP / SKILL`** inside the Web UI to copy your ready-to-paste client JSON, or configure manually:

```json
{
  "mcpServers": {
    "weight-lab": {
      "command": "C:\\path\\to\\weight-lab\\.venv\\Scripts\\python.exe",
      "args": ["C:\\path\\to\\weight-lab\\mcp_server.py"],
      "env": {
        "WSP_URL": "http://127.0.0.1:8742"
      }
    }
  }
}
```

A portable agent skill file is included at [`skills/weight-lab/SKILL.md`](skills/weight-lab/SKILL.md).

### CLI Usage (`wsp_cli.py`)
```powershell
python wsp_cli.py status
python wsp_cli.py models
python wsp_cli.py map "pirate"
python wsp_cli.py steer --strength 1.2
python wsp_cli.py eval "Tell me about the ocean."
python wsp_cli.py history
python wsp_cli.py undo
python wsp_cli.py save pirate_v1
```

---

## Project Layout

```text
weight-lab/
├── weightd.py           # FastAPI persistent model worker & REST API
├── ops.py               # PyTorch Weight-Space Programming engine
├── store.py             # Thread-safe local config, per-model history & chat stores
├── code_mode.py         # WspClient SDK + isolated subprocess sandbox
├── copilot.py           # Universal OpenAI-compat / Gemini / Anthropic Co-Pilot
├── mcp_server.py        # Pure-stdlib JSON-RPC 2.0 Code Mode MCP server
├── wsp_cli.py           # Rich terminal CLI client
├── web/                 # 3D Neural Orb Web UI (vanilla HTML/CSS/Canvas)
├── skills/weight-lab/   # Portable Agent Skill (SKILL.md)
├── setup.ps1            # Windows 10/11 virtual environment installer
└── launch.bat           # One-click launcher
```

Runtime state (`config.json`, `models/`, `_patches/`, `_history/`, `_chats/`) is strictly gitignored and stays 100% local on your machine.

---

## Contributing & Roadmap

Because WEIGHT.LAB is an early work in progress, contributions of any size help a lot! High-impact areas where help is especially welcome:
- **Linux & macOS packaging:** Shell equivalents of `setup.ps1` / `launch.bat` and MPS testing on Apple Silicon.
- **Broader architecture support:** Native MoE router/expert inspection, LoRA adapter export (`.safetensors` PEFT format), and GPT-2 `Conv1D` adapters.
- **Interpretability upgrades:** Sparse Autoencoder (SAE) feature overlays, multi-token activation patching, and automated refusal/abliteration evaluation suites.
- **Performance & UX:** WebGL / instanced 3D orb acceleration for huge layer counts (70+ layers), faster batched concept mapping, and streaming chat tokens.

Open an issue or submit a PR. Feedback and wild ideas are welcome!

## License

MIT (see [LICENSE](LICENSE)).

<sub>Keywords: Weight-Space Programming, WSP, weight space programming, mechanistic interpretability, neural network weight editing, local LLM surgery, concept steering, directional ablation, abliteration, Logit Lens, causal tracing, activation patching, safetensors, PyTorch, Gemma 3, Qwen 3, LFM 2.5, Model Context Protocol, MCP.</sub>
