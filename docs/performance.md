# LocalForge-AI 2.0 Performance Guide

Target hardware for this guide: **4 GB VRAM (RTX 3050 Laptop), 16 GB RAM, Ryzen 7 5800H**.

## 1. Why the default model felt slow

A local model runs at two very different speeds depending on whether its weights fit in VRAM:

| Model | Weights | GPU placement | Generation |
|---|---|---|---|
| `qwen2.5-coder:7b` (Q4_K_M) | 4.7 GB | 55% CPU / 45% GPU | **6.2 tok/s** |
| `qwen2.5-coder:7b-instruct-q3_K_M` | 3.6 GB | 43% CPU / 57% GPU | **16.6 tok/s** |
| `qwen3:4b` (`think=false`) | 2.5 GB | 28% CPU / 72% GPU | **32.7 tok/s** |
| `qwen2.5-coder:3b` (Q4_K_M) | 1.9 GB | **100% GPU** | **70.7 tok/s** |

Measured with `scripts/benchmark_models.py` at `num_ctx=4096`. Anything that does not fit
VRAM is offloaded to the CPU and generation collapses by 5-10x.

Two more defaults were quietly hurting performance:

1. **Huge context windows.** Ollama's default context for recent models is 32k-64k tokens.
   The KV cache for that alone can exceed 4 GB. LocalForge now pins `num_ctx=4096` (configurable).
2. **Reasoning tokens.** `qwen3` and `deepseek-r1` families emit hidden "thinking" tokens.
   LocalForge sends `think=false` by default, which removes hundreds of tokens per turn.

## 2. What LocalForge does automatically

- **Model auto-selection**: at startup the backend activates the first installed model from
  `MODEL_PREFERENCE_ORDER`, so a 4 GB GPU never gets stuck on a model that must be offloaded.
- **VRAM fit warnings**: the startup log explains `hybrid`/`cpu` placement and points at
  `GET /api/models/recommendations`.
- **Tuning is sent with every request**: `num_ctx`, `num_batch`, `num_predict`, `num_keep`,
  `num_thread`, `num_gpu`, `keep_alive` and the `think` flag.
- **Model preload**: the active model is warmed into memory in the background at startup.
- **Pooled HTTP client**: one reused `httpx.AsyncClient` instead of one per request.
- **Cached workspace scans**: repeated chat messages reuse a project summary instead of
  re-walking the repository, and scans run in a worker thread so streaming is never blocked.
- **Generation caps**: chat replies stop at `num_predict_chat` tokens, agent steps at
  `num_predict_agent`, preventing runaway generations.

## 3. Server-side Ollama settings (biggest single win)

These are user environment variables read by the Ollama server. Set them once, then restart
Ollama (quit the tray app and start it again):

```powershell
setx OLLAMA_FLASH_ATTENTION 1        # faster attention, less VRAM
setx OLLAMA_KV_CACHE_TYPE q8_0       # halves KV cache memory
setx OLLAMA_NUM_PARALLEL 1           # one request at a time (4 GB GPU)
setx OLLAMA_MAX_LOADED_MODELS 1      # never keep two models resident
setx OLLAMA_CONTEXT_LENGTH 4096      # default context for direct `ollama run`
setx OLLAMA_KEEP_ALIVE 30m           # keep the model loaded between requests
```

Verify the model is placed on the GPU while generating:

```powershell
ollama ps
# NAME              SIZE     PROCESSOR        CONTEXT
# qwen2.5-coder:3b  3.3 GB   100% GPU         4096
```

If `PROCESSOR` shows `xx%/yy% CPU/GPU`, the model does not fit. Pick a smaller model or a
smaller quantisation.

## 4. Choosing a model

| Goal | Model | Pull command |
|---|---|---|
| Maximum speed | `qwen2.5-coder:3b` | `ollama pull qwen2.5-coder:3b` |
| Balanced (32 tok/s) | `qwen3:4b` | `ollama pull qwen3:4b` |
| Best quality that still fits | `qwen2.5-coder:7b-instruct-q3_K_M` | `ollama pull qwen2.5-coder:7b-instruct-q3_K_M` |
| Avoid on 4 GB VRAM | `qwen2.5-coder:7b` (Q4), `qwen3.5:9b` | — |

Ask the backend which of your installed models fit:

```powershell
curl http://127.0.0.1:8765/api/models/recommendations
```

Each entry reports `placement` (`gpu`, `hybrid`, `cpu`), `expected_speed` and a human-readable
`reason`. The top entry is marked `recommended: true`.

## 5. Benchmarks on your machine

```powershell
backend\.venv\Scripts\python.exe scripts\benchmark_models.py
# or specific models:
backend\.venv\Scripts\python.exe scripts\benchmark_models.py qwen2.5-coder:3b qwen3:4b
```

Each row prints `gen_tok_s` (generation speed) and the GPU/CPU placement.

## 6. One window: chat vs agent routing

The extension sends every message to `POST /api/assistant`. The backend routes it:

- **Heuristics first** (zero latency): question openers ("what/why/how/explain…") and plain
  questions end with `?` answer directly; imperative coding verbs ("add/fix/create/run…")
  or file references (`foo.py`) start the agent.
- **One short classification completion** only for ambiguous messages (capped at 24 tokens,
  8s timeout, falls back to chat).

The response stream starts with `event: route {"mode": "chat"|"agent", "source": ...}`, then
either `start/token/done` (answer) or `activity/plan/thinking/tool_call/approval_required/
tool_result/report/done` (actions). Agent outcomes are written back into the conversation, so
follow-up questions keep context. The dedicated `/api/chat` and `/api/agent/run` endpoints
remain available for scripting and tests.

## 7. Runtime knobs

VS Code settings (`localforge.*`) and the in-extension Configuration panel both map to the
backend `PATCH /api/settings` endpoint:

| Setting | Default | Effect |
|---|---|---|
| `contextWindow` | 4096 | KV cache size; lower = more layers fit on GPU |
| `numPredict` | 1024 | Max tokens per chat reply |
| `disableThinking` | true | `think=false` for qwen3 / deepseek-r1 |
| `keepAlive` | `30m` | How long the model stays resident |
| `numThread` | 0 | CPU threads for offloaded layers (0 = auto) |
| `maxIterations` | 16 | Agent ReAct steps |
| `maxRepairAttempts` | 4 | Automatic repair loops |
| `maxObservationChars` | 1800 | Tool output fed back per step |
| `requestTimeout` | 300 | Per-request Ollama timeout |

Backend `.env` (see `backend/.env.example`) exposes the same values plus
`chat_context_tokens`, `agent_context_tokens` and `workspace_scan_cache_seconds`.

## 7. Other practical tips

- Close GPU-heavy apps (browsers with video, other local models). The desktop compositor
  alone reserves several hundred MB of your 4 GB.
- Keep only one model loaded (`OLLAMA_MAX_LOADED_MODELS=1`); loading a second one evicts the
  first and you pay the load cost twice.
- Prefer `q4_K_M` or `q3_K_M` quantisations. `q8_0` weights are ~2x larger for little
  quality gain at this VRAM budget.
- If generation is fast but the agent is slow, lower `maxIterations` and `maxObservationChars`
  first; those control the number of LLM round-trips rather than per-token speed.
