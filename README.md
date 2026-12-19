# LocalForge-AI 3.0

**Cloud-First & Local-Capable Autonomous AI Coding Assistant and `/swarm` Multi-Agent Orchestrator for Visual Studio Code**

LocalForge-AI 3.0 pairs a FastAPI + SQLite orchestration backend with a native VS Code sidebar extension. Run fast single-agent tool loops, structured `/plan` tasks, or parallel `/swarm` multi-agent teams across **DeepSeek (1M context)**, **Google Gemini**, **OpenAI**, **Anthropic Claude**, **OpenRouter**, and optional **local Ollama** models—with isolated git worktree/snapshot workspaces, 3-tier approvals with inline diffs, context-window guards, and full swarm log exports.

---

## Key Highlights

- **Cloud-First + Optional Local Ollama**: Primary default `deepseek:deepseek-chat` (1,000,000-token context window and prefix cache discount tracking), with seamless switching across DeepSeek, Gemini, OpenAI, Anthropic, OpenRouter, and local Ollama (`http://127.0.0.1:11434`). Prefix routing (`provider:model`) lets different swarm roles use different providers.
- **`/swarm` Multi-Agent Orchestration**: Spawns a Coordinator and parallel workers (`branch` git worktree / snapshot isolation, `share` working copy, or `inherit` read-only), backed by an event-driven SQLite `SwarmBoard` (`@mentions`, `#seq` references, `[done]`/`[incomplete]`/`[error]` wakeups), diff-gated `swarm_land`, dynamic `swarm_limits`, `swarm_model` hot-switching, and a Verifier lifecycle.
- **Unified Assistant (`/swarm`, `/plan`, `/new`)**: One VS Code sidebar composer backed by `POST /api/assistant`:
  - `/swarm <goal>` — parallel multi-agent coordinator + workers + verifier
  - `/plan <goal>` — structured 7-phase ReAct `AgentOrchestrator` (`UNDERSTAND -> PLAN -> IMPLEMENT -> EXECUTE -> DEBUG -> VALIDATE -> REPORT`)
  - `/new` — resets the active conversation session
  - *Default prompt* — native function-calling `ToolLoop` across 20 sandboxed workspace tools (file, search, test/lint, Python execution, and git)
- **Context-Window Indicator & Warning Banner**: Live `#contextIndicator` usage pill in the sidebar header plus backend `event: context_warning` SSE events (and client-side fallback from `usage`) at **75% (`warning`, amber)** and **90% (`critical`, red)** of the active model's context window—with a dismissible banner and one-click **Start New Conversation** reset button.
- **3-Tier Approval Policy**: Antigravity-style `manual` (request review for every edit/command), `auto` (safe workspace writes & `run_tests`/`run_checks`/`run_python_file` proceed; deletions, conflicts, sensitive paths like `.env`/keys, dependency installs, and risky shell commands pause for diff approval), and `turbo` (full autonomy inside the workspace sandbox).
- **Workspace Read Cache & Read-Loop Guards**: `ToolRegistry` caches `read_file`, `list_files`, `search_files`, `search_code`, `inspect_project`, and `detect_dependencies` outputs (`[cached]` hits), shares a per-workspace cache across `inherit` swarm workers, and automatically invalidates on mutating tools or `swarm_land`. Workers track progress per turn. Fresh reads trigger a planning checkpoint after the phase budget. Three stalled turns or repeated identical failures stop a worker.
- **Swarm Log Export (Single & Split ZIP)**: Export untruncated board transcripts, member rosters, token/cost usage, and chronological tool/thinking logs via `GET /api/swarm/{swarm_id}/logs/export` as a single `.json` or `.md` report or a split `.zip` archive—directly from the Swarm header, Message Board toolbar, or individual Worker Log Drawer.
- **3-Tier SQLite Memory & Persistence**: Thread-safe WAL-mode SQLite (`localforge.db`) storing **L1 Conversation Memory** (`sessions`, `messages`), **L2 Task Memory** (`task_memory`), **L3 Project Memory** (`project_memory` conventions, decisions, and completed tasks), workspace-scoped episodic memory for relevant past outcomes, plus full **Swarm State** (`swarms`, `swarm_members`, `swarm_board`, `swarm_logs`).

---

## Architecture

```mermaid
flowchart LR
    VSC["VS Code Extension (TypeScript Webview)"] -->|"HTTP + SSE"| API["FastAPI Backend (127.0.0.1:8765)"]
    VSC <-->|"Diff Preview & Save Dialog"| DIFF["DiffContentProvider & SecretStorage"]

    API --> AST["/api/assistant & /api/chat"]
    API --> SWM["/api/swarm & Log Export"]
    API --> MEM["/api/memory, /api/context, /api/approvals, /api/settings, /api/models"]

    AST --> LOOP["ToolLoop & AgentOrchestrator"]
    SWM --> COORD["SwarmCoordinator + SwarmWorkspaceManager"]
    COORD -->|"branch / share / inherit"| WRK["Parallel Workers & Verifier"]
    COORD <-->|"SQLite Condition Wakeups"| BRD["SwarmBoard (@mentions, #seq)"]

    LOOP --> TOOLS["ToolRegistry (20 Sandboxed Tools + Read Cache + ApprovalPolicy)"]
    WRK --> TOOLS
    TOOLS --> DB[("SQLiteStore (L1/L2/L3 + Swarm Logs)")]

    LOOP --> RTR["LLMRouter (TokenUsage & Retry Backoff)"]
    COORD --> RTR
    WRK --> RTR

    RTR --> CLOUD["Cloud Providers (DeepSeek, Gemini, OpenAI, Anthropic, OpenRouter)"]
    RTR --> OLLAMA["Local Ollama (127.0.0.1:11434)"]
```

---

## Supported LLM Providers & Models

Verified against `CLOUD_MODEL_CATALOG` in [`backend/app/llm/providers.py`](backend/app/llm/providers.py) and `LLMRouter` in [`backend/app/llm/router.py`](backend/app/llm/router.py).

| Provider | Model ID | Context Window | Tools | Thinking | Input / 1M (USD) | Output / 1M (USD) |
| --- | --- | ---: | :---: | :---: | ---: | ---: |
| **DeepSeek** *(default)* | `deepseek-chat` (V3) | `1,000,000` | Yes | No | `$0.27` (`$0.027` cache hit) | `$1.10` |
| **DeepSeek** | `deepseek-reasoner` (R1) | `1,000,000` | Yes | Yes | `$0.55` (`$0.055` cache hit) | `$2.19` |
| **Google Gemini** | `gemini-2.5-flash` | `1,048,576` | Yes | Yes | `$0.15` | `$0.60` |
| **Google Gemini** | `gemini-2.5-pro` | `1,048,576` | Yes | Yes | `$1.25` | `$10.00` |
| **Google Gemini** | `gemini-2.0-flash` | `1,048,576` | Yes | No | `$0.10` | `$0.40` |
| **OpenAI** | `gpt-4.1` | `1,047,576` | Yes | No | `$2.00` | `$8.00` |
| **OpenAI** | `gpt-4.1-mini` | `1,047,576` | Yes | No | `$0.40` | `$1.60` |
| **OpenAI** | `o4-mini` | `200,000` | Yes | Yes | `$1.10` | `$4.40` |
| **Anthropic** | `claude-sonnet-4-20250514` | `200,000` | Yes | Yes | `$3.00` | `$15.00` |
| **Anthropic** | `claude-3-7-sonnet-latest` | `200,000` | Yes | Yes | `$3.00` | `$15.00` |
| **Anthropic** | `claude-3-5-haiku-latest` | `200,000` | Yes | No | `$0.80` | `$4.00` |
| **OpenRouter** | `deepseek/deepseek-chat-v3-0324` | `128,000` | Yes | No | `$0.30` | `$1.10` |
| **OpenRouter** | `anthropic/claude-sonnet-4` | `200,000` | Yes | Yes | `$3.00` | `$15.00` |
| **OpenRouter** | `google/gemini-2.5-flash` | `1,048,576` | Yes | Yes | `$0.15` | `$0.60` |
| **OpenRouter** | `openai/gpt-4.1-mini` | `1,047,576` | Yes | No | `$0.40` | `$1.60` |
| **Ollama** *(local)* | e.g. `granite4.2:3b`, `granite4:3b-h`, `qwen2.5-coder:3b`, `qwen3:4b` | Configurable (`4,096` default) | Model-dependent | Toggleable (`think=false`) | `$0.00` | `$0.00` |

> [!TIP]
> **Target Routing**: Pass bare model names (`deepseek-reasoner`, `gemini-2.5-pro`, `claude-sonnet-4-20250514`, `gpt-4.1`) or explicit `provider:model` overrides (`deepseek:deepseek-reasoner`, `ollama:granite4.2:3b`) in the sidebar, API payloads, or `COORDINATOR_MODEL` / `WORKER_MODEL` / `VERIFIER_MODEL` overrides.

---

## `/swarm` Multi-Agent Workflow & Log Export

### How `/swarm` Works

1. **Dispatch**: Send `/swarm <goal>` in the VS Code chat composer (or `POST /api/swarm/run`).
2. **Plan & Spawn**: The Coordinator calls `swarm_title` and `update_steps` to publish a live checklist, then spawns scoped workers via `swarm_add`:
   - `branch` *(default)*: Isolated git worktree (when the git tree is clean with commits) or filtered workspace snapshot under `.localforge/swarms/<swarm_id>/<worker>`.
   - `share`: Isolated working copy of the repository.
   - `inherit`: Runs directly in the main workspace (ideal for read-only reviewers and verifiers; shares a per-workspace `read_cache`).
3. **Event-Driven Coordination**: Members post to the persistent `SwarmBoard` (`post_message`, `read_board`, `swarm_wait`) using `@mentions`, `#seq` references, and `[done]` / `[incomplete]` / `[error]` status markers. Sleeping workers wake automatically when mentioned.
4. **Diff-Gated Landing & Verification**: The Coordinator runs `swarm_land(name)` to diff isolated changes back into the main workspace (gated by `ApprovalPolicy` and conflict detection), spawns a verifier or calls `run_checks`, and cleans up with `swarm_kill`.
5. **Live UI**: Switch between **Chat**, **Swarm** (roster, progress bar, step checklist, live **Worker Log Drawer**), and **Board** (filterable by `All`, `[done]`, `Workers`, `Coordinator`, plus interactive board composer).

### Swarm Log Export (Single File & Split ZIP)

`SQLiteStore.get_swarm_logs` and `SQLiteStore.read_swarm_board` support `limit=None` so exports include the **complete, untruncated** history (bypassing the 200-row UI preview cap).

**Endpoint**: `GET /api/swarm/{swarm_id}/logs/export`

| Query Param | Values | Default | Description |
| --- | --- | --- | --- |
| `mode` | `single` \| `split` | `single` | `single` returns one `.json` or `.md` file; `split` returns a `.zip` archive |
| `format` | `json` \| `markdown` | `json` | Output format for `mode=single` (and recorded in `README.txt` for `split`) |
| `filter` | `raw` or `important` | `raw` | Select **Important Only** to omit thinking and routine successful reads while retaining failures, mutations, checks and coordination events. Large write arguments are summarized. |
| `member` | *optional string* | `None` | Filter exported logs to a specific member name |

- **Single JSON (`?mode=single&format=json`)**: Downloads `swarm_<id>_logs.json` containing `{ exported_at, swarm, members, board, logs, logs_by_member }`.
- **Single Markdown (`?mode=single&format=markdown`)**: Downloads `swarm_<id>_logs.md` with Swarm Overview, Goal & Steps, Member Roster & Usage table, Board Transcript, Chronological Tool & Thinking Logs, and Logs by Member.
- **Split ZIP (`?mode=split`)**: Downloads `swarm_<id>_logs.zip` containing:
  - `swarm.json` — swarm metadata, steps, and member roster
  - `board.json` & `board.md` — full board transcript in JSON and Markdown
  - `members/<member>.json` & `members/<member>.md` — per-member profile and activity logs
  - `README.txt` — archive manifest

**In VS Code**:
- **Swarm Overview header** (`#swarmExportBar`): `⬇ Logs (.json)`, `⬇ Logs (.md)`, `⬇ Split (.zip)`
- **Message Board toolbar** (`#boardExportBar`): `⬇ .json`, `⬇ .md`, `⬇ Split (.zip)`
- **Worker Log Drawer** (`#swarmLogDrawer`): Per-worker `⬇ .json` / `⬇ .md` (with `member` filter) and full-swarm `⬇ Split (.zip)`

All buttons trigger the native VS Code Save Dialog and write the exported file via `vscode.workspace.fs.writeFile`.

---

## API Endpoints Reference

Interactive OpenAPI docs are served at `http://127.0.0.1:8765/docs`.

### Health (`backend/app/api/health.py`)
| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Root service summary (`app_name`, `version`, `active_provider`, `active_model`) |
| `GET` | `/health` | Backend health, provider readiness, token usage, host memory stats, optional `?probe_ollama=true` |

### Models (`backend/app/api/models.py`)
| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/models` | List available cloud + local Ollama models with provider statuses |
| `GET` | `/api/models/catalog` | Full grouped cloud + local catalog with per-role model settings (`?probe_ollama=true`) |
| `GET` | `/api/models/recommendations` | Rank installed Ollama models by VRAM/RAM fit (`gpu`, `hybrid`, `cpu`) and tool support |
| `POST` | `/api/models/active` | Switch `active_provider` and `active_model` at runtime |

### Assistant & Chat (`backend/app/api/assistant.py`, `backend/app/api/chat.py`)
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/assistant` | Unified SSE stream for normal `ToolLoop` turns, `/swarm <goal>`, `/plan <goal>`, and `/new` |
| `POST` | `/api/assistant/stop` | Cancel an active assistant or `/swarm` session |
| `POST` | `/api/chat` | Answer-only SSE chat stream with `context_warning` emission |
| `POST` | `/api/chat/stop` | Cancel an active `/api/chat` stream |
| `GET` | `/api/chat/history` | Retrieve conversation messages (`?session_id=default`) |
| `DELETE` | `/api/chat/history` | Clear conversation messages (`?session_id=default`) |

### Swarm (`backend/app/api/swarm.py`)
| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/swarm/run` | Launch a `/swarm` run directly and stream live SSE events |
| `GET` | `/api/swarm` | List recent swarms (`?session_id=...&limit=20`) with member rosters |
| `GET` | `/api/swarm/{swarm_id}` | Get swarm overview, members, and board messages |
| `GET` | `/api/swarm/{swarm_id}/board` | Read board messages (`?since_seq=0&limit=200`) |
| `POST` | `/api/swarm/{swarm_id}/board` | Post a message to the board (wakes mentioned sleeping agents) |
| `GET` | `/api/swarm/{swarm_id}/logs` | Inspect persisted logs (`?member=...&limit=200`) |
| `GET` | `/api/swarm/{swarm_id}/logs/export` | Export untruncated logs (`?mode=single\|split&format=json\|markdown&member=...`) |
| `POST` | `/api/swarm/{swarm_id}/stop` | Cancel an active swarm execution |

### Context, Approvals, Agent, Memory & Settings
| Router | Method | Path | Description |
| --- | --- | --- | --- |
| **Context** | `GET` | `/api/context/summary` | Scan/return cached workspace `ProjectSummary` (`?refresh=false`) |
| **Context** | `POST` | `/api/context/search` | Search workspace by text, regex, filename, or symbol |
| **Context** | `GET` | `/api/context/file` | Safely read workspace file or line slice (`?path=...&start_line=...&end_line=...`) |
| **Context** | `POST` | `/api/context/build` | Assemble token-budgeted compact context block |
| **Context** | `POST` | `/api/context/workspace` | Dynamically update active `workspace_root` (`?path=...`) |
| **Approvals** | `GET` | `/api/approvals` | List pending approval requests |
| **Approvals** | `POST` | `/api/approvals/propose-file` | Create an approval-gated file operation (`create`, `write`, `edit`, `delete`) |
| **Approvals** | `GET` | `/api/approvals/{request_id}` | Fetch a specific approval request |
| **Approvals** | `POST` | `/api/approvals/{request_id}/resolve` | Approve or reject a pending request |
| **Agent** | `POST` | `/api/agent/run` | Run standalone 7-phase `AgentOrchestrator` SSE stream |
| **Agent** | `POST` | `/api/agent/stop` | Cancel an active `/api/agent/run` task |
| **Memory** | `GET` | `/api/memory/sessions` | List persisted conversation sessions |
| **Memory** | `GET` | `/api/memory/tasks` | List Level 2 Task Memory records (`?session_id=default`) |
| **Memory** | `GET` | `/api/memory/project` | Read Level 3 Project Memory for active workspace |
| **Memory** | `POST` | `/api/memory/project/note` | Save a project `convention` or `decision` note |
| **Memory** | `DELETE` | `/api/memory/conversations` | Clear one session (`?session_id=...`) or all conversations |
| **Memory** | `DELETE` | `/api/memory/project` | Clear Level 3 Project Memory for active workspace |
| **Memory** | `GET` | `/api/memory/telemetry` | Return process RSS and host RAM telemetry |
| **Settings** | `GET` | `/api/settings` | Inspect effective settings (API keys are masked) |
| **Settings** | `PATCH` | `/api/settings` | Hot-update provider, models, keys, swarm limits, approvals, and Ollama tuning |

---

## Quick Start

### Prerequisites
- **OS**: Windows 11, Linux, or macOS
- **Python**: 3.11+ (tested with Python 3.13)
- **Node.js**: 18+ & npm
- **Cloud API Key** *(recommended)*: DeepSeek, Gemini, OpenAI, Anthropic, or OpenRouter — **or** local **Ollama** (`http://127.0.0.1:11434`)

### 1. Backend Setup

```powershell
cd backend
python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Configure `backend/.env` (or enter API keys directly in the VS Code extension's **Settings** panel, which persists keys in VS Code `SecretStorage` and syncs them via `PATCH /api/settings`):

```dotenv
ACTIVE_PROVIDER=deepseek
ACTIVE_MODEL=deepseek-chat
DEEPSEEK_API_KEY=sk-your-key-here
APPROVAL_MODE=auto
```

Start the FastAPI backend on `http://127.0.0.1:8765`:

```powershell
# Option A: From backend/
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload

# Option B: Repo helper scripts (Windows)
.\run_backend.bat
# or:
.\scripts\start_backend.ps1
```

Verify readiness at `http://127.0.0.1:8765/health`.

### 2. VS Code Extension Setup

```powershell
cd extension
npm.cmd install             # Linux/macOS: npm install
npm.cmd run compile
```

Launch the Extension Development Host:
- Open `c:\dev2` (or `c:\dev2\extension`) in VS Code and press **`F5`** (`Run LocalForge-AI Extension`), **or**
- Run `.\launch_extension.bat` on Windows.

Click the **LocalForge-AI** icon in the Activity Bar to open the sidebar.

---

## Configuration & Tuning

### Key Backend Settings (`backend/app/config/settings.py` / `.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `ACTIVE_PROVIDER` | `deepseek` | Default provider (`deepseek`, `gemini`, `openai`, `anthropic`, `openrouter`, `ollama`) |
| `ACTIVE_MODEL` | `deepseek-chat` | Default active model (`default_model` / `active_model`) |
| `COORDINATOR_MODEL` / `WORKER_MODEL` / `VERIFIER_MODEL` | `""` | Optional per-role `/swarm` model overrides |
| `DEEPSEEK_API_KEY` / `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` | `""` | Provider API keys (never logged or returned unmasked) |
| `APPROVAL_MODE` | `auto` | Execution policy: `manual`, `auto`, or `turbo` |
| `SWARM_MAX_CONCURRENT_WORKERS` | `4` | Max concurrent `/swarm` worker tasks (`1`–`12`) |
| `SWARM_MAX_STEPS_PER_WORKER` | `36` | Base worker step budget (auto-scaled `8`–`80` by brief complexity) |
| `SWARM_MAX_COORDINATOR_STEPS` | `80` | Max coordinator steps per swarm run |
| `SWARM_DEFAULT_WORKSPACE_MODE` | `branch` | Default editing worker isolation (`branch`, `share`, `inherit`) |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Optional local Ollama endpoint |
| `CONTEXT_WINDOW` | `4096` | Context window fallback sent to Ollama (`num_ctx`) |
| `ENABLE_THINKING` | `false` | Controls `think` flag for local Ollama reasoning models |
| `MAX_REASONING_TURNS` / `MAX_REPAIR_ATTEMPTS` | `16` / `4` | ReAct `AgentOrchestrator` iteration and self-repair bounds |
| `MAX_OBSERVATION_CHARS` | `3600` | Tool output truncation cap per step |
| `DATABASE_PATH` | `localforge.db` | SQLite database path |

### VS Code Extension Settings (`extension/package.json`)

Contributes `localforge.backendUrl`, `localforge.activeProvider`, `localforge.defaultModel`, `localforge.coordinatorModel`, `localforge.workerModel`, `localforge.verifierModel`, `localforge.swarmMaxConcurrentWorkers`, `localforge.swarmDefaultWorkspaceMode`, `localforge.approvalMode`, `localforge.ollamaUrl`, `localforge.contextWindow`, `localforge.maxIterations`, `localforge.maxRepairAttempts`, `localforge.requestTimeout`, `localforge.maxObservationChars`, `localforge.numPredict`, `localforge.disableThinking`, `localforge.keepAlive`, `localforge.numThread`, and `localforge.streamingEnabled`.

---

## Testing & Verification

### Backend Unit & Integration Tests (`backend/`)

```powershell
# Run the full offline unit & integration suite (excludes live-network tests)
cd backend
.venv\Scripts\python.exe -m pytest -q
# Use pytest -m live to select provider tests explicitly.
```

Targeted suites for recent 3.0 features (run from `backend/`):

```powershell
# DeepSeek 1M-context, reasoning_content, prefix cache pricing & retry suite
.venv\Scripts\python.exe -m pytest tests\test_deepseek_capabilities.py -v

# Swarm log export (untruncated >200 rows, single JSON/MD, split ZIP, member filter)
.venv\Scripts\python.exe -m pytest tests\test_swarm_log_export.py -v

# Context warning thresholds (75% / 90%) & SSE emission
.venv\Scripts\python.exe -m pytest tests\test_context_warning.py -v

# Workspace read cache & tightened swarm read-loop guards
.venv\Scripts\python.exe -m pytest tests\test_read_cache_and_loops.py tests\test_swarm_e2e.py -v
```

> [!NOTE]
> Live DeepSeek tests in `backend/tests/test_deepseek_capabilities.py` are gated behind `LOCALFORGE_LIVE_TESTS=1` (with `DEEPSEEK_API_KEY` configured) so offline test runs pass cleanly without network access.

### Backend Linter (`ruff`)

```powershell
cd backend
.venv\Scripts\python.exe -m ruff check . --config ruff.toml
```

### Extension Build & Tests (`extension/`)

```powershell
cd extension
npm.cmd run compile
npm.cmd test
```

---

## Repository Structure

```text
c:\dev2
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI routers (assistant, chat, swarm, models, context, approvals, agent, memory, settings, health)
│   │   ├── config/              # Pydantic Settings (.env) & memory telemetry
│   │   ├── context/             # Workspace scanner, SafeFileReader, CodeSearchEngine, CompactContextBuilder
│   │   ├── database/            # Thread-safe WAL SQLiteStore (L1/L2/L3 + swarms/members/board/logs)
│   │   ├── execution/           # Sandboxed CommandRunner
│   │   ├── llm/                 # Multi-provider LLMRouter, CLOUD_MODEL_CATALOG, OllamaClient, hardware fit
│   │   ├── memory/              # SessionManager (L1) & MemoryService (L2/L3)
│   │   ├── orchestrator/        # ToolLoop, AgentOrchestrator, ChatEngine, parser, tool_helpers, concurrency
│   │   ├── schemas/             # Pydantic request/response & SSE schemas
│   │   ├── security/            # ApprovalManager, 3-tier ApprovalPolicy, PathGuard & secret redaction
│   │   ├── swarm/               # SwarmCoordinator, SwarmBoard, SwarmWorkspaceManager
│   │   └── tools/               # ToolRegistry (20 tools + read cache), FileTools, DiffGenerator, ErrorInspector
│   ├── tests/                   # Pytest unit, swarm E2E, log export, DeepSeek 1M, context warning & live suites
│   ├── pytest.ini
│   ├── requirements.txt
│   └── ruff.toml
├── extension/
│   ├── media/icon.svg
│   ├── src/
│   │   ├── extension.ts         # VS Code activation, commands, SecretStorage sync
│   │   ├── providers/           # SidebarViewProvider (Chat/Swarm/Board/Settings webview) & DiffContentProvider
│   │   ├── services/            # BackendService (HTTP/SSE client, context indicator, binary swarm log export)
│   │   └── test/                # Node test runner suite & vscodeMock
│   ├── package.json
│   └── tsconfig.json
├── docs/                        # Supplementary guides (architecture, installation, development, performance, troubleshooting)
├── scripts/                     # benchmark_models.py, run_final_acceptance_test.py, start_backend.ps1
├── launch_extension.bat
├── run_backend.bat
├── LICENSE
└── README.md
```

---

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Installation Guide](docs/installation.md)
- [Development & Testing](docs/development.md)
- [Performance & Model Selection](docs/performance.md)
- [Troubleshooting](docs/troubleshooting.md)

---

## License

MIT License. See [LICENSE](LICENSE) for details.
