"""Live DeepSeek /swarm full-project check: URL Shortener & Click Analytics web app."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.config.settings import Settings
from app.database.sqlite_store import SQLiteStore
from app.llm.router import LLMRouter
from app.memory.session_manager import SessionManager
from app.security.approval_manager import ApprovalManager
from app.swarm import SwarmBoard, SwarmCoordinator

_ENV_SETTINGS = Settings()
HAS_DEEPSEEK = bool(_ENV_SETTINGS.deepseek_api_key.strip())

URL_SHORTENER_SWARM_GOAL = """Build a local URL Shortener & Click Analytics web app from scratch using FastAPI, SQLite, and a plain HTML/CSS/JS frontend.

Requirements:
- Users can shorten URLs (with optional custom aliases), get redirected when visiting a short link, view click analytics (count, timestamps, user-agent), list all links, and delete links.
- Handle invalid URLs, duplicate aliases, and missing links cleanly.
- Include an automated pytest suite using an isolated test database, plus a README with setup and usage instructions.

Swarm rules:
- You decide how to structure the project, split the work across parallel workers, and enforce file ownership so workers don't collide.
- Coordinate the API contract on the board before frontend and tests finalize their code.
- Include a read-only @verifier that runs pytest, audits frontend-to-backend integration, checks for SQL injection, and sends any failures back to the responsible worker until everything passes cleanly."""


@pytest.mark.skipif(not HAS_DEEPSEEK, reason="DEEPSEEK_API_KEY not configured in environment/.env")
@pytest.mark.asyncio
async def test_live_deepseek_url_shortener_swarm(tmp_path: Path):
    """Run the full DeepSeek /swarm benchmark building a URL Shortener app in tmp_path."""
    settings = Settings(
        workspace_root=str(tmp_path),
        active_provider="deepseek",
        active_model="deepseek-chat",
        approval_mode="auto",
        deepseek_api_key=_ENV_SETTINGS.deepseek_api_key,
        swarm_max_concurrent_workers=4,
        swarm_max_steps_per_worker=36,
        swarm_max_coordinator_steps=80,
    )
    store = SQLiteStore(tmp_path / "live_url_swarm.db")
    board = SwarmBoard(store)
    approval_mgr = ApprovalManager()
    session_mgr = SessionManager(store=store)
    router = LLMRouter(settings=settings)

    coordinator = SwarmCoordinator(
        workspace_root=tmp_path,
        llm_router=router,
        settings=settings,
        store=store,
        board=board,
        approval_manager=approval_mgr,
        session_manager=session_mgr,
        approval_mode="auto",
        max_coordinator_steps=80,
        max_worker_steps=36,
    )

    events: list[tuple[str, dict]] = []
    try:
        async for chunk in coordinator.run_stream(
            URL_SHORTENER_SWARM_GOAL,
            session_id="live-url-shortener",
            swarm_id="sw_url_check",
        ):
            lines = chunk.strip().split("\n")
            ev_type = lines[0].replace("event: ", "")
            ev_data = json.loads(lines[1].replace("data: ", ""))
            events.append((ev_type, ev_data))
    finally:
        await router.aclose()

    ev_names = [e[0] for e in events]
    assert "swarm_init" in ev_names
    assert "report" in ev_names
    assert "done" in ev_names

    report_events = [d for name, d in events if name == "report"]
    assert report_events
    summary = report_events[-1]["summary"]
    assert "what was built" in summary.lower() or "built" in summary.lower()
    assert "how to run" in summary.lower()

    sw = store.get_swarm("sw_url_check")
    assert sw is not None
    assert sw["status"] == "completed"
    if sw["steps"]:
        assert all(s["status"] == "done" for s in sw["steps"]), f"Unfinished steps: {sw['steps']}"

    # Independently verify the generated project's pytest suite passes cleanly in tmp_path
    readme_files = list(tmp_path.glob("**/README.md"))
    assert readme_files, "Expected README.md in generated URL shortener project"
    html_files = list(tmp_path.glob("**/*.html"))
    assert html_files, "Expected frontend HTML file in generated URL shortener project"
    test_files = [p for p in tmp_path.glob("**/test_*.py") if ".localforge" not in p.parts]
    assert test_files, "Expected pytest test file in generated URL shortener project"

    py_run = subprocess.run(
        [sys.executable, "-m", "pytest", "-v"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert py_run.returncode == 0, f"Generated pytest failed:\n{py_run.stdout}\n{py_run.stderr}"

    members = store.get_swarm_members("sw_url_check")
    print("\n--- URL Shortener Swarm Verification ---")
    print("Workers:", [(m["name"], m["status"]) for m in members])
    print("Steps:", sw["steps"])
    print("Generated files:", [p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file() and ".localforge" not in p.parts and not p.name.endswith(".db")])
    print("Pytest result:\n" + py_run.stdout)
    print("Report Summary:\n" + summary)
    store.close()


pytestmark = pytest.mark.live
