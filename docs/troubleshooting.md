# LocalForge-AI 2.0 Troubleshooting Guide

## 1. Backend Offline in VS Code Sidebar
- Ensure the FastAPI backend is running on port `8765`:
  ```powershell
  .\scripts\start_backend.ps1
  ```
- Verify by navigating to `http://127.0.0.1:8765/health` in your browser.

## 2. Ollama Offline or Model Missing
- Verify Ollama is running:
  ```powershell
  ollama list
  ```
- If `qwen2.5-coder:7b` or `qwen3:4b` is missing, pull it:
  ```powershell
  ollama pull qwen2.5-coder:7b
  ```
- If Ollama daemon isn't running, launch `ollama serve`.

## 3. Slow Generation or High VRAM Usage (4GB RTX 3050)
- Check whether the model is actually on the GPU:
  ```powershell
  ollama ps
  ```
  `100% GPU` is ideal. `xx%/yy% CPU/GPU` means the model does not fit VRAM and is
  5-10x slower — pick a smaller model or quantisation (see [performance.md](performance.md)).
- Ask the backend which installed models fit your hardware:
  ```powershell
  curl http://127.0.0.1:8765/api/models/recommendations
  ```
- Switch to a fully GPU-resident model such as `qwen2.5-coder:3b` (~70 tok/s) from the model
  selector dropdown in the VS Code sidebar.
- Reduce `CONTEXT_WINDOW` in `backend/.env` (e.g., `2048` or `4096`) and keep
  `OLLAMA_MAX_LOADED_MODELS=1`.
- Close GPU-heavy applications (games, other local models, multiple browser video tabs).
- Disable "Model Thinking" in the extension Configuration panel when using qwen3 models.

## 4. Windows PowerShell Execution Policy Blocks `npm` or Scripts
- Run `npm.cmd` instead of `npm`, or run Python directly using `backend\.venv\Scripts\python.exe -m pytest`.
