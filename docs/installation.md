# LocalForge-AI 2.0 Installation & Setup Guide

## Prerequisites
1. **Windows 11, Linux, or macOS**
2. **Python 3.11+** (Tested on Python 3.13.17)
3. **Node.js 18+** and **npm**
4. **Ollama**: Download and install from [ollama.com](https://ollama.com).
   - Start Ollama:
     ```powershell
     ollama serve
     ```
   - Pull a model that fits your GPU (see the [Performance Guide](performance.md)):
     ```powershell
     # 4 GB VRAM: fully GPU-resident, ~70 tok/s
     ollama pull qwen2.5-coder:3b
     ```
     For 6-8 GB VRAM use a 7B model:
     ```powershell
     ollama pull qwen2.5-coder:7b
     ```
   - Apply the one-time Ollama tuning (`OLLAMA_FLASH_ATTENTION=1`,
     `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_MAX_LOADED_MODELS=1`,
     `OLLAMA_CONTEXT_LENGTH=4096`) described in [performance.md](performance.md#3-server-side-ollama-settings-biggest-single-win).

## Backend Installation
1. Navigate to the backend directory:
   ```powershell
   cd backend
   ```
2. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
4. Start the backend:
   ```powershell
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8765 --reload
   ```
5. Verify health:
   Navigate to `http://127.0.0.1:8765/health` in your browser.

## VS Code Extension Installation
1. Navigate to the extension directory:
   ```powershell
   cd extension
   ```
2. Install dependencies:
   ```powershell
   npm install
   ```
3. Compile the extension:
   ```powershell
   npm run compile
   ```
4. Run in VS Code:
   - Open the repository root `c:\dev2` in VS Code.
   - Press `F5` to open the Extension Development Host window.
   - Click the LocalForge-AI anvil icon in the Activity Bar to open the agent sidebar.
