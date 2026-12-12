"""Benchmark locally installed Ollama models on this machine.

Reports generation speed (tok/s) and whether Ollama places the model fully on the
GPU. Run it after switching models to confirm you are not paying CPU offload.

Usage:
    backend\\.venv\\Scripts\\python.exe scripts\\benchmark_models.py
    backend\\.venv\\Scripts\\python.exe scripts\\benchmark_models.py qwen2.5-coder:3b qwen3:4b
"""
import json
import re
import subprocess
import sys
import time
import urllib.request

OLLAMA_URL = "http://127.0.0.1:11434"
PROMPT = "Write a Python function is_prime(n) with a docstring. Code only."
NUM_PREDICT = 128
CONTEXTS = (2048, 4096)


def installed_models() -> list[str]:
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        data = json.loads(response.read())
    return [model["name"] for model in data.get("models", [])]


def gpu_placement() -> str:
    try:
        output = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    lines = [line for line in output.strip().splitlines() if line.strip()]
    if len(lines) < 2:
        return "not loaded"
    match = re.search(r"(\d+%/\d+% CPU/GPU|100% GPU|100% CPU)", lines[-1])
    return match.group(1) if match else "unknown"


def generate(model: str, num_ctx: int) -> dict:
    payload = {
        "model": model,
        "prompt": PROMPT,
        "stream": False,
        "keep_alive": "10m",
        "options": {"num_predict": NUM_PREDICT, "temperature": 0.2, "num_ctx": num_ctx},
    }
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=900) as response:
        data = json.loads(response.read())
    wall = time.time() - started
    eval_count = data.get("eval_count", 0)
    eval_seconds = data.get("eval_duration", 1) / 1e9
    prompt_count = data.get("prompt_eval_count", 0)
    prompt_seconds = data.get("prompt_eval_duration", 1) / 1e9
    return {
        "model": model,
        "num_ctx": num_ctx,
        "wall_s": round(wall, 1),
        "prompt_tok_s": round(prompt_count / prompt_seconds, 1) if prompt_seconds else None,
        "gen_tok_s": round(eval_count / eval_seconds, 1) if eval_seconds else None,
        "placement": gpu_placement(),
    }


def main() -> int:
    models = sys.argv[1:] or installed_models()
    if not models:
        print("No models installed. Run: ollama pull qwen2.5-coder:3b")
        return 1

    results = []
    for model in models:
        for num_ctx in CONTEXTS:
            try:
                row = generate(model, num_ctx)
            except Exception as exc:  # noqa: BLE001 - report and continue benchmarking
                row = {"model": model, "num_ctx": num_ctx, "error": str(exc)}
            results.append(row)
            print(json.dumps(row), flush=True)

    print("\nSummary (higher gen_tok_s is better, '100% GPU' is best):")
    for row in results:
        if "error" in row:
            print(f"  {row['model']:<38} ctx={row['num_ctx']:<5} ERROR: {row['error']}")
            continue
        print(
            f"  {row['model']:<38} ctx={row['num_ctx']:<5} "
            f"{row['gen_tok_s']:>6} tok/s  [{row['placement']}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
