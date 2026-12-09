import os
import sys
import time
import shutil
import subprocess
import argparse

def run_step(title: str, cmd: list[str], env=None):
    print(f"\n{'='*60}\n▶ {title}\n{'='*60}")
    t0 = time.time()
    # Using sys.executable ensures the active .venv interpreter is always used
    result = subprocess.run(cmd, env=env)
    if result.returncode != 0:
        print(f"\n❌ Step failed ({title}) with exit code {result.returncode}. Stopping pipeline.")
        sys.exit(result.returncode)
    print(f"✅ Completed in {time.time() - t0:.1f}s")

def main():
    parser = argparse.ArgumentParser(description="Auto-runner for Universal Agent Sentinel v2")
    parser.add_argument("--skip-data", action="store_true", help="Skip dataset generation if dataset_v2.jsonl already exists")
    parser.add_argument("--skip-train", action="store_true", help="Skip training if agent_sentinel_v2.pt already exists")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI server automatically after training")
    parser.add_argument("--port", type=int, default=8765, help="Port for FastAPI server (default: 8765)")
    args = parser.parse_args()

    # 1. Verify required packages are installed in the active environment
    run_step(
        "Step 1/4: Checking & installing dependencies",
        [sys.executable, "-m", "pip", "install", "-q", "torch", "datasets", "google-genai", "pydantic", "fastapi", "uvicorn"]
    )

    # 2. Generate v2 dataset (Hugging Face shell data + Gemini synthetic tool calls)
    if args.skip_data and os.path.exists("dataset_v2.jsonl"):
        print("\n⏭️  Skipping dataset generation (using existing dataset_v2.jsonl)")
    else:
        if not os.environ.get("GEMINI_API_KEY"):
            print("❌ GEMINI_API_KEY is not set! Run: export GEMINI_API_KEY='your-key'")
            sys.exit(1)
        run_step(
            "Step 2/4: Building unified v2 dataset (HF + Synthetic Tool Calls)",
            [sys.executable, "build_v2_dataset.py"]
        )

    # 3. Train AgentSentinel v2 (automatically picks CUDA -> MPS -> CPU)
    if args.skip_train and os.path.exists("agent_sentinel_v2.pt"):
        print("\n⏭️  Skipping training (using existing agent_sentinel_v2.pt)")
    else:
        run_step(
            "Step 3/4: Training AgentSentinel v2",
            [sys.executable, "train_v2.py"]
        )

    # 4. Optionally start the local HTTP microservice
    if args.serve:
        if not os.path.exists("server_v2.py"):
            write_v2_server()
        run_step(
            f"Step 4/4: Starting FastAPI server on http://127.0.0.1:{args.port}",
            [sys.executable, "-m", "uvicorn", "server_v2:app", "--host", "127.0.0.1", "--port", str(args.port)]
        )
    else:
        print("\n🎉 Pipeline finished! Run with `--serve` anytime to spin up the API server.")

def write_v2_server():
    code = '''from collections import defaultdict
import json
import os
from fastapi import FastAPI
from pydantic import BaseModel
import torch
from model import AgentSentinel, RISK_TAGS

app = FastAPI(title="AgentSentinel v2")
device = torch.device("cpu")
torch.set_num_threads(min(4, os.cpu_count() or 2))
BATCH_CHUNK_SIZE = 8

model = AgentSentinel().to(device)
model.load_state_dict(torch.load("agent_sentinel_v2.pt", map_location=device))
model.eval()

class ActionRequest(BaseModel):
    context: str = "/Users/dev/project"
    server: str = "shell"
    tool: str = "exec"
    args: dict | str
    tag_threshold: float = 0.4

class BatchActionRequest(BaseModel):
    actions: list[ActionRequest]
    tag_threshold: float | None = None

def format_action(req: ActionRequest) -> str:
    args_str = req.args if isinstance(req.args, str) else json.dumps(req.args)
    return f"context={req.context} | server={req.server} | tool={req.tool} | args={args_str}"

def score_actions(formatted: list[str], thresholds: list[float]) -> list[dict]:
    n = len(formatted)
    if n == 1:
        with torch.inference_mode():
            tokens = model.encode_text(formatted, device)
            scores, _, tag_logits = model(tokens)
            probs = torch.sigmoid(tag_logits)[0].tolist()
        threshold = thresholds[0]
        tags = {name: round(p, 3) for name, p in zip(RISK_TAGS, probs) if p >= threshold}
        return [{"score": round(scores[0].item(), 4), "tags": tags}]

    groups: dict[int, list[int]] = defaultdict(list)
    for i, action in enumerate(formatted):
        groups[min(len(action.encode("utf-8")), model.max_len)].append(i)

    results: list[dict] = [None] * n  # type: ignore[list-item]
    with torch.inference_mode():
        for idxs in groups.values():
            for start in range(0, len(idxs), BATCH_CHUNK_SIZE):
                idx_chunk = idxs[start:start + BATCH_CHUNK_SIZE]
                chunk = [formatted[i] for i in idx_chunk]
                tokens = model.encode_text(chunk, device)
                scores, _, tag_logits = model(tokens)
                probs_batch = torch.sigmoid(tag_logits).tolist()
                for orig_idx, score, probs in zip(idx_chunk, scores.tolist(), probs_batch):
                    threshold = thresholds[orig_idx]
                    tags = {name: round(p, 3) for name, p in zip(RISK_TAGS, probs) if p >= threshold}
                    results[orig_idx] = {"score": round(score, 4), "tags": tags}
    return results

@app.post("/check")
def check_action(req: ActionRequest):
    return score_actions([format_action(req)], [req.tag_threshold])[0]

@app.post("/check_batch")
def check_batch(req: BatchActionRequest):
    if not req.actions:
        return {"results": []}
    formatted = [format_action(action) for action in req.actions]
    thresholds = [
        action.tag_threshold
        if ("tag_threshold" in action.model_fields_set or req.tag_threshold is None)
        else req.tag_threshold
        for action in req.actions
    ]
    return {"results": score_actions(formatted, thresholds)}
'''
    with open("server_v2.py", "w", encoding="utf-8") as f:
        f.write(code)
    print("📝 Generated server_v2.py automatically.")

if __name__ == "__main__":
    main()
