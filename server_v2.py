from collections import defaultdict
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
