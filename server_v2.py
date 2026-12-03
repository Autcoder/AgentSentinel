from fastapi import FastAPI
from pydantic import BaseModel
import torch
from model import AgentSentinel, RISK_TAGS

app = FastAPI(title="AgentSentinel v2")
device = torch.device("cpu")
torch.set_num_threads(2)

model = AgentSentinel().to(device)
model.load_state_dict(torch.load("agent_sentinel_v2.pt", map_location=device))
model.eval()

class ActionRequest(BaseModel):
    context: str = "/Users/dev/project"
    server: str = "shell"
    tool: str = "exec"
    args: dict | str
    tag_threshold: float = 0.4

@app.post("/check")
def check_action(req: ActionRequest):
    import json
    args_str = req.args if isinstance(req.args, str) else json.dumps(req.args)
    formatted = f"context={req.context} | server={req.server} | tool={req.tool} | args={args_str}"
    with torch.inference_mode():
        tokens = model.encode_text([formatted], device)
        score, _, tag_logits = model(tokens)
        probs = torch.sigmoid(tag_logits)[0].tolist()
    tags = {name: round(p, 3) for name, p in zip(RISK_TAGS, probs) if p >= req.tag_threshold}
    return {"score": round(score.item(), 4), "tags": tags}
