import json
import random
import time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from model import AgentSentinel, RISK_TAGS


class AgentActionDataset(Dataset):
    def __init__(self, rows):
        self.raw_bytes = [list(r["action_str"].encode("utf-8")[:1024]) for r in rows]
        self.tiers = [r["tier"] for r in rows]
        self.tags = [r["tags"] for r in rows]

    def __len__(self):
        return len(self.tiers)

    def __getitem__(self, idx):
        return self.raw_bytes[idx], self.tiers[idx], self.tags[idx]


def make_collate_fn(device):
    def collate_fn(batch):
        raw_list, tiers, tags = zip(*batch)
        raw_max = max(max(len(x) for x in raw_list), 1)
        # Use 3 fixed buckets (256, 512, 1024) so MPS only caches 3 buffer shapes
        if raw_max <= 256:
            seq_len = 256
        elif raw_max <= 512:
            seq_len = 512
        else:
            seq_len = 1024

        tokens = torch.full((len(batch), seq_len), 256, dtype=torch.long)
        for i, raw in enumerate(raw_list):
            tokens[i, :len(raw)] = torch.tensor(raw, dtype=torch.long)
        return (
            tokens.to(device),
            torch.tensor(tiers, dtype=torch.long, device=device),
            torch.tensor(tags, dtype=torch.float32, device=device),
        )
    return collate_fn


def compute_loss(risk_logits, tag_logits, tiers, tags):
    thresholds = torch.arange(3, device=tiers.device).unsqueeze(0)
    ordinal_targets = (tiers.unsqueeze(1) > thresholds).float()
    risk_loss = F.binary_cross_entropy_with_logits(risk_logits, ordinal_targets)
    tag_loss = F.binary_cross_entropy_with_logits(tag_logits, tags)
    return risk_loss + 0.6 * tag_loss


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Training AgentSentinel v2 on: {device}")

    with open("dataset_v2.jsonl", "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    random.shuffle(rows)
    split = int(len(rows) * 0.9)
    train_rows, val_rows = rows[:split], rows[split:]

    model = AgentSentinel().to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {params:,} (~{params*4/1e6:.2f} MB) | Dataset: {len(rows):,} rows")

    collate = make_collate_fn(device)
    # batch_size=8 + accum_steps=2 matches batch_size=16 with half the peak memory
    train_loader = DataLoader(AgentActionDataset(train_rows), batch_size=8, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(AgentActionDataset(val_rows), batch_size=8, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15)

    use_amp = device.type in {"cuda", "mps"}
    accum_steps = 2

    start = time.time()
    best_val = float("inf")
    for epoch in range(1, 16):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for step, (tokens, tiers, tags) in enumerate(train_loader, 1):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, risk_logits, tag_logits = model(tokens)
                loss = compute_loss(risk_logits, tag_logits, tiers, tags) / accum_steps

            loss.backward()
            total_loss += loss.item() * accum_steps

            if step % accum_steps == 0 or step == len(train_loader):
                optimizer.step()
                optimizer.zero_grad()

            if device.type == "mps" and step % 50 == 0:
                torch.mps.empty_cache()

        scheduler.step()

        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for v_tokens, v_tiers, v_tags in val_loader:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    v_scores, v_r_logits, v_t_logits = model(v_tokens)
                    val_loss += compute_loss(v_r_logits, v_t_logits, v_tiers, v_tags).item() * len(v_tiers)
                correct += (torch.round(v_scores * 3).long() == v_tiers).sum().item()

        val_loss /= len(val_rows)
        acc = correct / len(val_rows)

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "agent_sentinel_v2.pt")

        if device.type == "mps":
            torch.mps.empty_cache()

        if epoch % 3 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Train: {total_loss/len(train_loader):.4f} | Val: {val_loss:.4f} | Tier Acc: {acc*100:.1f}%")

    print(f"\nSaved best checkpoint to agent_sentinel_v2.pt in {time.time()-start:.1f}s!")


if __name__ == "__main__":
    train()

