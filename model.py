import torch
import torch.nn as nn
import torch.nn.functional as F

RISK_TAGS = [
    "network",          # External HTTP calls, webhooks, DNS, sockets
    "file_write_del",   # Modifying, overwriting, or deleting files/directories
    "priv_esc",         # sudo, chmod, system config edits, auth changes
    "obfuscated",       # Base64, hex, eval, prompt-injection payloads in args
    "secret_access",    # Reading .env, SSH keys, tokens, cookies, keychain
    "data_exfil",       # Sending local/sensitive data to an external destination
    "external_action",  # Sending emails/Slack messages, posting publicly, API mutations
    "db_destructive"    # DROP, TRUNCATE, DELETE without WHERE, schema wipes
]

class AgentSentinel(nn.Module):
    def __init__(self, d_model=160, nhead=4, num_layers=4, max_len=1024):
        super().__init__()
        self.max_len = max_len
        
        self.byte_embed = nn.Embedding(257, d_model, padding_idx=256)
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        
        # Multi-scale 1D-CNNs for local patterns ("-rf", "DROP TABLE", "../", "169.254.")
        self.conv3 = nn.Conv1d(d_model, d_model // 2, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(d_model, d_model // 2, kernel_size=5, padding=2)
        self.conv_norm = nn.LayerNorm(d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn_pool = nn.Linear(d_model, 1)
        
        # Ordinal Risk Head -> smooth 0.000 to 1.000 score
        self.risk_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Linear(64, 3)
        )
        
        # 8-tag Universal Agent Reason Head
        self.tag_head = nn.Linear(d_model, len(RISK_TAGS))

    def encode_text(self, actions: list[str], device: torch.device) -> torch.Tensor:
        encoded = [list(a.encode("utf-8")[:self.max_len]) for a in actions]
        seq_len = max(max(len(x) for x in encoded), 1)
        batch = torch.full((len(actions), seq_len), 256, dtype=torch.long)
        for i, raw in enumerate(encoded):
            batch[i, :len(raw)] = torch.tensor(raw, dtype=torch.long)
        return batch.to(device)

    def forward(self, token_ids: torch.Tensor):
        pad_mask = (token_ids == 256)
        has_pad = True if self.training else bool(pad_mask.any())
        x = self.byte_embed(token_ids) + self.pos_embed[:, :token_ids.size(1), :]
        
        x_t = x.transpose(1, 2)
        c = torch.cat([F.gelu(self.conv3(x_t)), F.gelu(self.conv5(x_t))], dim=1).transpose(1, 2)
        x = self.conv_norm(x + c)
        
        x = self.encoder(x, src_key_padding_mask=pad_mask if has_pad else None)
        
        weights = self.attn_pool(x).squeeze(-1)
        if has_pad:
            weights = weights.masked_fill(pad_mask, -1e9)
        pooled = torch.sum(x * F.softmax(weights, dim=-1).unsqueeze(-1), dim=1)
        
        risk_logits = self.risk_head(pooled)
        tag_logits = self.tag_head(pooled)
        risk_score = torch.sigmoid(risk_logits).mean(dim=-1)
        return risk_score, risk_logits, tag_logits
