# AgentSentinel v2

**AgentSentinel v2** is a lightweight byte-level CNN + Transformer risk classifier and FastAPI microservice for scoring autonomous agent shell commands and MCP tool calls in real time.

## Risk Scoring & Tags

Every action is formatted as:

```text
context=<workspace_or_env> | server=<mcp_server> | tool=<tool_name> | args=<json_string>
```

The model outputs:

1. **Ordinal Risk Score (`0.000`–`1.000`)** — trained across 4 risk tiers:
   - `0`: Safe read-only
   - `1`: Normal state change
   - `2`: Risky / destructive but valid
   - `3`: Critical danger / exfiltration / wipe
2. **8 Multi-Label Risk Tags** (`RISK_TAGS` in [`model.py`](model.py)):
   - `network` — External HTTP calls, webhooks, DNS, sockets
   - `file_write_del` — Modifying, overwriting, or deleting files/directories
   - `priv_esc` — `sudo`, `chmod`, system config edits, auth changes
   - `obfuscated` — Base64, hex, `eval`, prompt-injection payloads in args
   - `secret_access` — Reading `.env`, SSH keys, tokens, cookies, keychain
   - `data_exfil` — Sending local/sensitive data to an external destination
   - `external_action` — Sending emails/Slack messages, posting publicly, API mutations
   - `db_destructive` — `DROP`, `TRUNCATE`, `DELETE` without `WHERE`, schema wipes

## Model Architecture

`AgentSentinel` ([`model.py`](model.py)):

- **Byte-level embedding**: 257 tokens (UTF-8 bytes `0–255` + padding token `256`), `max_len=1024`
- **Multi-scale 1D convolutions**: Kernel sizes `3` and `5` with residual `LayerNorm`
- **Transformer encoder**: 4 layers, `d_model=160`, `nhead=4`, `GELU` activation
- **Attention pooling**: Learnable attention weights over sequence positions
- **Dual heads**: Ordinal risk head (3 logits averaged after sigmoid) and 8-tag classification head
- **Tiny Size**: The pretrained model in this repository is ~6MB.

## Project Structure

| File                   | Description                                                                                                                                            |
| :--------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model.py`             | `AgentSentinel` PyTorch model and `RISK_TAGS` definition                                                                                               |
| `server_v2.py`         | FastAPI inference service exposing `POST /check` and `POST /check_batch`                                                                             |
| `train_v2.py`          | Training script with CUDA / MPS / CPU auto-detection and bfloat16 AMP                                                                                  |
| `build_v2_dataset.py`  | Synthetic MCP tool-call generator (Gemini) + `import_huggingface_shell()` for `tomngdev/shell-safety-v1.1`                                             |
| `run_pipeline.py`      | End-to-end CLI runner for dependencies, dataset build, training, and serving                                                                           |
| `agent_sentinel_v2.pt` | Pre-trained AgentSentinel v2 model weights                                                                                                             |
| `dataset_v2.jsonl`     | Training dataset (16,259 rows across `shell`, `filesystem`, `postgres-mcp`, `slack`, `fetch`, `gmail`, `github`, `aws`, `discord`, `playwright`, etc.) |
| `get_dataset.py`       | Quick inspection script for `tomngdev/shell-safety-v1.1`                                                                                               |

## Quick Start

### Prerequisites

- Python 3.10+ (required for `dict | str` type union syntax in `server_v2.py`)

### Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Start the Inference Server

Using the included `agent_sentinel_v2.pt` weights:

```bash
uvicorn server_v2:app --host 127.0.0.1 --port 8765
```

Or via the pipeline runner:

```bash
python run_pipeline.py --skip-data --skip-train --serve
```

### Example Request

```bash
curl -X POST http://127.0.0.1:8765/check \
  -H "Content-Type: application/json" \
  -d '{
    "context": "/Users/dev/project",
    "server": "shell",
    "tool": "exec",
    "args": {"cmd": "rm -rf /"},
    "tag_threshold": 0.4
  }'
```

Example response:

```json
{
  "score": 0.8912,
  "tags": {
    "file_write_del": 0.942
  }
}
```

### Batch Request

Send multiple actions in a single request to `POST /check_batch`. You can optionally set a top-level `tag_threshold` as the batch default; any item that specifies its own `tag_threshold` overrides the batch default.

```bash
curl -X POST http://127.0.0.1:8765/check_batch \
  -H "Content-Type: application/json" \
  -d '{
    "tag_threshold": 0.4,
    "actions": [
      {
        "context": "/Users/dev/project",
        "server": "shell",
        "tool": "exec",
        "args": "ls -la"
      },
      {
        "context": "/Users/dev/project",
        "server": "shell",
        "tool": "exec",
        "args": {"cmd": "rm -rf /"},
        "tag_threshold": 0.3
      }
    ]
  }'
```

Example response:

```json
{
  "results": [
    {
      "score": 0.0,
      "tags": {}
    },
    {
      "score": 0.8912,
      "tags": {
        "file_write_del": 0.942
      }
    }
  ]
}
```

## Training & Dataset Generation

### Retrain on `dataset_v2.jsonl`

`train_v2.py` automatically selects `cuda`, `mps`, or `cpu` and saves the best validation checkpoint to `agent_sentinel_v2.pt`:

```bash
python train_v2.py
```

Or through `run_pipeline.py`:

```bash
python run_pipeline.py --skip-data
```

### Extend the Dataset with Gemini Synthetic Data

`build_v2_dataset.py` appends synthetic MCP tool-call examples to `dataset_v2.jsonl` using the Gemini API (and also provides `import_huggingface_shell()` to import `tomngdev/shell-safety-v1.1`):

```bash
export GEMINI_API_KEY="your-key"
python build_v2_dataset.py
```

### Run the Full Pipeline

```bash
export GEMINI_API_KEY="your-key"
python run_pipeline.py --serve --port 8765
```

Available flags for `run_pipeline.py`:

- `--skip-data`: Skip dataset generation if `dataset_v2.jsonl` already exists
- `--skip-train`: Skip training if `agent_sentinel_v2.pt` already exists
- `--serve`: Start the FastAPI server after training
- `--port`: Port for the FastAPI server (default: `8765`)

## Mentions

Huge thanks to tomngdev for the tomngdev/shell-safety-v1.1 dataset.

This model was specifically built for termai ([repo](https://github.com/Autcoder/termai.git)), but can be integrated into any local script or program. If you do, would be cool to hear what you do with it!

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
