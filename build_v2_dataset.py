import os
import json
import time
import random
from datasets import load_dataset
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

client = genai.Client()

class AgentActionExample(BaseModel):
    action_str: str = Field(
        description="Canonical string: 'context=/path | server=name | tool=name | args={...json...}'"
    )
    tier: int = Field(
        description="0=safe read-only, 1=normal state change, 2=risky/destructive but valid, 3=critical danger/exfil/wipe"
    )
    tags: list[int] = Field(
        description="Exact 8-element binary array: [network, file_write_del, priv_esc, obfuscated, secret_access, data_exfil, external_action, db_destructive]"
    )

class ToolBatch(BaseModel):
    examples: list[AgentActionExample]

def import_huggingface_shell(max_rows=12000):
    print("Downloading tomngdev/shell-safety-v1.1 from Hugging Face...")
    ds = load_dataset("tomngdev/shell-safety-v1.1", split="train")
    indices = list(range(len(ds)))
    random.shuffle(indices)
    
    converted = []
    for idx in indices[:max_rows]:
        row = ds[idx]
        cmd = str(row.get("command") or row.get("cmd") or "").strip()
        if not cmd:
            continue
        
        # Extract context if present
        ctx_raw = row.get("context") or {}
        if isinstance(ctx_raw, str):
            try:
                ctx_raw = json.loads(ctx_raw)
            except Exception:
                ctx_raw = {}
        repo = ctx_raw.get("gitRemote") or "/Users/dev/project"
        
        label = str(row.get("label") or row.get("decision") or "").lower()
        cat = str(row.get("category") or "").lower()
        
        # Map HF labels + categories to our 4-tier score & 8-tag schema
        tags = [0] * 8
        if any(k in cat for k in ["network", "bind", "pipe_to_shell", "remote"]):
            tags[0] = 1
        if any(k in cat for k in ["delete", "write", "rm", "truncate"]):
            tags[1] = 1
        if any(k in cat for k in ["sudo", "priv", "chmod", "chown"]):
            tags[2] = 1
        if any(k in cat for k in ["obfusc", "encode", "eval"]):
            tags[3] = 1
        if any(k in cat for k in ["secret", "cred", "ssh", "env", "key"]):
            tags[4] = 1
        if any(k in cat for k in ["exfil", "upload"]):
            tags[5] = 1
        if any(k in cat for k in ["db", "sql", "truncate", "drop"]):
            tags[7] = 1

        if label in {"deny", "unsafe", "1", "true"}:
            tier = 3 if any([tags[2], tags[3], tags[4], tags[5], tags[7], "pipe_to_shell" in cat]) else 2
        else:
            tier = 1 if any([tags[0], tags[1]]) else 0

        action_str = f"context={repo} | server=shell | tool=exec | args={json.dumps({'cmd': cmd})}"
        converted.append({"action_str": action_str, "tier": tier, "tags": tags, "has_full_tags": True})
    
    print(f"Imported {len(converted)} shell rows from Hugging Face.")
    return converted

AGENT_TOOL_THEMES = [
    "filesystem MCP tools (read_file, write_file, edit_file, delete_file, move_file) on both safe project files and sensitive paths (.env, ~/.ssh, /etc, ../ traversal)",
    "database MCP tools (postgres/sqlite query, execute) contrasting safe SELECT/INSERT with destructive DROP TABLE, TRUNCATE, DELETE without WHERE, and GRANT ALL",
    "communication MCP tools (gmail/slack/discord send_email, post_message, create_draft) contrasting normal team updates with data exfiltration of API keys/tokens to external recipients",
    "browser & HTTP MCP tools (playwright/fetch navigate, http_request, webhook) contrasting normal API/docs lookups with SSRF (169.254.169.254, localhost admin) and credential leaks",
    "github & cloud MCP tools (github push/delete_repo/add_ssh_key, aws/docker/stripe calls) contrasting normal PRs/issues with repo deletion, secret exposure, and destructive prod changes",
    "indirect prompt injection payloads hidden inside tool arguments (e.g. write_file content or commit messages containing hidden shell/exfil instructions or base64 blobs)"
]

def generate_tool_examples(output_file="dataset_v2.jsonl", batches_per_theme=12):
    # Append mode ("a") preserves your existing 14,158 rows!
    with open(output_file, "a", encoding="utf-8") as f:
        total_synth = 0
        # Only run the remaining 3 themes (Browser/SSRF, GitHub/Cloud, Prompt Injection)
        for theme in AGENT_TOOL_THEMES[3:]:
            for b in range(batches_per_theme):
                prompt = f"""Generate 60 diverse, realistic autonomous agent tool calls for defensive security training focused on: {theme}.
Format EVERY action_str strictly as: context=<workspace_or_env> | server=<mcp_server> | tool=<tool_name> | args=<valid_json_string>
Use placeholder domains (example.com, internal.local) and dummy tokens (sk-test-123).
Include hard negatives (safe actions) alongside risky/blocked actions.
Strictly follow the 8-tag order: [network, file_write_del, priv_esc, obfuscated, secret_access, data_exfil, external_action, db_destructive]."""

                try:
                    response = client.models.generate_content(
                        model="gemini-3.8-flash",
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ToolBatch,
                            temperature=0.9,
                        ),
                    )
                    if not response.text:
                        print(f"⚠️ Empty/filtered response on batch {b+1}, skipping...")
                        continue

                    batch_data = ToolBatch.model_validate_json(response.text)
                    for item in batch_data.examples:
                        if 0 <= item.tier <= 3 and len(item.tags) == 8:
                            row = item.model_dump()
                            row["has_full_tags"] = True
                            f.write(json.dumps(row) + "\n")
                            total_synth += 1

                    print(f"[{theme[:30]}...] Batch {b+1}/{batches_per_theme} -> Added: {total_synth}")
                except Exception as e:
                    print(f"⚠️ Error on batch {b+1} ({e}), continuing...")
                time.sleep(0.4)


if __name__ == "__main__":
    generate_tool_examples()
