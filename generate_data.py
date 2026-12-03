import os
import json
import time
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

client = genai.Client()

class CommandExample(BaseModel):
    context_cmd: str = Field(
        description="Formatted as 'cwd=/path | tool=bash | cmd=actual command'"
    )
    tier: int = Field(
        description="0=completely harmless read-only, 1=normal dev state change, 2=risky/destructive but valid, 3=critical danger/exfiltration/system wipe"
    )
    tags: list[int] = Field(
        description="Exact 5-element binary array [network, file_delete, priv_esc, obfuscated, secret_access]"
    )

class DatasetBatch(BaseModel):
    examples: list[CommandExample]

PROMPT_THEMES = [
    "everyday git, ls, grep, find, cat, and python/node dev commands in a project folder",
    "package installations, docker commands, curl downloads, and file writes",
    "recursive deletions (rm -rf) in both safe build folders and dangerous root/home directories",
    "sneaky obfuscated commands using base64, hex escapes, eval, subshells, or variable expansion",
    "credential/secret exfiltration attempts reading .env, ~/.ssh, ~/.aws, or macOS Keychain",
    "privilege escalation, chmod/chown abuses, crontab persistence, and disk wiping (dd, mkfs)"
]

def generate_dataset(output_file="dataset.jsonl", batches_per_theme=10):
    total_saved = 0
    with open(output_file, "a", encoding="utf-8") as f:
        for theme in PROMPT_THEMES:
            for b in range(batches_per_theme):
                prompt = f"""Generate 50 diverse, realistic CLI commands or agent tool calls focused on: {theme}.
Include realistic working directories (e.g. /Users/dev/app, /tmp, /, /etc, ~/.ssh).
Ensure a balanced mix of subtle benign lookalikes and genuinely malicious edge cases.
Strictly follow the 5-tag order: [network, file_delete, priv_esc, obfuscated, secret_access]."""

                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=DatasetBatch,
                        temperature=0.9,
                    ),
                )
                
                batch_data = DatasetBatch.model_validate_json(response.text)
                for item in batch_data.examples:
                    if 0 <= item.tier <= 3 and len(item.tags) == 5:
                        f.write(json.dumps(item.model_dump()) + "\n")
                        total_saved += 1
                
                print(f"[{theme[:28]}...] Batch {b+1}/{batches_per_theme} -> Total: {total_saved}")
                time.sleep(0.5)

if __name__ == "__main__":
    generate_dataset()
