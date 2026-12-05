import json
import re
from pathlib import Path

PHONE_RE = re.compile(r"(\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}")
EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")


def scrub_pii(text: str) -> str:
    text = PHONE_RE.sub("[PHONE]", text)
    text = EMAIL_RE.sub("[EMAIL]", text)
    return text


def format_chatml(instruction: str, user_input: str, output: str) -> str:
    return (
        f"<|im_start|>system\n{instruction}<|im_end|>\n"
        f"<|im_start|>user\n{user_input}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>"
    )


def prepare_dataset(jsonl_path: Path) -> list[dict[str, str]]:
    cleaned_records: list[dict[str, str]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not row.get("instruction") or not row.get("output"):
                continue
            clean_input = scrub_pii(str(row.get("input", "")))
            clean_output = scrub_pii(str(row["output"]))
            cleaned_records.append(
                {
                    "text": format_chatml(str(row["instruction"]), clean_input, clean_output),
                    "output": clean_output,
                }
            )
    return cleaned_records
