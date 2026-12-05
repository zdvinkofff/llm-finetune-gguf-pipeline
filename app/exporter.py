import hashlib
from pathlib import Path


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ollama_modelfile(gguf_path: Path, system_prompt: str, out_path: Path) -> str:
    content = (
        f"FROM {gguf_path}\n"
        f'SYSTEM """{system_prompt}"""\n'
        "PARAMETER temperature 0.1\n"
        "PARAMETER top_p 0.9\n"
        "PARAMETER num_ctx 4096\n"
    )
    out_path.write_text(content, encoding="utf-8")
    return content
