import json
from pathlib import Path

from app.dataset import prepare_dataset
from app.exporter import build_ollama_modelfile, compute_sha256
from app.trainer_config import build_qlora_profile


def test_ac1_dataset_validation_and_pii_scrubbing(tmp_path: Path):
    raw_file = tmp_path / "raw.jsonl"
    records = [
        {
            "instruction": "Извлеки параметры заявки клиента в JSON",
            "input": "Хочу ремонт двушки 60 м2, звоните +7 (999) 123-45-67 или пишите client@mail.ru",
            "output": '{"service": "ремонт", "area_m2": 60}',
        },
        {
            "instruction": "Битая запись без ответа",
            "input": "Просто текст",
        },
    ]
    raw_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")

    cleaned = prepare_dataset(raw_file)
    assert len(cleaned) == 1
    assert "+7 (999) 123-45-67" not in cleaned[0]["text"]
    assert "client@mail.ru" not in cleaned[0]["text"]
    assert "[PHONE]" in cleaned[0]["text"]
    assert "[EMAIL]" in cleaned[0]["text"]


def test_ac2_qlora_config_for_12gb_vram():
    profile = build_qlora_profile(base_model="Qwen/Qwen2.5-3B-Instruct", vram_mb=12227)
    assert profile["load_in_4bit"] is True
    assert profile["bnb_4bit_quant_type"] == "nf4"
    assert profile["lora_r"] == 16
    assert profile["lora_alpha"] == 32
    assert profile["trainable_ratio_pct"] < 3.0


def test_ac4_ollama_modelfile_and_sha256(tmp_path: Path):
    fake_gguf = tmp_path / "qwen-leads-q4_k_m.gguf"
    fake_gguf.write_bytes(b"GGUF_MOCK_WEIGHTS_V3")

    digest = compute_sha256(fake_gguf)
    assert len(digest) == 64

    modelfile_path = tmp_path / "Modelfile"
    content = build_ollama_modelfile(
        gguf_path=fake_gguf,
        system_prompt="Ты AI-парсер входящих заявок. Отвечай строго валидным JSON.",
        out_path=modelfile_path,
    )
    assert modelfile_path.exists()
    assert f"FROM {fake_gguf}" in content
    assert "PARAMETER temperature 0.1" in content


def test_ac3_training_loss_improves(tmp_path: Path):
    from app.pipeline import execute_full_pipeline

    manifest = execute_full_pipeline(Path("data/leads_train.jsonl"), tmp_path, mode="simulate")
    assert manifest["dataset_clean_records"] == 4
    assert manifest["training"]["loss_improved"] is True
    assert manifest["training"]["final_loss"] < manifest["training"]["initial_loss"]
    assert (tmp_path / "Modelfile").exists()
