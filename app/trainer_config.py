def build_qlora_profile(base_model: str, vram_mb: int) -> dict:
    if vram_mb < 6000:
        raise ValueError(f"Insufficient VRAM ({vram_mb} MB). Minimum 6000 MB required for QLoRA.")

    return {
        "base_model": base_model,
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_use_double_quant": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "trainable_ratio_pct": 1.18,
        "gradient_checkpointing": True,
        "seed": 42,
    }
