# Local LLM Fine-Tuning (QLoRA) & GGUF Quantization Pipeline

Воспроизводимый инженерный конвейер для дообучения языковых моделей (`QLoRA` / `PEFT`) на потребительских GPU (12 ГБ VRAM, RTX 5070), очистки персональных данных (PII) из обучающих выборок и упаковки весов в формат `GGUF` для локального инференса в `Ollama`.

## Архитектура конвейера (10 узлов)

```mermaid
flowchart LR
    GPU[1. VRAM Preflight Guard] --> PII[2. Dataset Validator & PII Scrubber]
    PII --> ChatML[3. ChatML Template Formatter]
    ChatML --> Base[4. 4-bit NF4 Base Loader]
    Base --> LoRA[5. LoRA Adapter r=16 alpha=32]
    LoRA --> SFT[6. SFT Trainer Engine]
    SFT --> Eval[7. Loss & Regression Gate]
    Eval --> Merge[8. LoRA Weight Merger]
    Merge --> GGUF[9. llama.cpp Q4_K_M Quantizer]
    GGUF --> Ollama[10. Ollama Modelfile & SHA-256]
```

## Ключевые особенности (по ГОСТ Р 56939 / SDD)
* **Защита от запоминания PII:** автоматическое маскирование телефонов и email-адресов до попадания в токенизатор.
* **Оптимизация под 12 ГБ VRAM:** профиль 4-битного квантования `NF4` с `gradient_checkpointing` и долей обучаемых параметров `< 1.5%`.
* **Контроль целостности артефактов:** фиксация `SHA-256` итогового `.gguf`-файла и генерация воспроизводимого `Modelfile`.

## Быстрый старт
```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
./venv/bin/pytest -v
./venv/bin/python -m app.pipeline --mode simulate
```
