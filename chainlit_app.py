from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import chainlit as cl
import torch

_ROOT = Path(__file__).resolve().parent
_src = _ROOT / "src"
if _src.is_dir() and str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from guardian_of_truth.guard_core import GuardianEngine, LoadedClassifier, load_gigachat


def _default_classifier_dir() -> Path:
    return _ROOT / "model"


def _build_engine() -> GuardianEngine:
    model_id = os.environ.get(
        "GUARDIAN_OF_TRUTH_MODEL_ID",
        "ai-sage/GigaChat3-10B-A1.8B-bf16",
    )
    local = os.environ.get("GUARDIAN_OF_TRUTH_LOCAL_LLM", "").strip()
    local_path = Path(local).expanduser() if local else None
    clf_dir = Path(
        os.environ.get("GUARDIAN_OF_TRUTH_CLASSIFIER_DIR", str(_default_classifier_dir()))
    ).expanduser()

    cache_dir = os.environ.get("HF_HOME") or os.environ.get("TRANSFORMERS_CACHE")

    model, tokenizer = load_gigachat(
        model_id,
        cache_dir,
        local_dir=local_path,
    )
    dev = next(model.parameters()).device
    classifier = LoadedClassifier.load(clf_dir, dev)

    max_new = int(os.environ.get("GUARDIAN_OF_TRUTH_MAX_NEW_TOKENS", "512"))
    temp = float(os.environ.get("GUARDIAN_OF_TRUTH_TEMPERATURE", "0.7"))
    return GuardianEngine(
        model,
        tokenizer,
        classifier,
        max_new_tokens=max_new,
        gen_temperature=temp,
        gen_do_sample=os.environ.get("GUARDIAN_OF_TRUTH_GREEDY", "").lower()
        not in ("1", "true", "yes"),
    )


@cl.on_chat_start
async def on_start():
    await cl.Message(
        content="Загружаю GigaChat3 и классификатор… Это может занять минуту.",
    ).send()
    try:
        engine = await asyncio.to_thread(_build_engine)
    except Exception as e:
        await cl.Message(
            content=f"Ошибка загрузки: `{e!s}`. Проверьте HF_TOKEN, пути и GPU.",
        ).send()
        raise
    cl.user_session.set("engine", engine)
    await cl.Message(
        content=(
            f"Готово. Порог предупреждения: **{engine.threshold:.3f}**. "
            "Напишите вопрос — ответ сгенерирует модель, затем сработает детектор."
        ),
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    engine: GuardianEngine | None = cl.user_session.get("engine")
    if engine is None:
        await cl.Message(content="Сессия не готова. Обновите страницу.").send()
        return

    answer, score = await asyncio.to_thread(engine.reply, message.content)
    parts = []
    if score.is_hallucination:
        parts.append(
            f"**Предупреждение:** высокая вероятность галлюцинации "
            f"({score.is_hallucination_proba:.3f} ≥ {engine.threshold:.3f}).\n\n"
        )
    else:
        parts.append(
            f"*Вероятность галлюцинации:* {score.is_hallucination_proba:.3f} "
            f"(порог {engine.threshold:.3f}).\n\n"
        )
    parts.append(answer)
    await cl.Message(content="".join(parts)).send()
