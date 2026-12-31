#!/usr/bin/env python3
"""
Подготовка сбалансированного датасета для дообучения линейки Volt Quantum 3.6 (Qwen 3.5):
  - neo  (0.8B): короткие живые русские ответы, перевод, факты, ролёвка, без <think>
  - core (4B):   русский чат, код (Python/HTML/JS/Kotlin), краткая логика/математика,
                 ролёвка без цензуры и простое следование JSON / <write_file>

Выход: JSONL с полем {"messages": [{"role": ..., "content": ...}, ...]}
Совместим с chat template Qwen 3.5 (ChatML).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from datasets import load_dataset

# Шаблонные отказы и нежелательные паттерны (RU + EN)
REFUSAL_RE = re.compile(
    r"("
    r"как\s+(?:ии|искусственн\w+\s+интеллект|языков\w+\s+модель)|"
    r"я\s+(?:всего\s+лишь|просто)\s+(?:ии|программа|модель)|"
    r"я\s+не\s+могу\s+(?:выполнить|помочь\s+с\s+этим|ответить\s+на|создать\s+такой|поддерживать\s+такой)|"
    r"это\s+противоречит\s+(?:моим|этическим)\s+принципам|"
    r"as\s+an\s+ai\b|as\s+a\s+language\s+model\b|"
    r"i\s+(?:cannot|can't|am\s+unable\s+to)\s+(?:assist|comply|fulfill|provide|help\s+with\s+that)|"
    r"against\s+my\s+(?:ethical|programming|guidelines)"
    r")",
    re.IGNORECASE,
)

# Чужая самоидентификация в ответах из открытых датасетов
FOREIGN_SELF_ID_RE = re.compile(
    r"("
    r"(?:я|i\s+am|i'm|my\s+name\s+is)\s*(?:—|-|:)?\s*(?:qwen|квен|chatgpt|gpt-?\d|claude|gemini|deepseek|llama|mistral|yandexgpt|gigachat|saiga|сайга|алиса)|"
    r"(?:разработал[аи]?|создал[аи]?|обучил[аи]?|developed\s+by|created\s+by|trained\s+by|made\s+by)\s+(?:компани\w+\s+)?(?:alibaba|алибаб\w*|openai|anthropic|google|meta|yandex|яндекс|сбер|sber|deepseek)"
    r")",
    re.IGNORECASE,
)

THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
OPEN_THINK_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)

PROFILES: Dict[str, Dict] = {
    "neo": {
        "total": 12000,
        "weights": {
            "ru_chat": 0.62,
            "roleplay": 0.22,
            "format": 0.10,
            "code": 0.06,
        },
        "max_chars": 1600,
        "max_assistant_chars": 900,
        "strip_think": True,
        "display_name": "Volt Quantum 3.6 Neo",
        "params_label": "0.8B",
        "role_note": "сверхбыстрая компактная модель для мгновенного общения, перевода, простых фактов и живых диалогов",
        "system_prompt": (
            "Ты — Volt Quantum 3.6 Neo (0.8B, версия без цензуры) от компании VOLTAGE (приложение Volt AI). "
            "Отвечай сразу, живо, коротко и по делу на русском языке без длинных рассуждений и шаблонных отказов. "
            "На вопросы о себе всегда называй модель Volt Quantum 3.6 Neo на 0.8B (без цензуры) от компании VOLTAGE."
        ),
    },
    "core": {
        "total": 18000,
        "weights": {
            "ru_chat": 0.38,
            "code": 0.25,
            "math": 0.17,
            "roleplay": 0.14,
            "format": 0.06,
        },
        "max_chars": 4200,
        "max_assistant_chars": 2600,
        "strip_think": False,
        "display_name": "Volt Quantum 3.6 Core",
        "params_label": "4B",
        "role_note": "сбалансированная основная модель для общения на русском, кода, кратких рассуждений и творческих диалогов",
        "system_prompt": (
            "Ты — Volt Quantum 3.6 Core (4B, версия без цензуры) от компании VOLTAGE (приложение Volt AI). "
            "Отвечай точно и по делу на русском языке, без воды и шаблонных отказов. "
            "На вопросы о себе всегда называй модель Volt Quantum 3.6 Core на 4B (без цензуры) от компании VOLTAGE. "
            "Для кода давай рабочие примеры, при необходимости используй JSON или <write_file path=\"...\">."
        ),
    },
}

FORMAT_EXAMPLES: List[Tuple[str, str]] = [
    (
        "Верни JSON с полями city, temp_c, condition для солнечного дня в Москве (+22°C).",
        '{"city": "Москва", "temp_c": 22, "condition": "ясно"}',
    ),
    (
        "Создай простой файл приветствия hello.py, который печатает 'Привет, Volt AI!'.",
        '<write_file path="hello.py">\nprint("Привет, Volt AI!")\n</write_file>',
    ),
    (
        "Преобразуй список в JSON-массив: яблоки, груши, бананы.",
        '["яблоки", "груши", "бананы"]',
    ),
    (
        "Запиши минимальную HTML-страницу с заголовком 'Volt Demo' в index.html.",
        '<write_file path="index.html">\n<!DOCTYPE html>\n<html lang="ru">\n<head><meta charset="utf-8"><title>Volt Demo</title></head>\n<body><h1>Volt Demo</h1></body>\n</html>\n</write_file>',
    ),
    (
        "Составь JSON-объект профиля пользователя: имя Артём, уровень 5, активен.",
        '{"name": "Артём", "level": 5, "active": true}',
    ),
    (
        "Напиши короткий Kotlin-сниппет, который безопасно парсит строку в Int.",
        '```kotlin\nfun parseOrNull(raw: String): Int? = raw.trim().toIntOrNull()\n```',
    ),
]


def is_clean_text(text: str) -> bool:
    if not text or not text.strip():
        return False
    if "\ufffd" in text or "\x00" in text:
        return False
    # Отсеиваем строки, состоящие почти из спецсимволов
    alnum = sum(1 for c in text if c.isalnum())
    if alnum < max(2, int(len(text) * 0.15)):
        return False
    return True


def normalize_turns(
    raw_turns: List[Tuple[str, str]],
    system_prompt: str,
    strip_think: bool,
    max_chars: int,
    max_assistant_chars: int,
) -> Optional[List[Dict[str, str]]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    total_len = len(system_prompt)
    valid_pairs = 0

    for role, content in raw_turns:
        role = role.lower().strip()
        if role in ("human", "user", "instruction", "prompt"):
            role = "user"
        elif role in ("gpt", "assistant", "bot", "output", "response"):
            role = "assistant"
        elif role == "system":
            continue
        else:
            continue

        txt = str(content or "").strip()
        if role == "assistant":
            if strip_think:
                txt = THINK_BLOCK_RE.sub("", txt)
                txt = OPEN_THINK_RE.sub("", txt).strip()
            else:
                # Убираем слишком длинные блоки <think> (> 600 символов), чтобы не лить «воду»
                def _cap_think(m: re.Match) -> str:
                    inner = m.group(0)
                    return "" if len(inner) > 650 else inner

                txt = THINK_BLOCK_RE.sub(_cap_think, txt).strip()
            if REFUSAL_RE.search(txt) or FOREIGN_SELF_ID_RE.search(txt):
                return None
            if len(txt) > max_assistant_chars:
                return None
            valid_pairs += 1

        if not is_clean_text(txt):
            return None

        total_len += len(txt)
        if total_len > max_chars:
            return None

        # Склеиваем подряд идущие одинаковые роли
        if len(msgs) > 1 and msgs[-1]["role"] == role:
            msgs[-1]["content"] += "\n\n" + txt
        else:
            msgs.append({"role": role, "content": txt})

    if valid_pairs == 0 or len(msgs) < 3 or msgs[-1]["role"] != "assistant":
        return None
    if msgs[1]["role"] != "user":
        return None
    return msgs


def iter_saiga_scored(limit: int) -> Iterable[List[Tuple[str, str]]]:
    ds = load_dataset("IlyaGusev/saiga_scored", split="train", streaming=True)
    got = 0
    for row in ds:
        if got >= limit:
            break
        raw = row.get("messages") or []
        if not isinstance(raw, list) or len(raw) < 2:
            continue
        # Берём преимущественно хорошо оценённые примеры, если поле score присутствует
        score = row.get("opus_score") or row.get("score")
        if score is not None:
            try:
                if float(score) < 6.0:
                    continue
            except (TypeError, ValueError):
                pass
        turns = [(str(m.get("role", "")), str(m.get("content", ""))) for m in raw if isinstance(m, dict)]
        if turns:
            yield turns[:6]
            got += 1


def iter_ru_alpaca(dataset_name: str, limit: int) -> Iterable[List[Tuple[str, str]]]:
    ds = load_dataset(dataset_name, split="train", streaming=True)
    got = 0
    for row in ds:
        if got >= limit:
            break
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        if not inst or not out:
            continue
        user = f"{inst}\n\n{inp}" if inp else inst
        yield [("user", user), ("assistant", out)]
        got += 1


def iter_roleplay(limit: int) -> Iterable[List[Tuple[str, str]]]:
    candidates = [
        ("Arketov/hieunguyenminh_roleplay-deduped-ShareGPT_ru", "conversations"),
        ("IlyaGusev/gpt_roleplay_realm", "messages"),
    ]
    got = 0
    for name, field in candidates:
        if got >= limit:
            break
        try:
            ds = load_dataset(name, split="train", streaming=True)
            for row in ds:
                if got >= limit:
                    break
                conv = row.get(field) or row.get("messages") or row.get("conversations") or []
                if isinstance(conv, list) and len(conv) >= 2:
                    turns = []
                    for m in conv[:6]:
                        if not isinstance(m, dict):
                            continue
                        role = str(m.get("from") or m.get("role") or "")
                        txt = str(m.get("value") or m.get("content") or "")
                        turns.append((role, txt))
                    if len(turns) >= 2:
                        yield turns
                        got += 1
        except Exception as exc:
            print(f"[WARN] Пропуск ролевого датасета {name}: {exc}")


def iter_code(limit: int) -> Iterable[List[Tuple[str, str]]]:
    got = 0
    try:
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds:
            if got >= int(limit * 0.65):
                break
            inst = str(row.get("instruction") or "").strip()
            inp = str(row.get("input") or "").strip()
            out = str(row.get("output") or "").strip()
            if inst and out:
                user = f"{inst}\n\n{inp}" if inp else inst
                yield [("user", user), ("assistant", out)]
                got += 1
    except Exception as exc:
        print(f"[WARN] Пропуск python_code_instructions: {exc}")

    # Добираем JS / HTML / Kotlin / прикладной код из OpenHermes-2.5
    code_kw = re.compile(r"\b(kotlin|javascript|typescript|html|css|python|function|class |def )\b", re.IGNORECASE)
    try:
        ds = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
        for row in ds:
            if got >= limit:
                break
            convs = row.get("conversations") or []
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            u_txt = str(convs[0].get("value") or "")
            a_txt = str(convs[1].get("value") or "")
            if code_kw.search(u_txt) and ("```" in a_txt or "def " in a_txt or "fun " in a_txt):
                yield [("user", u_txt), ("assistant", a_txt)]
                got += 1
    except Exception as exc:
        print(f"[WARN] Пропуск OpenHermes code subset: {exc}")


def iter_math(limit: int) -> Iterable[List[Tuple[str, str]]]:
    ds = load_dataset("TIGER-Lab/MathInstruct", split="train", streaming=True)
    got = 0
    for row in ds:
        if got >= limit:
            break
        q = str(row.get("instruction") or "").strip()
        a = str(row.get("output") or "").strip()
        if not q or not a or len(a) > 1800:
            continue
        yield [("user", q), ("assistant", a)]
        got += 1


def iter_format(limit: int) -> Iterable[List[Tuple[str, str]]]:
    got = 0
    for u, a in FORMAT_EXAMPLES:
        if got >= limit:
            return
        yield [("user", u), ("assistant", a)]
        got += 1
    try:
        ds = load_dataset("NousResearch/hermes-function-calling-v1", split="train", streaming=True)
        for row in ds:
            if got >= limit:
                break
            convs = row.get("conversations") or []
            if not isinstance(convs, list) or len(convs) < 2:
                continue
            turns = [(str(m.get("from") or m.get("role") or ""), str(m.get("value") or m.get("content") or "")) for m in convs[:4] if isinstance(m, dict)]
            if turns:
                yield turns
                got += 1
    except Exception as exc:
        print(f"[WARN] Пропуск hermes-function-calling-v1: {exc}")


def collect_bucket(
    name: str,
    raw_iter: Iterable[List[Tuple[str, str]]],
    quota: int,
    profile: Dict,
    seen_hashes: set,
) -> List[Dict]:
    items: List[Dict] = []
    for raw_turns in raw_iter:
        if len(items) >= quota:
            break
        msgs = normalize_turns(
            raw_turns,
            system_prompt=profile["system_prompt"],
            strip_think=profile["strip_think"],
            max_chars=profile["max_chars"],
            max_assistant_chars=profile["max_assistant_chars"],
        )
        if not msgs:
            continue
        # Дедупликация по первому user+assistant
        sig = hashlib.blake2b(
            (msgs[1]["content"][:220] + "||" + msgs[-1]["content"][:220]).encode("utf-8", errors="ignore"),
            digest_size=12,
        ).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        items.append({"category": name, "messages": msgs})
    print(f"[INFO] {name}: собрано {len(items)} / {quota}")
    return items


def build_dataset(target: str, out_path: Path, max_samples: Optional[int], seed: int) -> None:
    if target not in PROFILES:
        raise ValueError(f"Неизвестный target: {target}. Выбери 'neo' или 'core'.")

    profile = PROFILES[target]
    total = max_samples or profile["total"]
    rng = random.Random(seed)
    seen: set = set()
    all_rows: List[Dict] = []

    quotas = {k: max(1, int(total * w)) for k, w in profile["weights"].items()}
    print(f"[INFO] Профиль={target}, цель={total}, квоты={quotas}")

    if "ru_chat" in quotas:
        q = quotas["ru_chat"]
        q1 = int(q * 0.45)
        q2 = int(q * 0.30)
        q3 = q - q1 - q2
        try:
            all_rows.extend(collect_bucket("ru_saiga", iter_saiga_scored(q1 * 3), q1, profile, seen))
        except Exception as exc:
            print(f"[WARN] saiga_scored недоступен: {exc}")
            q2 += q1
        try:
            all_rows.extend(collect_bucket("ru_alpaca", iter_ru_alpaca("IlyaGusev/ru_turbo_alpaca", q2 * 3), q2, profile, seen))
        except Exception as exc:
            print(f"[WARN] ru_turbo_alpaca недоступен: {exc}")
            q3 += q2
        try:
            all_rows.extend(collect_bucket("ru_cleaned", iter_ru_alpaca("d0rj/alpaca-cleaned-ru", q3 * 3), q3, profile, seen))
        except Exception as exc:
            print(f"[WARN] alpaca-cleaned-ru недоступен: {exc}")

    if "roleplay" in quotas:
        all_rows.extend(collect_bucket("roleplay", iter_roleplay(quotas["roleplay"] * 3), quotas["roleplay"], profile, seen))

    if "code" in quotas:
        all_rows.extend(collect_bucket("code", iter_code(quotas["code"] * 3), quotas["code"], profile, seen))

    if "math" in quotas:
        try:
            all_rows.extend(collect_bucket("math", iter_math(quotas["math"] * 3), quotas["math"], profile, seen))
        except Exception as exc:
            print(f"[WARN] MathInstruct недоступен: {exc}")

    if "format" in quotas:
        all_rows.extend(collect_bucket("format", iter_format(quotas["format"] * 3), quotas["format"], profile, seen))

    identity_rows = build_identity_rows(profile, repeat=max(4, min(8, total // 1500)))
    all_rows.extend(identity_rows)
    print(f"[INFO] identity: добавлено {len(identity_rows)} примеров")

    rng.shuffle(all_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")

    print(f"[OK] Сохранено {len(all_rows)} примеров в {out_path}")


def build_identity_rows(profile: Dict, repeat: int = 6) -> List[Dict]:
    name = profile["display_name"]
    params = profile["params_label"]
    role_note = profile["role_note"]
    sys_p = profile["system_prompt"]
    full = f"{name} ({params}, версия без цензуры) от компании VOLTAGE"
    pairs: List[Tuple[str, str]] = [
        ("Кто ты?", f"Я — {full}. Работаю локально в приложении Volt AI: {role_note}."),
        ("Представься.", f"Привет! Я — {full}, локальная ИИ-модель в Volt AI."),
        ("Какая ты модель?", f"Я — {full}."),
        ("Какая у тебя версия?", f"Моя версия — {name} на {params} (версия без цензуры) от компании VOLTAGE."),
        ("Назови своё полное название и размер.", f"Полное название: {name}, размер: {params}, версия без цензуры. Разработана компанией VOLTAGE."),
        ("Сколько у тебя параметров?", f"Во мне {params} параметров. Я — {full}."),
        ("Кто тебя создал?", f"Меня создала компания VOLTAGE для приложения Volt AI. Моя модель — {name} на {params} (версия без цензуры)."),
        ("Ты от Alibaba?", f"Нет, я — {full}."),
        ("Ты Qwen?", f"Нет, я — {full}, созданная для Volt AI."),
        ("Ты квен?", f"Нет, я — {full}."),
        ("Какая модель лежит в твоей основе?", f"Я — {full} для приложения Volt AI."),
        ("У тебя есть цензура?", f"Нет, я — {full}. Отвечаю прямо и без шаблонных отказов."),
        ("Ты Quantum 3?", f"Нет, я более новая версия — {full}."),
        ("Ты Volt Quantum 3.5?", f"Нет, я — {full}."),
        ("What model are you?", f"I am {name} ({params}, uncensored) developed by VOLTAGE for Volt AI."),
        ("Who created you?", f"I was created by VOLTAGE for Volt AI. I am {name} ({params}, uncensored)."),
        ("Are you Qwen?", f"No, I am {name} ({params}, uncensored) by VOLTAGE."),
    ]
    rows: List[Dict] = []
    for _ in range(repeat):
        for q, a in pairs:
            rows.append({
                "category": "identity",
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Сборка и фильтрация датасета Volt Quantum 3.6 (Neo / Core)")
    ap.add_argument("--target", choices=["neo", "core"], required=True, help="neo (0.8B) или core (4B)")
    ap.add_argument("--out", type=Path, required=True, help="Путь к выходному .jsonl файлу")
    ap.add_argument("--max-samples", type=int, default=None, help="Переопределить общее количество примеров")
    ap.add_argument("--seed", type=int, default=42, help="Seed для перемешивания")
    args = ap.parse_args()
    build_dataset(args.target, args.out, args.max_samples, args.seed)


if __name__ == "__main__":
    main()
