# Обучение Volt Quantum 3.6 (Neo 0.8B и Core 4B)

Готовый пайплайн для бесплатной видеокарты **T4** в **Google Colab** или **Kaggle**. Телефон не нагружается — всё считается в облаке и на выходе даёт готовые `.gguf`.

## Файлы
- `prepare_dataset.py` — сборка и очистка сбалансированного датасета с Hugging Face (убирает отказы, дубли, битый текст и слишком длинные примеры).
- `train_volt_quantum_3_6.ipynb` — ноутбук обучения, слияния LoRA, сборки `llama.cpp` и квантизации сразу в оба нужных кванта.
- `models_3_6_snippet.json` — черновик записей для `shared/models.json` (после загрузки на Hugging Face подставь свой `<USER>/<REPO>`).

## Как запустить (Google Colab)
1. Открой [Google Colab](https://colab.research.google.com/) и загрузи `train_volt_quantum_3_6.ipynb`.
2. В меню сверху нажми **Среда выполнения → Сменить тип среды выполнения → T4 GPU → Сохранить**.
3. (Если хочешь автозагрузку на Hugging Face) слева нажми значок ключа (**Secrets**), добавь `HF_TOKEN`, в первой ячейке поставь `UPLOAD_TO_HF = True` и укажи `HF_REPO_ID`.
4. В первой ячейке выбери:
   - `MODEL_TARGET = "neo"` → для **Volt Quantum 3.6 Neo (0.8B)** (`Q4_K_M`, `Q8_0`)
   - `MODEL_TARGET = "core"` → для **Volt Quantum 3.6 Core (4B)** (`Q4_0`, `Q4_K_M`)
5. Нажми **Среда выполнения → Выполнить все**.

## Как запустить (Kaggle)
1. Создай новый ноутбук и импортируй `train_volt_quantum_3_6.ipynb`.
2. В правой панели (**Settings**):
   - **Accelerator:** `GPU T4 x2` (или `GPU T4`)
   - **Internet:** `On`
3. Для автозагрузки на HF: **Add-ons → Secrets → `HF_TOKEN`**.
4. Выбери `MODEL_TARGET` и нажми **Run All**.

## Сколько ждать (ориентировочно на бесплатной T4)
- **Neo (0.8B, 8k примеров):** ~15–25 мин (датасет + обучение + экспорт в `Q4_K_M` и `Q8_0`).
- **Core (4B, 12k примеров):** ~45–75 мин (обучение QLoRA 4-bit + слияние + сборка `llama.cpp` + экспорт в `Q4_0` и `Q4_K_M`).

## Где забрать готовые `.gguf`
- **Локально в ноутбуке:** папка `output_gguf/` (в Colab — вкладка **Файлы** слева → правый клик → **Скачать**; в Kaggle — правая панель **Output**).
- **На Hugging Face:** если включил `UPLOAD_TO_HF = True`, файлы сразу появятся в твоём репозитории `HF_REPO_ID`.
- После загрузки вставь прямые ссылки в `models_3_6_snippet.json` и перенеси в `shared/models.json`.
