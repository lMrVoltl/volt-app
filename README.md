# Volt AI (`VOLTAGE`)

Локальная ИИ-экосистема для **Android** и **Termux**: офлайн-LLM (`llama.cpp`), генерация и апскейл изображений (`stable-diffusion.cpp` + Real-ESRGAN 4×), облачный OpenAI-совместимый хаб, встроенный локальный API-сервер, автономный агент (код и управление телефоном) и терминальный CLI.

## Возможности Android-приложения

- **Локальные LLM (GGUF):** инференс через `llama.cpp` + `mtmd` (CPU KleidiAI с автоподбором быстрых `big/prime` ядер, Vulkan и OpenCL), выбор режима KV-кэша (`auto` / `f16` / `q8_0` с Flash Attention), **N-gram (Prompt Lookup)** и **Draft-связка** спекулятивного декодирования (`1 → 2` в быстром выборе, адаптивные `2–5` токенов, `Qwen3.5-0.8B` / `Qwen3-0.6B` в Хабе моделей и верхнем списке скачанных), поддержка Vision (`mmproj`) и OCR (ML Kit).
- **Два стиля интерфейса:** **Liquid Glass** (по умолчанию: полупрозрачное стекло с бликами, линзовыми ползунками и ртутными переключателями, 6 акцентов, светлая/тёмная темы) и классический **Material You** (переключается в 1 тап в **Настройки → Внешний вид и ИИ**).
- **Volt Studio:** локальная генерация (`txt2img`, `img2img`, `inpaint`) и 4× апскейл через `libvolt_sd.so` (`stable-diffusion.cpp`, Vulkan GPU с автоматическим откатом на CPU).
- **Volt Agent (Код и Телефон):**
  - режим **Код**: работа с файлами в `Download/VoltWorkspace` (защита от выхода за границы папки) и shell-команды;
  - режим **Телефон**: `AccessibilityService` с поддержкой плавающих окон (читает и нажимает элементы приложения **под** Volt AI), прямые переходы в разделы настроек (`storage`, `apps`, `wifi`, `bluetooth`, `battery`, `display`, `sound`, `about`, `accessibility`, `location`, `network`).
- **Интерактивная графика (`volt-viz`) и мгновенный построитель графиков:** чистые запросы вида `Нарисуй y=x**2`, `построй график sin(x)`, `y=x^2; y=2x` строятся мгновенно на `<canvas>` с зумом, сдвигом и трассировкой точек `(x, y)` (0 токенов, без нагрева).
- **API Hub и локальный сервер:** подключение к облачным OpenAI-совместимым API и собственный HTTP/SSE-сервер (`apiRequiredKey`, лимит тела `4 МБ`, изоляция потоков UI и API).
- **Удобства:** голосовой ассистент (`VoiceInteractionService`, STT/TTS), виджет на рабочий стол, плитка Quick Settings, веб-поиск (DuckDuckGo / SearXNG / Brave), MCP-клиент и автообновление APK из GitHub Releases.

## Структура репозитория

| Путь | Назначение |
| --- | --- |
| `app/src/main/java/com/voltage/ai/` | Android-слой: `MainActivity.kt`, `VoltAgentService.kt`, `VoltVoiceAssistant.kt`, виджет и плитка |
| `app/src/main/cpp/` | C++/JNI-мост над `llama.cpp` и `mtmd` (`volt_jni.cpp`, `CMakeLists.txt`, `-march=armv8.2-a+dotprod+fp16`) |
| `app/src/main/assets/index.html` | Интерфейс WebView, Агентная студия, `volt-viz` и `volt-math-plotter` |
| `cli/` | Termux CLI (`volt.py`, `install.sh`) поверх `llama-server` с докачкой моделей (`Range`) |
| `shared/models.json` | Общий каталог моделей для CLI |
| `.github/workflows/build.yml` | CI-проверки (`node --check`, JNI, XML), сборка `VoltAI.apk` и публикация в релиз `app-latest` |

## Termux CLI

```bash
bash cli/install.sh
volt
```

## Сборка и обновления

Каждый `push` в `main` запускает GitHub Actions (`.github/workflows/build.yml`):
1. `preflight`: проверка синтаксиса JS в `index.html`, JNI-сигнатур и XML.
2. `build`: сборка `arm64-v8a` APK с `llama.cpp`, `mtmd`, Vulkan/OpenCL и `stable-diffusion.cpp`.
3. Публикация `VoltAI.apk` и `version.json` в релиз `app-latest` (подхватывается встроенным автообновлением в приложении).

## Примечание по безопасности

При создании публичного форка рекомендуется вынести `app/volt.keystore` и пароли подписи в GitHub Secrets вместо хранения в репозитории.
