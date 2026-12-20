#!/data/data/com.termux/files/usr/bin/bash
set -e

echo "⚡✦ Установка VOLT CLI (VOLTAGE) для Termux..."

pkg update -y
pkg install -y git python cmake clang make libopenblas

pip install --quiet --upgrade rich

# 1. Клонируем или обновляем репозиторий volt-app
if [ -d "$HOME/volt-app/.git" ]; then
  echo "🔄 Обновление ~/volt-app..."
  git -C "$HOME/volt-app" pull --ff-only || true
else
  echo "📦 Клонирование volt-app..."
  git clone --depth 1 https://github.com/lMrVoltl/volt-app.git "$HOME/volt-app"
fi

# 2. Собираем llama-server, если ещё не установлен
if ! command -v llama-server >/dev/null 2>&1 && [ ! -x "$HOME/llama.cpp/build/bin/llama-server" ]; then
  echo "🔨 Сборка llama.cpp под ARM CPU (займёт 3–5 минут)..."
  if [ ! -d "$HOME/llama.cpp" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$HOME/llama.cpp"
  fi
  cmake -S "$HOME/llama.cpp" -B "$HOME/llama.cpp/build" -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF
  cmake --build "$HOME/llama.cpp/build" --target llama-server -j "$(nproc)"
fi

# 3. Создаём глобальную команду `volt`
chmod +x "$HOME/volt-app/cli/volt.py"
ln -sf "$HOME/volt-app/cli/volt.py" "$PREFIX/bin/volt"

echo ""
echo "✅ Готово! Просто напиши команду: volt"
