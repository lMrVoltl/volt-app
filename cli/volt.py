#!/usr/bin/env python3
"""
VOLT CLI — Local AI Terminal Interface for Termux
Brand: VOLTAGE (@VoltMr)
"""

import atexit
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from rich.align import Align
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.rule import Rule
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

# === Пути и настройки ===
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_JSON = ROOT_DIR / "shared" / "models.json"
MODELS_DIR = Path.home() / ".volt" / "models"
CONFIG_FILE = Path.home() / ".volt" / "config.json"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SERVER_PORT = 8088
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"

# Палитра VOLTAGE (строго без фиолетового: янтарный, золотой, голубой, графит)
C_BACK = "#B45309"   # задняя молния
C_FRONT = "#FACC15"  # передняя молния
C_STAR = "#38BDF8"   # звёздочка
C_DIM = "#64748B"    # приглушённый серый
C_TEXT = "#E2E8F0"   # основной текст
C_OK = "#22C55E"     # статус ОК
C_ERR = "#EF4444"    # ошибка
C_BORDER = "#334155" # рамки

console = Console()
server_proc = None

# Объёмный логотип: задняя молния выше, передняя ниже с зазором-тенью, ✦ справа
LOGO_ROWS = [
    ("      ▒▒▒▒▒▒▒", "", ""),
    ("     ▒▒▒▒▒▒▒", "", ""),
    ("    ▒▒▒▒▒▒▒        ", "", "✦"),
    ("   ▒▒▒▒▒▒▒▒▒  ", "███████", ""),
    ("      ▒▒▒▒▒  ", "███████", ""),
    ("     ▒▒▒▒▒  ", "███████", ""),
    ("    ▒▒▒▒▒  ", "████████████", ""),
    ("   ▒▒▒▒       ", "███████", ""),
    ("  ▒▒▒        ", "██████", ""),
    (" ▒▒         ", "█████", ""),
    ("           ", "████", ""),
    ("          ", "███", ""),
    ("         ", "██", ""),
]


# === Телеметрия устройства ===
def get_ram_info():
    try:
        info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
        total_gb = info.get("MemTotal", 0) / (1024 * 1024)
        avail_gb = info.get("MemAvailable", 0) / (1024 * 1024)
        used_gb = max(0.0, total_gb - avail_gb)
        return used_gb, total_gb
    except Exception:
        return 0.0, 0.0


def get_cpu_temp():
    for z in range(10):
        p = Path(f"/sys/class/thermal/thermal_zone{z}/temp")
        try:
            if p.exists():
                val = int(p.read_text().strip())
                if val > 1000:
                    val /= 1000.0
                if 20 <= val <= 110:
                    return f"{val:.0f}°C"
        except Exception:
            continue
    return None


# === Конфиг и каталог ===
def load_config():
    if CONFIG_FILE.exists():
        try:
            return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "active_model": None,
        "threads": max(2, (os.cpu_count() or 4) - 2),
        "ctx_size": 4096,
        "show_thinking": True,
        "agent_mode": False,
    }


def save_config(cfg):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_catalog():
    if MODELS_JSON.exists():
        return json.loads(MODELS_JSON.read_text(encoding="utf-8")).get("models", [])
    return []


def list_local_models():
    return sorted(MODELS_DIR.glob("*.gguf"), key=lambda p: p.stat().st_mtime, reverse=True)


def find_llama_server():
    candidates = [
        shutil.which("llama-server"),
        str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server"),
        str(Path.home() / "llama.cpp" / "llama-server"),
        "/data/data/com.termux/files/usr/bin/llama-server",
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return None


# === Управление llama-server ===
def stop_server():
    global server_proc
    if server_proc and server_proc.poll() is None:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            server_proc.kill()
    server_proc = None


atexit.register(stop_server)


def start_server(model_path: Path, cfg: dict) -> bool:
    global server_proc
    stop_server()

    bin_path = find_llama_server()
    if not bin_path:
        console.print(
            Panel(
                f"[{C_ERR}]Не найден бинарник llama-server.[/]\n"
                f"[{C_DIM}]Запусти установщик: bash ~/volt-app/cli/install.sh[/]",
                border_style=C_ERR,
            )
        )
        return False

    cmd = [
        bin_path,
        "-m", str(model_path),
        "--port", str(SERVER_PORT),
        "--host", "127.0.0.1",
        "-t", str(cfg.get("threads", 4)),
        "-c", str(cfg.get("ctx_size", 4096)),
        "--jinja",
    ]

    log_file = open(Path.home() / ".volt" / "server.log", "w", encoding="utf-8")
    server_proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)

    t0 = time.time()
    with Live(console=console, refresh_per_second=12, transient=True) as live:
        while True:
            elapsed = time.time() - t0
            used, total = get_ram_info()
            ram_str = f" • RAM {used:.1f}/{total:.1f} ГБ" if total > 0 else ""
            sp = Spinner(
                "dots",
                text=Text.from_markup(
                    f"[{C_FRONT}]Модель загружается в память[/] "
                    f"[{C_DIM}]({model_path.name} • {elapsed:.1f} с{ram_str})[/]"
                ),
                style=C_FRONT,
            )
            live.update(Panel(sp, border_style=C_BORDER, padding=(0, 2)))

            if server_proc.poll() is not None:
                console.print(
                    f"[{C_ERR}]❌ llama-server завершился с ошибкой. Лог: ~/.volt/server.log[/]"
                )
                return False

            try:
                with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=0.6) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        console.print(
                            f"[{C_OK}]●[/] [{C_TEXT}]Модель загружена в память[/] "
                            f"[{C_DIM}]({elapsed:.1f} с • {model_path.name})[/]"
                        )
                        return True
            except Exception:
                pass
            time.sleep(0.25)


# === UI и анимации ===
def render_logo(animated=True):
    cols = shutil.get_terminal_size((60, 24)).columns
    if cols < 34:
        console.print(
            Align.center(Text.from_markup(f"[bold {C_FRONT}]⚡⚡[/][bold {C_STAR}]✦[/] [bold {C_TEXT}]VOLTAGE[/]"))
        )
        return

    if animated:
        lines = []
        with Live(console=console, refresh_per_second=24, transient=False) as live:
            for back, front, star in LOGO_ROWS:
                t = Text()
                t.append(back, style=C_BACK)
                t.append(front, style=f"bold {C_FRONT}")
                t.append(star, style=f"bold {C_STAR}")
                lines.append(t)
                live.update(Align.center(Group(*lines)))
                time.sleep(0.025)
    else:
        lines = []
        for back, front, star in LOGO_ROWS:
            t = Text()
            t.append(back, style=C_BACK)
            t.append(front, style=f"bold {C_FRONT}")
            t.append(star, style=f"bold {C_STAR}")
            lines.append(t)
        console.print(Align.center(Group(*lines)))

    title = Text.from_markup(
        f"[bold {C_FRONT}]V O L T A G E[/]  [{C_DIM}]•  Local AI CLI  •  @VoltMr[/]"
    )
    console.print(Align.center(title))
    console.print()


def render_status_bar(cfg: dict, loaded: bool):
    used, total = get_ram_info()
    temp = get_cpu_temp()
    model_name = Path(cfg["active_model"]).name if cfg.get("active_model") else "не выбрана"
    if len(model_name) > 32:
        model_name = model_name[:29] + "..."

    state = f"[{C_OK}]● готова[/]" if loaded else f"[{C_DIM}]○ не загружена[/]"
    mode = f"[{C_STAR}]Агент[/]" if cfg.get("agent_mode") else f"[{C_FRONT}]Чат[/]"
    think = f"[{C_OK}]вкл[/]" if cfg.get("show_thinking") else f"[{C_DIM}]выкл[/]"

    parts = [f"⚡ [bold {C_TEXT}]{model_name}[/] {state}"]
    meta = [f"Режим: {mode}", f"Мысли: {think}"]
    if total > 0:
        meta.append(f"RAM: {used:.1f}/{total:.1f} ГБ")
    if temp:
        meta.append(f"CPU: {temp}")

    content = f"{parts[0]}\n[{C_DIM}]" + "  •  ".join(meta) + "[/]"
    console.print(Panel(content, border_style=C_BORDER, padding=(0, 1)))


def render_help_bar():
    console.print(
        f"[{C_DIM}]Команды:[/] "
        f"[{C_FRONT}]/models[/] [{C_DIM}]каталог[/]  "
        f"[{C_FRONT}]/agent[/] [{C_DIM}]режим агента[/]  "
        f"[{C_FRONT}]/think[/] [{C_DIM}]мысли[/]  "
        f"[{C_FRONT}]/clear[/] [{C_DIM}]сброс[/]  "
        f"[{C_FRONT}]/exit[/] [{C_DIM}]выход[/]"
    )
    console.print(Rule(style=C_BORDER))


# === Скачивание и выбор моделей ===
def download_model(item: dict) -> Path:
    dst = MODELS_DIR / item["filename"]
    tmp = MODELS_DIR / (item["filename"] + ".part")

    req = urllib.request.Request(item["url"], headers={"User-Agent": "VoltCLI/1.0"})
    with urllib.request.urlopen(req) as resp:
        total_size = int(resp.headers.get("Content-Length", 0))
        with Progress(
            SpinnerColumn(style=C_FRONT),
            TextColumn(f"[{C_TEXT}]{{task.description}}"),
            BarColumn(complete_style=C_FRONT, finished_style=C_OK),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(item["name"], total=total_size or None)
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    tmp.rename(dst)
    console.print(f"[{C_OK}]✅ Скачано:[/] {dst}")
    return dst


def models_menu(cfg: dict) -> bool:
    catalog = load_catalog()
    local_files = {p.name: p for p in list_local_models()}

    table = Table(border_style=C_BORDER, header_style=f"bold {C_FRONT}", expand=True)
    table.add_column("#", width=3, justify="right")
    table.add_column("Модель")
    table.add_column("Размер", width=9, justify="right")
    table.add_column("Статус", width=12)

    entries = []
    idx = 1
    for item in catalog:
        is_dl = item["filename"] in local_files
        status = f"[{C_OK}]Скачана[/]" if is_dl else f"[{C_DIM}]Облако HF[/]"
        table.add_row(str(idx), f"[bold]{item['name']}[/]\n[{C_DIM}]{item['desc']}[/]", f"~{item['size_mb']} МБ", status)
        entries.append(("catalog", item))
        idx += 1

    # Добавляем локальные GGUF, которых нет в каталоге
    cat_names = {c["filename"] for c in catalog}
    for name, path in local_files.items():
        if name not in cat_names:
            mb = path.stat().st_size // (1024 * 1024)
            table.add_row(str(idx), f"[bold]{name}[/]\n[{C_DIM}]Локальный файл[/]", f"{mb} МБ", f"[{C_OK}]Локально[/]")
            entries.append(("local", path))
            idx += 1

    console.print(table)
    choice = console.input(f"[{C_FRONT}]Номер модели (или Enter — назад): [/]").strip()
    if not choice.isdigit():
        return False

    n = int(choice) - 1
    if n < 0 or n >= len(entries):
        return False

    kind, payload = entries[n]
    if kind == "local":
        model_path = payload
    else:
        model_path = MODELS_DIR / payload["filename"]
        if not model_path.exists():
            try:
                model_path = download_model(payload)
            except Exception as e:
                console.print(f"[{C_ERR}]❌ Ошибка загрузки: {e}[/]")
                return False

    cfg["active_model"] = str(model_path)
    save_config(cfg)
    return start_server(model_path, cfg)


# === Агент: обработка <write_file> ===
def apply_agent_actions(reply_text: str):
    matches = re.findall(r'<write_file\s+path="([^"]+)">([\s\S]*?)</write_file>', reply_text)
    for rel_path, content in matches:
        target = Path.cwd() / rel_path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content.strip() + "\n", encoding="utf-8")
        console.print(f"[{C_OK}]📝 Агент записал файл:[/] [bold]{target}[/]")


# === Генерация со стримингом, статусами и телеметрией ===
def chat_turn(messages: list, cfg: dict):
    sys_prompt = (
        "Ты — Volt AI (бренд VOLTAGE, автор @VoltMr). Отвечай чётко, по делу, на русском языке."
    )
    if cfg.get("agent_mode"):
        sys_prompt += (
            " Ты работаешь в режиме файлового агента в Termux. "
            "Чтобы создать или изменить файл, используй тег "
            '<write_file path="путь/к/файлу">содержимое</write_file>.'
        )

    payload = {
        "model": "volt-local",
        "messages": [{"role": "system", "content": sys_prompt}] + messages,
        "stream": True,
        "temperature": 0.6,
    }

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.time()
    t_first_token = None
    t_think_start = None
    think_duration = 0.0

    think_buf = ""
    answer_buf = ""
    in_think_tag = False
    token_count = 0

    def build_view():
        blocks = []
        elapsed = time.time() - t_start

        if t_first_token is None:
            blocks.append(
                Spinner("dots", text=Text.from_markup(f"[{C_FRONT}]Модель обрабатывает запрос... ({elapsed:.1f} с)[/]"), style=C_FRONT)
            )
            return Group(*blocks)

        if cfg.get("show_thinking") and (think_buf or in_think_tag):
            t_sec = (time.time() - t_think_start) if (in_think_tag and t_think_start) else think_duration
            if in_think_tag:
                header = f"[{C_STAR}]✦ Размышление... ({t_sec:.1f} с)[/]"
            else:
                header = f"[{C_DIM}]✦ Размышление завершено ({t_sec:.1f} с)[/]"
            blocks.append(
                Panel(
                    Text(think_buf.strip() or "...", style=C_DIM),
                    title=header,
                    title_align="left",
                    border_style=C_BORDER,
                    padding=(0, 1),
                )
            )

        if answer_buf.strip():
            blocks.append(Markdown(answer_buf))
        elif not in_think_tag:
            blocks.append(Spinner("dots", text=Text.from_markup(f"[{C_FRONT}]Генерация ответа...[/]"), style=C_FRONT))

        return Group(*blocks)

    try:
        with Live(build_view(), console=console, refresh_per_second=15) as live:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    r_chunk = delta.get("reasoning_content") or ""
                    c_chunk = delta.get("content") or ""

                    if not r_chunk and not c_chunk:
                        continue

                    if t_first_token is None:
                        t_first_token = time.time()
                    token_count += 1

                    # 1. Отдельное поле reasoning_content (если сервер его отдаёт)
                    if r_chunk:
                        if not in_think_tag:
                            in_think_tag = True
                            t_think_start = t_think_start or time.time()
                        think_buf += r_chunk
                    # 2. Основной контент (с поддержкой inline <think>...</think>)
                    if c_chunk:
                        if "<think>" in c_chunk:
                            in_think_tag = True
                            t_think_start = t_think_start or time.time()
                            c_chunk = c_chunk.replace("<think>", "")
                        if "</think>" in c_chunk:
                            before, after = c_chunk.split("</think>", 1)
                            think_buf += before
                            in_think_tag = False
                            if t_think_start:
                                think_duration = time.time() - t_think_start
                            answer_buf += after
                        elif in_think_tag and not r_chunk:
                            think_buf += c_chunk
                        else:
                            if in_think_tag:
                                in_think_tag = False
                                if t_think_start:
                                    think_duration = time.time() - t_think_start
                            answer_buf += c_chunk

                    live.update(build_view())

            if in_think_tag and t_think_start:
                in_think_tag = False
                think_duration = time.time() - t_think_start
                live.update(build_view())

    except KeyboardInterrupt:
        console.print(f"\n[{C_DIM}]⏹ Генерация остановлена.[/]")
    except Exception as e:
        console.print(f"\n[{C_ERR}]❌ Ошибка связи с моделью: {e}[/]")
        return None

    # Статистика генерации
    total_time = max(0.01, time.time() - t_start)
    ttft = (t_first_token - t_start) if t_first_token else total_time
    gen_time = max(0.01, total_time - ttft)
    tps = token_count / gen_time if token_count > 1 else 0.0
    used_ram, _ = get_ram_info()
    temp = get_cpu_temp()

    stats = [
        f"[{C_FRONT}]⚡ {tps:.1f} ток/с[/]",
        f"TTFT: {ttft:.2f} с",
        f"{token_count} ток",
        f"Всего: {total_time:.1f} с",
    ]
    if used_ram > 0:
        stats.append(f"RAM: {used_ram:.1f} ГБ")
    if temp:
        stats.append(f"CPU: {temp}")

    console.print(f"[{C_DIM}]" + " • ".join(stats) + "[/]\n")

    if cfg.get("agent_mode") and answer_buf:
        apply_agent_actions(answer_buf)

    return answer_buf.strip()


# === Главный цикл ===
def main():
    console.clear()
    cfg = load_config()
    render_logo(animated=True)

    loaded = False
    if cfg.get("active_model") and Path(cfg["active_model"]).exists():
        loaded = start_server(Path(cfg["active_model"]), cfg)

    render_status_bar(cfg, loaded)
    render_help_bar()

    history = []

    while True:
        try:
            prompt_tag = f"[bold {C_STAR}]volt-agent[/]" if cfg.get("agent_mode") else f"[bold {C_FRONT}]volt[/]"
            user_input = console.input(f"{prompt_tag} [{C_DIM}]>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print(f"\n[{C_DIM}]До встречи ⚡[/]")
            break

        if not user_input:
            continue

        low = user_input.lower()
        if low in ("/exit", "/quit", "exit"):
            console.print(f"[{C_DIM}]Выгрузка модели и выход...[/]")
            break
        elif low == "/clear":
            history.clear()
            console.clear()
            render_logo(animated=False)
            render_status_bar(cfg, loaded)
            render_help_bar()
            continue
        elif low == "/models":
            if models_menu(cfg):
                loaded = True
            render_status_bar(cfg, loaded)
            continue
        elif low == "/think":
            cfg["show_thinking"] = not cfg.get("show_thinking", True)
            save_config(cfg)
            render_status_bar(cfg, loaded)
            continue
        elif low == "/agent":
            cfg["agent_mode"] = not cfg.get("agent_mode", False)
            save_config(cfg)
            render_status_bar(cfg, loaded)
            continue

        if not loaded:
            console.print(f"[{C_FRONT}]Сначала выбери или скачай модель командой /models[/]")
            if models_menu(cfg):
                loaded = True
                render_status_bar(cfg, loaded)
            else:
                continue

        history.append({"role": "user", "content": user_input})
        reply = chat_turn(history, cfg)
        if reply:
            history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
