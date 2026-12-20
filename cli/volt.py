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
import subprocess
import sys
import termios
import time
import tty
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
from rich.text import Text

# === Пути и константы ===
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_JSON = ROOT_DIR / "shared" / "models.json"
DEFAULT_MODELS_DIR = Path.home() / ".volt" / "models"
CONFIG_FILE = Path.home() / ".volt" / "config.json"
DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

SERVER_PORT = 8088
SERVER_URL = f"http://127.0.0.1:{SERVER_PORT}"

# Палитра VOLTAGE (янтарный, золотой, голубой, графит)
C_BACK = "#B45309"
C_FRONT = "#FACC15"
C_STAR = "#38BDF8"
C_DIM = "#64748B"
C_TEXT = "#E2E8F0"
C_OK = "#22C55E"
C_ERR = "#EF4444"
C_BORDER = "#334155"

console = Console()
server_proc = None
loaded_model_path = None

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


# === Чтение одной клавиши (стрелки / цифры / Esc) ===
def read_key():
    if not sys.stdin.isatty():
        return input().strip()
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            seq = sys.stdin.read(2)
            if seq == "[A":
                return "UP"
            if seq == "[B":
                return "DOWN"
            return "ESC"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\x03":
            return "CTRL_C"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def pick_menu(title: str, items: list, subtitle: str = "", allow_back: bool = True, back_label: str = "Назад"):
    """
    Интерактивное меню: стрелки ↑/↓ + Enter или мгновенный выбор цифрой.
    items: список словарей {"title": str, "desc": str (опц.), "badge": str (опц.), "value": any}
    """
    idx = 0
    total = len(items)

    def render():
        lines = []
        if subtitle:
            lines.append(Text.from_markup(f"[{C_DIM}]{subtitle}[/]\n"))

        for i, item in enumerate(items):
            num = i + 1
            sel = i == idx
            pointer = f"[bold {C_FRONT}]❯[/]" if sel else " "
            num_txt = f"[bold {C_FRONT}]{num}.[/]" if sel else f"[{C_DIM}]{num}.[/]"
            t_style = f"bold {C_FRONT}" if sel else f"bold {C_TEXT}"
            badge = f"  {item['badge']}" if item.get("badge") else ""
            lines.append(Text.from_markup(f" {pointer} {num_txt} [{t_style}]{item['title']}[/]{badge}"))
            if item.get("desc"):
                lines.append(Text.from_markup(f"      [{C_DIM}]{item['desc']}[/]"))

        if allow_back:
            lines.append(Text(""))
            lines.append(Text.from_markup(f"   [{C_DIM}]0. {back_label}  •  ↑/↓ выбор  •  Enter или цифра[/]"))
        else:
            lines.append(Text(""))
            lines.append(Text.from_markup(f"   [{C_DIM}]↑/↓ выбор  •  Enter или цифра (1-{total})[/]"))

        return Panel(
            Group(*lines),
            title=f"[bold {C_FRONT}]{title}[/]",
            title_align="left",
            border_style=C_BORDER,
            padding=(0, 1),
        )

    with Live(render(), console=console, refresh_per_second=30, transient=True) as live:
        while True:
            key = read_key()
            if key == "UP":
                idx = (idx - 1) % total
                live.update(render())
            elif key == "DOWN":
                idx = (idx + 1) % total
                live.update(render())
            elif key == "ENTER":
                return items[idx]["value"]
            elif key in ("0", "ESC", "q", "Q", "CTRL_C") and allow_back:
                return None
            elif key.isdigit():
                n = int(key)
                if 1 <= n <= total:
                    return items[n - 1]["value"]


# === Телеметрия ===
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
        return max(0.0, total_gb - avail_gb), total_gb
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


# === Конфиг и поиск локальных GGUF ===
def load_config():
    defaults = {
        "active_model": None,
        "threads": max(2, (os.cpu_count() or 4) - 2),
        "ctx_size": 4096,
        "temperature": 0.6,
        "show_thinking": True,
        "agent_mode": False,
        "animate_logo": True,
        "extra_model_dirs": [],
    }
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            defaults.update(data)
        except Exception:
            pass
    return defaults


def save_config(cfg):
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_catalog():
    if MODELS_JSON.exists():
        return json.loads(MODELS_JSON.read_text(encoding="utf-8")).get("models", [])
    return []


def get_search_dirs(cfg: dict):
    dirs = [
        DEFAULT_MODELS_DIR,
        Path.home() / "models",
        Path.home() / "storage" / "downloads",
        Path.home() / "storage" / "shared" / "Download",
        Path.home() / "storage" / "shared" / "Documents",
    ]
    for d in cfg.get("extra_model_dirs", []):
        dirs.append(Path(d).expanduser())
    seen, out = set(), []
    for d in dirs:
        s = str(d)
        if s not in seen and d.exists() and d.is_dir():
            seen.add(s)
            out.append(d)
    return out


def scan_local_ggufs(cfg: dict) -> dict:
    """Возвращает {filename_lower: Path} по всем доступным папкам."""
    found = {}
    for d in get_search_dirs(cfg):
        try:
            for p in d.glob("*.gguf"):
                if p.is_file() and p.stat().st_size > 10_000_000:
                    key = p.name.lower()
                    if key not in found:
                        found[key] = p
        except PermissionError:
            continue
    return found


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
    global server_proc, loaded_model_path
    if server_proc and server_proc.poll() is None:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            server_proc.kill()
    server_proc = None
    loaded_model_path = None


atexit.register(stop_server)


def start_server(model_path: Path, cfg: dict) -> bool:
    global server_proc, loaded_model_path
    stop_server()

    bin_path = find_llama_server()
    if not bin_path:
        console.print(
            Panel(
                f"[{C_ERR}]Не найден llama-server.[/]\n"
                f"[{C_DIM}]Запусти один раз: bash ~/volt-app/cli/install.sh[/]",
                border_style=C_ERR,
            )
        )
        time.sleep(2)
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
                console.print(f"[{C_ERR}]❌ Ошибка запуска модели. Лог: ~/.volt/server.log[/]")
                time.sleep(2)
                return False

            try:
                with urllib.request.urlopen(f"{SERVER_URL}/health", timeout=0.6) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        loaded_model_path = model_path
                        return True
            except Exception:
                pass
            time.sleep(0.25)


# === Логотип и шапка ===
def render_logo(animated=False):
    cols = shutil.get_terminal_size((60, 24)).columns
    if cols < 34:
        console.print(
            Align.center(Text.from_markup(f"[bold {C_FRONT}]⚡⚡[/][bold {C_STAR}]✦[/] [bold {C_TEXT}]VOLTAGE[/]"))
        )
        return

    if animated:
        lines = []
        with Live(console=console, refresh_per_second=28, transient=False) as live:
            for back, front, star in LOGO_ROWS:
                t = Text()
                t.append(back, style=C_BACK)
                t.append(front, style=f"bold {C_FRONT}")
                t.append(star, style=f"bold {C_STAR}")
                lines.append(t)
                live.update(Align.center(Group(*lines)))
                time.sleep(0.02)
    else:
        lines = []
        for back, front, star in LOGO_ROWS:
            t = Text()
            t.append(back, style=C_BACK)
            t.append(front, style=f"bold {C_FRONT}")
            t.append(star, style=f"bold {C_STAR}")
            lines.append(t)
        console.print(Align.center(Group(*lines)))

    console.print(
        Align.center(Text.from_markup(f"[bold {C_FRONT}]V O L T A G E[/]  [{C_DIM}]•  Termux CLI  •  @VoltMr[/]"))
    )


def render_status_bar(cfg: dict):
    used, total = get_ram_info()
    temp = get_cpu_temp()
    if loaded_model_path:
        m_name = loaded_model_path.name
        state = f"[{C_OK}]● в памяти[/]"
    elif cfg.get("active_model") and Path(cfg["active_model"]).exists():
        m_name = Path(cfg["active_model"]).name
        state = f"[{C_DIM}]○ не запущена[/]"
    else:
        m_name = "не выбрана"
        state = f"[{C_DIM}]○ нет[/]"

    if len(m_name) > 28:
        m_name = m_name[:25] + "..."

    mode = f"[{C_STAR}]Агент[/]" if cfg.get("agent_mode") else f"[{C_FRONT}]Чат[/]"
    think = f"[{C_OK}]вкл[/]" if cfg.get("show_thinking") else f"[{C_DIM}]выкл[/]"

    meta = [f"Режим: {mode}", f"Мысли: {think}"]
    if total > 0:
        meta.append(f"RAM {used:.1f}/{total:.1f}ГБ")
    if temp:
        meta.append(f"CPU {temp}")

    console.print(
        Panel(
            f"⚡ [bold {C_TEXT}]{m_name}[/] {state}\n[{C_DIM}]" + "  •  ".join(meta) + "[/]",
            border_style=C_BORDER,
            padding=(0, 1),
        )
    )


# === Скачивание и 2-уровневый каталог моделей ===
def download_quant(model_name: str, quant: dict) -> Path:
    dst = DEFAULT_MODELS_DIR / quant["filename"]
    tmp = DEFAULT_MODELS_DIR / (quant["filename"] + ".part")

    req = urllib.request.Request(quant["url"], headers={"User-Agent": "VoltCLI/2.0"})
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
            task = progress.add_task(f"{model_name} [{quant['label']}]", total=total_size or None)
            with open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1024 * 256)
                    if not chunk:
                        break
                    f.write(chunk)
                    progress.update(task, advance=len(chunk))

    tmp.rename(dst)
    console.print(f"[{C_OK}]✅ Модель скачана:[/] {dst}")
    time.sleep(1)
    return dst


def model_detail_screen(cfg: dict, model: dict):
    """Уровень 2: подробная карточка конкретной модели и действия."""
    while True:
        console.clear()
        local_map = scan_local_ggufs(cfg)

        info_lines = [
            f"[bold {C_TEXT}]{model['details']}[/]",
            "",
            f"[{C_DIM}]Параметры:[/] [bold]{model['params']}[/]   "
            f"[{C_DIM}]Память:[/] [bold]{model['ram_req']}[/]   "
            f"[{C_DIM}]Мысли <think>:[/] [{'#22C55E' if model.get('thinking') else C_DIM}]{'Да' if model.get('thinking') else 'Нет'}[/]",
        ]
        console.print(
            Panel(
                "\n".join(info_lines),
                title=f"[bold {C_FRONT}]⚡ {model['name']}[/]",
                title_align="left",
                border_style=C_BORDER,
                padding=(0, 1),
            )
        )

        actions = []
        downloaded_paths = []
        for q in model["quants"]:
            local_p = local_map.get(q["filename"].lower())
            if local_p:
                mb = local_p.stat().st_size // (1024 * 1024)
                downloaded_paths.append((q, local_p))
                actions.append({
                    "title": f"Запустить {q['label']}",
                    "desc": f"Найдена локально ({mb} МБ) • {local_p.parent}",
                    "badge": f"[{C_OK}]● Локально[/]",
                    "value": ("run", local_p),
                })
            else:
                actions.append({
                    "title": f"Скачать и запустить {q['label']}",
                    "desc": f"Размер ~{q['size_mb']} МБ • Hugging Face",
                    "badge": f"[{C_DIM}]↓ Облако[/]",
                    "value": ("download", q),
                })

        for q, lp in downloaded_paths:
            actions.append({
                "title": f"Удалить файл {q['label']}",
                "desc": str(lp),
                "badge": f"[{C_ERR}]✕[/]",
                "value": ("delete", lp),
            })

        res = pick_menu("Действия с моделью", actions, back_label="К списку моделей")
        if res is None:
            return False

        act, payload = res
        if act == "run":
            cfg["active_model"] = str(payload)
            save_config(cfg)
            return start_server(payload, cfg)
        elif act == "download":
            try:
                p = download_quant(model["name"], payload)
                cfg["active_model"] = str(p)
                save_config(cfg)
                return start_server(p, cfg)
            except Exception as e:
                console.print(f"[{C_ERR}]❌ Ошибка скачивания: {e}[/]")
                time.sleep(2)
        elif act == "delete":
            if loaded_model_path == payload:
                stop_server()
            try:
                payload.unlink()
                console.print(f"[{C_OK}]🗑 Файл удалён.[/]")
                time.sleep(0.8)
            except Exception as e:
                console.print(f"[{C_ERR}]Не удалось удалить: {e}[/]")
                time.sleep(1.5)


def models_screen(cfg: dict):
    """Уровень 1: чистый список моделей (название + 1–2 строки)."""
    while True:
        console.clear()
        catalog = load_catalog()
        local_map = scan_local_ggufs(cfg)
        catalog_filenames = set()

        items = []
        for m in catalog:
            has_local = False
            for q in m["quants"]:
                fn = q["filename"].lower()
                catalog_filenames.add(fn)
                if fn in local_map:
                    has_local = True
            badge = f"[{C_OK}]● Локально[/]" if has_local else f"[{C_DIM}]○ Облако[/]"
            items.append({
                "title": m["name"],
                "desc": m["short"],
                "badge": badge,
                "value": ("catalog", m),
            })

        # Все остальные .gguf, найденные на телефоне (например, Volt Quantum 3.5 Flash)
        for fn, path in local_map.items():
            if fn not in catalog_filenames:
                mb = path.stat().st_size // (1024 * 1024)
                items.append({
                    "title": path.stem,
                    "desc": f"Локальный GGUF ({mb} МБ) • {path.parent}",
                    "badge": f"[{C_OK}]● Найдена[/]",
                    "value": ("local", path),
                })

        choice = pick_menu(
            "📦 Модели",
            items,
            subtitle="Выбери модель, чтобы открыть описание, кванты и действия",
            back_label="Главное меню",
        )
        if choice is None:
            return

        kind, payload = choice
        if kind == "catalog":
            if model_detail_screen(cfg, payload):
                return
        elif kind == "local":
            cfg["active_model"] = str(payload)
            save_config(cfg)
            if start_server(payload, cfg):
                return


# === Экран настроек ===
def settings_screen(cfg: dict):
    while True:
        console.clear()
        mode_lbl = "Агент (<write_file>)" if cfg["agent_mode"] else "Обычный чат"
        think_lbl = "Показывать" if cfg["show_thinking"] else "Скрыть"
        anim_lbl = "Вкл" if cfg["animate_logo"] else "Выкл"
        dirs_count = len(get_search_dirs(cfg))

        items = [
            {
                "title": f"Режим работы: {mode_lbl}",
                "desc": "Переключить между чатом и файловым агентом",
                "value": "agent",
            },
            {
                "title": f"Блок размышлений (<think>): {think_lbl}",
                "desc": "Показывать ход мыслей модели с таймером",
                "value": "think",
            },
            {
                "title": f"Потоки CPU: {cfg['threads']}",
                "desc": "Больше потоков — быстрее, но выше нагрев",
                "value": "threads",
            },
            {
                "title": f"Размер контекста: {cfg['ctx_size']}",
                "desc": "Память диалога (2048 / 4096 / 8192)",
                "value": "ctx",
            },
            {
                "title": f"Температура: {cfg['temperature']}",
                "desc": "0.2 точный код • 0.6 баланс • 0.9 креатив",
                "value": "temp",
            },
            {
                "title": f"Папки с моделями (доступно: {dirs_count})",
                "desc": "Добавить папку или открыть доступ к Download",
                "value": "dirs",
            },
            {
                "title": f"Анимация логотипа при старте: {anim_lbl}",
                "desc": "Плавная отрисовка при запуске",
                "value": "anim",
            },
        ]

        res = pick_menu("⚙ Настройки Volt CLI", items, back_label="Главное меню")
        if res is None:
            return

        if res == "agent":
            cfg["agent_mode"] = not cfg["agent_mode"]
        elif res == "think":
            cfg["show_thinking"] = not cfg["show_thinking"]
        elif res == "anim":
            cfg["animate_logo"] = not cfg["animate_logo"]
        elif res == "threads":
            v = pick_menu(
                "Потоки CPU",
                [{"title": f"{t} потоков", "value": t} for t in (2, 4, 6, 8)],
            )
            if v:
                cfg["threads"] = v
        elif res == "ctx":
            v = pick_menu(
                "Размер контекста",
                [
                    {"title": "2048 токенов", "desc": "Минимум RAM", "value": 2048},
                    {"title": "4096 токенов", "desc": "Оптимально", "value": 4096},
                    {"title": "8192 токенов", "desc": "Длинный код и диалоги", "value": 8192},
                ],
            )
            if v:
                cfg["ctx_size"] = v
        elif res == "temp":
            v = pick_menu(
                "Температура генерации",
                [
                    {"title": "0.2 — Точность", "desc": "Лучше для кода и фактов", "value": 0.2},
                    {"title": "0.6 — Баланс", "desc": "Универсальный режим", "value": 0.6},
                    {"title": "0.9 — Креатив", "desc": "Свободные ответы", "value": 0.9},
                ],
            )
            if v:
                cfg["temperature"] = v
        elif res == "dirs":
            console.clear()
            console.print(f"[bold {C_FRONT}]Текущие папки поиска .gguf:[/]")
            for d in get_search_dirs(cfg):
                console.print(f"  • {d}")
            console.print()
            sub = pick_menu(
                "Папки моделей",
                [
                    {
                        "title": "Подключить память телефона (Download)",
                        "desc": "Запустит termux-setup-storage, чтобы видеть скачанные GGUF",
                        "value": "storage",
                    },
                    {
                        "title": "Добавить путь вручную",
                        "desc": "Например: ~/storage/shared/VoltModels",
                        "value": "add",
                    },
                ],
            )
            if sub == "storage":
                subprocess.run(["termux-setup-storage"], check=False)
                time.sleep(1)
            elif sub == "add":
                p = console.input(f"[{C_FRONT}]Введи путь к папке: [/]").strip()
                if p:
                    cfg.setdefault("extra_model_dirs", []).append(p)

        save_config(cfg)


# === Чат и агент ===
def apply_agent_actions(reply_text: str):
    matches = re.findall(r'<write_file\s+path="([^"]+)">([\s\S]*?)</write_file>', reply_text)
    for rel_path, content in matches:
        target = Path.cwd() / rel_path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content.strip() + "\n", encoding="utf-8")
        console.print(f"[{C_OK}]📝 Агент записал файл:[/] [bold]{target}[/]")


def chat_turn(messages: list, cfg: dict):
    sys_prompt = "Ты — Volt AI (бренд VOLTAGE, автор @VoltMr). Отвечай чётко, по делу, на русском языке."
    if cfg.get("agent_mode"):
        sys_prompt += (
            " Ты работаешь в режиме файлового агента в Termux. "
            'Чтобы создать файл, используй <write_file path="путь/файл">код</write_file>.'
        )

    payload = {
        "model": "volt-local",
        "messages": [{"role": "system", "content": sys_prompt}] + messages,
        "stream": True,
        "temperature": cfg.get("temperature", 0.6),
    }

    req = urllib.request.Request(
        f"{SERVER_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.time()
    t_first = None
    t_think_start = None
    think_dur = 0.0
    think_buf = ""
    answer_buf = ""
    in_think = False
    tokens = 0

    def build_view():
        blocks = []
        elapsed = time.time() - t_start
        if t_first is None:
            return Spinner("dots", text=Text.from_markup(f"[{C_FRONT}]Модель думает... ({elapsed:.1f} с)[/]"), style=C_FRONT)

        if cfg.get("show_thinking") and (think_buf or in_think):
            sec = (time.time() - t_think_start) if (in_think and t_think_start) else think_dur
            hdr = f"[{C_STAR}]✦ Размышление... ({sec:.1f} с)[/]" if in_think else f"[{C_DIM}]✦ Размышление ({sec:.1f} с)[/]"
            blocks.append(Panel(Text(think_buf.strip() or "...", style=C_DIM), title=hdr, title_align="left", border_style=C_BORDER, padding=(0, 1)))

        if answer_buf.strip():
            blocks.append(Markdown(answer_buf))
        elif not in_think:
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

                    if t_first is None:
                        t_first = time.time()
                    tokens += 1

                    if r_chunk:
                        if not in_think:
                            in_think = True
                            t_think_start = t_think_start or time.time()
                        think_buf += r_chunk
                    if c_chunk:
                        if "<think>" in c_chunk:
                            in_think = True
                            t_think_start = t_think_start or time.time()
                            c_chunk = c_chunk.replace("<think>", "")
                        if "</think>" in c_chunk:
                            before, after = c_chunk.split("</think>", 1)
                            think_buf += before
                            in_think = False
                            if t_think_start:
                                think_dur = time.time() - t_think_start
                            answer_buf += after
                        elif in_think and not r_chunk:
                            think_buf += c_chunk
                        else:
                            if in_think:
                                in_think = False
                                if t_think_start:
                                    think_dur = time.time() - t_think_start
                            answer_buf += c_chunk
                    live.update(build_view())

            if in_think and t_think_start:
                in_think = False
                think_dur = time.time() - t_think_start
                live.update(build_view())
    except KeyboardInterrupt:
        console.print(f"\n[{C_DIM}]⏹ Остановлено.[/]")
    except Exception as e:
        console.print(f"\n[{C_ERR}]❌ Ошибка: {e}[/]")
        return None

    total_t = max(0.01, time.time() - t_start)
    ttft = (t_first - t_start) if t_first else total_t
    tps = tokens / max(0.01, total_t - ttft) if tokens > 1 else 0.0
    used_ram, _ = get_ram_info()
    temp = get_cpu_temp()

    stats = [f"[{C_FRONT}]⚡ {tps:.1f} ток/с[/]", f"TTFT {ttft:.2f}с", f"{tokens} ток", f"{total_t:.1f}с"]
    if used_ram > 0:
        stats.append(f"RAM {used_ram:.1f}ГБ")
    if temp:
        stats.append(f"CPU {temp}")
    console.print(f"[{C_DIM}]" + " • ".join(stats) + "[/]\n")

    if cfg.get("agent_mode") and answer_buf:
        apply_agent_actions(answer_buf)
    return answer_buf.strip()


def chat_screen(cfg: dict, history: list):
    if not loaded_model_path:
        if cfg.get("active_model") and Path(cfg["active_model"]).exists():
            if not start_server(Path(cfg["active_model"]), cfg):
                return
        else:
            models_screen(cfg)
            if not loaded_model_path:
                return

    console.clear()
    render_status_bar(cfg)
    console.print(f"[{C_DIM}]Введи 0 — вернуться в меню  •  Ctrl+C — остановить генерацию[/]")
    console.print(Rule(style=C_BORDER))

    while True:
        try:
            tag = f"[bold {C_STAR}]агент[/]" if cfg.get("agent_mode") else f"[bold {C_FRONT}]volt[/]"
            text = console.input(f"{tag} [{C_DIM}]>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            return

        if not text:
            continue
        if text == "0":
            return

        history.append({"role": "user", "content": text})
        reply = chat_turn(history, cfg)
        if reply:
            history.append({"role": "assistant", "content": reply})


# === Главный экран ===
def main():
    cfg = load_config()
    history = []
    first_boot = True

    while True:
        console.clear()
        render_logo(animated=first_boot and cfg.get("animate_logo", True))
        first_boot = False
        render_status_bar(cfg)

        chat_label = "Открыть Агент" if cfg.get("agent_mode") else "Открыть Чат"
        menu_items = [
            {
                "title": chat_label,
                "desc": f"Сообщений в диалоге: {len(history)}" if history else "Начать новый диалог",
                "value": "chat",
            },
            {
                "title": "Модели",
                "desc": "Каталог, описания, скачивание и локальные GGUF",
                "value": "models",
            },
            {
                "title": "Настройки",
                "desc": "Потоки CPU, контекст, температура, режим агента и папки",
                "value": "settings",
            },
            {
                "title": "Очистить историю чата",
                "desc": "Сбросить контекст текущего диалога",
                "value": "clear",
            },
            {
                "title": "Выход",
                "desc": "Выгрузить модель из памяти и закрыть Volt CLI",
                "value": "exit",
            },
        ]

        action = pick_menu("⚡ Главное меню", menu_items, allow_back=False)
        if action == "chat":
            chat_screen(cfg, history)
        elif action == "models":
            models_screen(cfg)
        elif action == "settings":
            settings_screen(cfg)
        elif action == "clear":
            history.clear()
        elif action == "exit":
            stop_server()
            console.print(f"[{C_DIM}]До встречи ⚡[/]")
            break


if __name__ == "__main__":
    main()
