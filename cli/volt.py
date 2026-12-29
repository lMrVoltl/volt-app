#!/usr/bin/env python3
"""
VOLT CLI — Local AI Terminal Interface for Termux
Brand: VOLTAGE (@VoltMr)
"""

import atexit
import html as html_lib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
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
CLI_VERSION = "3.0.0"
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_JSON = ROOT_DIR / "shared" / "models.json"
DEFAULT_MODELS_DIR = Path.home() / ".volt" / "models"
VIZ_DIR = Path.home() / ".volt" / "viz"
CONFIG_FILE = Path.home() / ".volt" / "config.json"
DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR.mkdir(parents=True, exist_ok=True)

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

# 3 режима мышления как в приложении
THINK_MODES = {
    "fast": ("Быстрый", C_DIM),
    "think": ("Думающий", C_STAR),
    "max": ("Максимум", C_FRONT),
}

LOGO_ROWS = [
    ("     ▒▒▒▒▒▒", "", ""),
    ("    ▒▒▒▒▒▒      ", "", "✦"),
    ("   ▒▒▒▒▒▒▒▒ ", "██████", ""),
    ("     ▒▒▒▒▒ ", "██████", ""),
    ("    ▒▒▒▒▒ ", "██████████", ""),
    ("   ▒▒▒▒      ", "██████", ""),
    ("  ▒▒        ", "█████", ""),
    ("           ", "████", ""),
    ("          ", "██", ""),
]


def mk_line(markup: str) -> Text:
    t = Text.from_markup(markup)
    t.no_wrap = True
    t.overflow = "ellipsis"
    return t


# === Простое цифровое меню (без стрелок и termios) ===
def pick_menu(title: str, items: list, subtitle: str = "", allow_back: bool = True, back_label: str = "Назад"):
    while True:
        lines = []
        if subtitle:
            lines.append(mk_line(f"[{C_DIM}]{subtitle}[/]"))
            lines.append(Text(""))

        for i, item in enumerate(items, 1):
            badge = f" {item['badge']}" if item.get("badge") else ""
            lines.append(mk_line(f"[bold {C_FRONT}]{i}.[/] [bold {C_TEXT}]{item['title']}[/]{badge}"))
            if item.get("desc"):
                lines.append(mk_line(f"   [{C_DIM}]{item['desc']}[/]"))

        if allow_back:
            lines.append(Text(""))
            lines.append(mk_line(f"[{C_DIM}]0. {back_label}[/]"))

        console.print(
            Panel(
                Group(*lines),
                title=f"[bold {C_FRONT}]{title}[/]",
                title_align="left",
                border_style=C_BORDER,
                padding=(0, 1),
            )
        )

        try:
            raw = console.input(f"[bold {C_FRONT}]Выбор >[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw == "0" and allow_back:
            return None
        if raw.isdigit():
            n = int(raw)
            if 1 <= n <= len(items):
                return items[n - 1]["value"]
        console.print(f"[{C_ERR}]Введи цифру от {0 if allow_back else 1} до {len(items)}[/]")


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


# === Система обновлений через GitHub ===
def check_update_available() -> bool:
    if not (ROOT_DIR / ".git").exists():
        return False
    try:
        local = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=2,
        ).stdout.strip()
        remote_out = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "ls-remote", "origin", "HEAD"],
            capture_output=True, text=True, timeout=3,
        ).stdout.strip()
        if not local or not remote_out:
            return False
        remote = remote_out.split()[0]
        return local != remote
    except Exception:
        return False


def run_self_update():
    console.clear()
    console.print(Panel(f"[bold {C_FRONT}]🔄 Проверка и установка обновлений Volt CLI...[/]", border_style=C_BORDER))
    try:
        res = subprocess.run(
            ["git", "-C", str(ROOT_DIR), "pull", "--ff-only"],
            capture_output=True, text=True, timeout=30,
        )
        out = (res.stdout + "\n" + res.stderr).strip()
        if res.returncode != 0:
            console.print(f"[{C_ERR}]❌ Не удалось обновиться:[/]\n{out}")
            console.input(f"\n[{C_DIM}]Нажми Enter...[/]")
            return

        if "Already up to date" in out or "Уже обновлено" in out:
            console.print(f"[{C_OK}]✅ У тебя уже установлена последняя версия ({CLI_VERSION}).[/]")
            time.sleep(1.3)
            return

        console.print(f"[{C_OK}]✅ Обновление скачано![/]\n[{C_DIM}]{out}[/]")
        console.print(f"[{C_FRONT}]Перезапуск Volt CLI...[/]")
        stop_server()
        time.sleep(0.8)
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve())])
    except Exception as e:
        console.print(f"[{C_ERR}]❌ Ошибка обновления: {e}[/]")
        console.input(f"\n[{C_DIM}]Нажми Enter...[/]")


# === Конфиг и поиск моделей ===
def load_config():
    defaults = {
        "active_model": None,
        "threads": max(2, (os.cpu_count() or 4) - 2),
        "ctx_size": 4096,
        "temperature": 0.7,
        "think_mode": "think",
        "web_search": True,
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
    if defaults.get("think_mode") not in THINK_MODES:
        defaults["think_mode"] = "think"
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
        console.print(Panel(f"[{C_ERR}]Не найден llama-server.[/]\n[{C_DIM}]Запусти: bash ~/volt-app/cli/install.sh[/]", border_style=C_ERR))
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

    log_path = Path.home() / ".volt" / "server.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        server_proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file)

    max_wait_sec = 120.0
    t0 = time.time()
    with Live(console=console, refresh_per_second=12, transient=True) as live:
        while True:
            elapsed = time.time() - t0
            used, total = get_ram_info()
            ram_str = f" • RAM {used:.1f}/{total:.1f} ГБ" if total > 0 else ""
            sp = Spinner(
                "dots",
                text=Text.from_markup(
                    f"[{C_FRONT}]Модель загружается в память[/] [{C_DIM}]({model_path.name} • {elapsed:.1f} с{ram_str})[/]"
                ),
                style=C_FRONT,
            )
            live.update(Panel(sp, border_style=C_BORDER, padding=(0, 1)))

            if server_proc.poll() is not None:
                console.print(f"[{C_ERR}]❌ Ошибка запуска модели. Лог: ~/.volt/server.log[/]")
                time.sleep(2)
                return False

            if elapsed >= max_wait_sec:
                stop_server()
                console.print(f"[{C_ERR}]❌ Таймаут запуска модели ({int(max_wait_sec)} с). Лог: ~/.volt/server.log[/]")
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


# === Логотип и статус ===
def render_logo(animated=False):
    cols = shutil.get_terminal_size((44, 24)).columns
    if cols < 32:
        console.print(Align.center(Text.from_markup(f"[bold {C_FRONT}]⚡⚡[/][bold {C_STAR}]✦[/] [bold {C_TEXT}]VOLTAGE[/]")))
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

    console.print(Align.center(Text.from_markup(f"[bold {C_FRONT}]V O L T A G E[/]  [{C_DIM}]•  Termux CLI v{CLI_VERSION}[/]")))


def render_status_bar(cfg: dict):
    used, total = get_ram_info()
    temp = get_cpu_temp()
    if loaded_model_path:
        m_name = loaded_model_path.stem
        state = f"[{C_OK}]●[/]"
    elif cfg.get("active_model") and Path(cfg["active_model"]).exists():
        m_name = Path(cfg["active_model"]).stem
        state = f"[{C_DIM}]○[/]"
    else:
        m_name = "модель не выбрана"
        state = f"[{C_DIM}]○[/]"

    if len(m_name) > 20:
        m_name = m_name[:17] + "..."

    mode = f"[{C_STAR}]Агент[/]" if cfg.get("agent_mode") else f"[{C_FRONT}]Чат[/]"
    t_lbl, t_col = THINK_MODES.get(cfg.get("think_mode", "think"), ("Думающий", C_STAR))
    meta = [mode, f"[{t_col}]✦ {t_lbl}[/]"]
    if total > 0:
        meta.append(f"{used:.1f}/{total:.0f}ГБ")
    if temp:
        meta.append(temp)

    console.print(mk_line(f"{state} [bold {C_TEXT}]{m_name}[/] [{C_DIM}]• " + " • ".join(meta) + "[/]"))


def pick_think_mode(cfg: dict):
    console.clear()
    v = pick_menu(
        "✦ Режим мышления",
        [
            {"title": "Быстрый", "desc": "Мгновенный ответ без этапа размышлений", "value": "fast"},
            {"title": "Думающий", "desc": "Стандартные рассуждения перед ответом", "value": "think"},
            {"title": "Максимум", "desc": "Глубокий пошаговый анализ и самопроверка", "value": "max"},
        ],
        back_label="Отмена",
    )
    if v:
        cfg["think_mode"] = v
        save_config(cfg)


# === Скачивание и 2-уровневый каталог моделей ===
def download_quant(model_name: str, quant: dict) -> Path:
    dst = DEFAULT_MODELS_DIR / quant["filename"]
    tmp = DEFAULT_MODELS_DIR / (quant["filename"] + ".part")
    max_attempts = 6

    for attempt in range(1, max_attempts + 1):
        downloaded = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "VoltCLI/3.0"}
        if downloaded > 0:
            headers["Range"] = f"bytes={downloaded}-"

        req = urllib.request.Request(quant["url"], headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                status = getattr(resp, "status", 200)
                append_mode = (status == 206 and downloaded > 0)
                if not append_mode:
                    downloaded = 0

                content_len = int(resp.headers.get("Content-Length", 0) or 0)
                total_size = (downloaded + content_len) if content_len > 0 else 0

                with Progress(
                    SpinnerColumn(style=C_FRONT),
                    TextColumn(f"[{C_TEXT}]{{task.description}}"),
                    BarColumn(complete_style=C_FRONT, finished_style=C_OK),
                    DownloadColumn(),
                    TransferSpeedColumn(),
                    TimeRemainingColumn(),
                    console=console,
                ) as progress:
                    desc = f"{model_name} [{quant['label']}]" + (f" (докачка {attempt}/{max_attempts})" if append_mode else "")
                    task = progress.add_task(desc, total=total_size or None, completed=downloaded)
                    with open(tmp, "ab" if append_mode else "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            progress.update(task, advance=len(chunk))

                if total_size > 0 and downloaded < total_size:
                    raise IOError(f"Неполная загрузка: {downloaded} / {total_size}")

            tmp.rename(dst)
            console.print(f"[{C_OK}]✅ Скачано:[/] {dst}")
            time.sleep(0.8)
            return dst

        except urllib.error.HTTPError as e:
            if e.code == 416:
                expected_total = -1
                content_range = e.headers.get("Content-Range", "")
                if "/" in content_range:
                    total_str = content_range.rsplit("/", 1)[-1].strip()
                    if total_str.isdigit():
                        expected_total = int(total_str)
                if expected_total <= 0:
                    try:
                        hreq = urllib.request.Request(quant["url"], method="HEAD", headers={"User-Agent": "VoltCLI/3.0"})
                        with urllib.request.urlopen(hreq, timeout=20) as hresp:
                            cl = hresp.headers.get("Content-Length", "").strip()
                            if cl.isdigit():
                                expected_total = int(cl)
                    except Exception:
                        pass
                if expected_total > 0 and downloaded == expected_total:
                    tmp.rename(dst)
                    console.print(f"[{C_OK}]✅ Скачано:[/] {dst}")
                    time.sleep(0.8)
                    return dst
                if tmp.exists():
                    tmp.unlink()
                if attempt >= max_attempts:
                    raise
                console.print(f"[{C_DIM}]Сброс битого диапазона (HTTP 416), повтор...[/]")
                time.sleep(1.0)
                continue
            if e.code in (403, 404) or attempt >= max_attempts:
                raise
            console.print(f"[{C_DIM}]HTTP {e.code}, повтор {attempt}/{max_attempts}...[/]")
            time.sleep(2.0)

        except Exception as e:
            if attempt >= max_attempts:
                raise
            console.print(f"[{C_DIM}]Обрыв ({e}), докачка {attempt}/{max_attempts}...[/]")
            time.sleep(2.0)

    raise RuntimeError("Не удалось скачать файл")


def model_detail_screen(cfg: dict, model: dict):
    while True:
        console.clear()
        local_map = scan_local_ggufs(cfg)
        meta = []
        if model.get("params"):
            meta.append(f"[{C_DIM}]Параметры:[/] [bold]{model['params']}[/]")
        if model.get("ram_req"):
            meta.append(f"[{C_DIM}]Память:[/] [bold]{model['ram_req']}[/]")
        meta.append(f"[{C_DIM}]Мышление:[/] [{C_OK if model.get('thinking') else C_DIM}]{'Да' if model.get('thinking') else 'Нет'}[/]")

        console.print(
            Panel(
                f"[bold {C_TEXT}]{model['details']}[/]\n\n" + "   ".join(meta),
                title=f"[bold {C_FRONT}]⚡ {model['name']}[/]",
                title_align="left",
                border_style=C_BORDER,
                padding=(0, 1),
            )
        )

        actions = []
        downloaded = []
        for q in model["quants"]:
            lp = local_map.get(q["filename"].lower())
            if lp:
                mb = lp.stat().st_size // (1024 * 1024)
                downloaded.append((q, lp))
                actions.append({
                    "title": f"Запустить {q['label']}",
                    "desc": f"Локально ({mb} МБ) • {lp.parent}",
                    "badge": f"[{C_OK}]●[/]",
                    "value": ("run", lp),
                })
            else:
                sz = f"~{q['size_mb']} МБ • " if q.get("size_mb") else ""
                actions.append({
                    "title": f"Скачать и запустить {q['label']}",
                    "desc": f"{sz}Hugging Face",
                    "badge": f"[{C_DIM}]↓[/]",
                    "value": ("download", q),
                })

        for q, lp in downloaded:
            actions.append({
                "title": f"Удалить {q['label']}",
                "desc": str(lp),
                "badge": f"[{C_ERR}]✕[/]",
                "value": ("delete", lp),
            })

        res = pick_menu("Действия", actions, back_label="К списку моделей")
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
                console.print(f"[{C_OK}]🗑 Удалено.[/]")
                time.sleep(0.7)
            except Exception as e:
                console.print(f"[{C_ERR}]Ошибка: {e}[/]")
                time.sleep(1.5)


def models_screen(cfg: dict):
    while True:
        console.clear()
        catalog = load_catalog()
        local_map = scan_local_ggufs(cfg)
        cat_files = set()

        items = []
        for m in catalog:
            has_local = False
            for q in m["quants"]:
                fn = q["filename"].lower()
                cat_files.add(fn)
                if fn in local_map:
                    has_local = True
            items.append({
                "title": m["name"],
                "desc": m["short"],
                "badge": f"[{C_OK}]● Локально[/]" if has_local else f"[{C_DIM}]○ Облако[/]",
                "value": ("catalog", m),
            })

        for fn, path in local_map.items():
            if fn not in cat_files:
                mb = path.stat().st_size // (1024 * 1024)
                items.append({
                    "title": path.stem,
                    "desc": f"Локальный файл ({mb} МБ) • {path.parent}",
                    "badge": f"[{C_OK}]● Найдена[/]",
                    "value": ("local", path),
                })

        choice = pick_menu("📦 Модели", items, subtitle="Выбери модель для подробностей и запуска", back_label="Главное меню")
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


# === Настройки ===
def settings_screen(cfg: dict):
    while True:
        console.clear()
        mode_lbl = "Агент" if cfg["agent_mode"] else "Чат"
        think_lbl = THINK_MODES.get(cfg.get("think_mode", "think"))[0]
        search_lbl = "Вкл" if cfg.get("web_search", True) else "Выкл"
        anim_lbl = "Вкл" if cfg.get("animate_logo", True) else "Выкл"
        dirs_count = len(get_search_dirs(cfg))

        items = [
            {"title": f"Режим мышления: {think_lbl}", "value": "think"},
            {"title": f"Режим работы: {mode_lbl}", "value": "agent"},
            {"title": f"Поиск в интернете (<search>): {search_lbl}", "value": "search"},
            {"title": f"Потоки CPU: {cfg['threads']}", "value": "threads"},
            {"title": f"Контекст: {cfg['ctx_size']}", "value": "ctx"},
            {"title": f"Температура: {cfg['temperature']}", "value": "temp"},
            {"title": f"Папки с моделями ({dirs_count})", "value": "dirs"},
            {"title": f"Анимация логотипа: {anim_lbl}", "value": "anim"},
        ]

        res = pick_menu("⚙ Настройки", items, back_label="Главное меню")
        if res is None:
            return

        if res == "think":
            pick_think_mode(cfg)
            continue
        elif res == "agent":
            cfg["agent_mode"] = not cfg["agent_mode"]
        elif res == "search":
            cfg["web_search"] = not cfg.get("web_search", True)
        elif res == "anim":
            cfg["animate_logo"] = not cfg.get("animate_logo", True)
        elif res == "threads":
            console.clear()
            v = pick_menu("Потоки CPU", [{"title": f"{t} потоков", "value": t} for t in (2, 4, 6, 8)])
            if v:
                cfg["threads"] = v
        elif res == "ctx":
            console.clear()
            v = pick_menu("Контекст", [
                {"title": "2048", "desc": "Минимум RAM", "value": 2048},
                {"title": "4096", "desc": "Оптимально", "value": 4096},
                {"title": "8192", "desc": "Длинный код", "value": 8192},
            ])
            if v:
                cfg["ctx_size"] = v
        elif res == "temp":
            console.clear()
            v = pick_menu("Температура", [
                {"title": "0.3 — Точность", "value": 0.3},
                {"title": "0.7 — Баланс (как в приложении)", "value": 0.7},
                {"title": "0.9 — Креатив", "value": 0.9},
            ])
            if v:
                cfg["temperature"] = v
        elif res == "dirs":
            console.clear()
            console.print(f"[bold {C_FRONT}]Папки поиска .gguf:[/]")
            for d in get_search_dirs(cfg):
                console.print(f"  • {d}")
            console.print()
            sub = pick_menu("Папки моделей", [
                {"title": "Подключить память телефона (Download)", "value": "storage"},
                {"title": "Добавить путь вручную", "value": "add"},
            ])
            if sub == "storage":
                subprocess.run(["termux-setup-storage"], check=False)
                time.sleep(1)
            elif sub == "add":
                p_in = console.input(f"[{C_FRONT}]Путь к папке: [/]").strip()
                if p_in:
                    cfg.setdefault("extra_model_dirs", []).append(p_in)

        save_config(cfg)


# === Встроенный поиск <search>, volt-viz и Агент ===
def web_search_ddg(query: str) -> str:
    try:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote(query)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            page = resp.read().decode("utf-8", errors="ignore")
        snippets = re.findall(r'class="result__snippet"[^>]*>([\s\S]*?)</a>', page)
        titles = re.findall(r'class="result__a"[^>]*>([\s\S]*?)</a>', page)
        out = []
        for t, s in zip(titles[:4], snippets[:4]):
            t_clean = html_lib.unescape(re.sub(r"<[^>]+>", "", t)).strip()
            s_clean = html_lib.unescape(re.sub(r"<[^>]+>", "", s)).strip()
            out.append(f"- {t_clean}: {s_clean}")
        return "\n".join(out) if out else "Ничего не найдено."
    except Exception as e:
        return f"Ошибка поиска: {e}"


def handle_viz_and_agent(reply_text: str, cfg: dict):
    # 1. volt-viz сцены -> сохраняем HTML и предлагаем открыть в браузере
    viz_matches = re.findall(r"```(?:volt-viz|html)\n([\s\S]*?)```", reply_text)
    if viz_matches:
        scene_html = viz_matches[-1].strip()
        if "<html" not in scene_html.lower():
            scene_html = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width,initial-scale=1'>"
                "<style>body{background:#0f1117;color:#e2e8f0;margin:0;padding:12px;font-family:sans-serif;}</style>"
                f"</head><body>{scene_html}</body></html>"
            )
        out_path = VIZ_DIR / "last_scene.html"
        out_path.write_text(scene_html, encoding="utf-8")
        console.print(f"[{C_STAR}]✦ Сцена volt-viz сохранена:[/] {out_path}")
        if shutil.which("termux-open"):
            ans = console.input(f"[{C_FRONT}]Открыть сцену в браузере? (1 — да / Enter — нет): [/]").strip()
            if ans == "1":
                subprocess.Popen(["termux-open", str(out_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Агент: <write_file>
    if cfg.get("agent_mode"):
        cwd = Path.cwd().resolve()
        matches = re.findall(r'<write_file\s+path="([^"]+)">([\s\S]*?)</write_file>', reply_text)
        for rel_path, content in matches:
            raw_p = rel_path.strip()
            if not raw_p or Path(raw_p).is_absolute():
                console.print(f"[{C_ERR}]⛔ Отклонён небезопасный путь:[/] {rel_path}")
                continue
            target = (cwd / raw_p).resolve()
            if target != cwd and cwd not in target.parents:
                console.print(f"[{C_ERR}]⛔ Отклонён выход за пределы рабочей папки:[/] {rel_path}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content.strip() + "\n", encoding="utf-8")
            console.print(f"[{C_OK}]📝 Агент записал файл:[/] [bold]{target}[/]")


# === Системный промпт (синхронизирован с приложением) ===
def build_system_prompt(cfg: dict) -> str:
    m_name = (loaded_model_path.stem.lower() if loaded_model_path else "")
    is_volt = "volt" in m_name or "quantum" in m_name
    think_mode = cfg.get("think_mode", "think")

    if is_volt:
        title = "Volt Quantum 3.5 Core"
        prompt = (
            f"Ты — {title}, локальный ИИ-ассистент проекта Volt AI. "
            "Отвечай грамотно, ясно и по делу на русском языке. "
            "Не выдумывай лишних деталей о себе."
        )
    else:
        prompt = (
            "Ты — полезный локальный ИИ-ассистент. "
            "Отвечай грамотно, естественно и точно на русском языке."
        )

    if think_mode == "fast":
        prompt += " Отвечай сразу, кратко и по существу, без размышлений."
    elif think_mode == "max":
        prompt += " Режим «Максимум»: проведи глубокий пошаговый анализ задачи, проверь детали и дай точный итоговый ответ."

    if cfg.get("web_search", True):
        prompt += " <search>запрос</search> используй ТОЛЬКО если пользователь сам просил найти актуальные данные в интернете."
    prompt += " Для графиков/схем volt-viz используй <canvas> и цикл for в JS, не рисуй параболы/кривые вручную через SVG <polyline>."

    if cfg.get("agent_mode"):
        prompt += ' Ты работаешь в режиме файлового агента. Чтобы создать или изменить файл, используй <write_file path="путь/файл">код</write_file>.'

    return prompt


# === Генерация ответа ===
def chat_turn(messages: list, cfg: dict, allow_search: bool = True):
    think_mode = cfg.get("think_mode", "think")
    sys_prompt = build_system_prompt(cfg)

    # Параметры сэмплинга как в приложении (убирают орфографические ошибки и мусор)
    payload = {
        "model": "volt-local",
        "messages": [{"role": "system", "content": sys_prompt}] + messages,
        "stream": True,
        "temperature": cfg.get("temperature", 0.7),
        "top_p": 0.9,
        "top_k": 40,
        "min_p": 0.05,
        "repeat_penalty": 1.1,
        "chat_template_kwargs": {"enable_thinking": think_mode != "fast"},
    }
    if think_mode == "fast":
        payload["reasoning_budget"] = 0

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
    used_reasoning_field = False
    raw_content = ""
    think_buf = ""
    answer_buf = ""
    in_think = False
    is_done = False
    tokens = 0

    def build_view():
        blocks = []
        elapsed = time.time() - t_start
        if t_first is None and not is_done:
            return Spinner("dots", text=Text.from_markup(f"[{C_FRONT}]Модель думает... ({elapsed:.1f} с)[/]"), style=C_FRONT)

        if think_mode != "fast" and (think_buf.strip() or in_think):
            sec = (time.time() - t_think_start) if (in_think and t_think_start) else think_dur
            hdr = f"[{C_STAR}]✦ Размышление... ({sec:.1f} с)[/]" if in_think else f"[{C_DIM}]✦ Размышление ({sec:.1f} с)[/]"
            blocks.append(Panel(Text(think_buf.strip() or "...", style=C_DIM), title=hdr, title_align="left", border_style=C_BORDER, padding=(0, 1)))

        if answer_buf.strip():
            blocks.append(Markdown(answer_buf.strip()))
        elif not is_done and not in_think:
            blocks.append(Spinner("dots", text=Text.from_markup(f"[{C_FRONT}]Генерация ответа...[/]"), style=C_FRONT))

        return Group(*blocks) if blocks else Text("")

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
                        used_reasoning_field = True
                        if not in_think:
                            in_think = True
                            t_think_start = t_think_start or time.time()
                        think_buf += r_chunk

                    if c_chunk:
                        if used_reasoning_field:
                            if in_think:
                                in_think = False
                                if t_think_start:
                                    think_dur = time.time() - t_think_start
                            answer_buf += c_chunk.replace("</think>", "").replace("<think>", "")
                        else:
                            raw_content += c_chunk
                            if "</think>" in raw_content:
                                t_part, a_part = raw_content.split("</think>", 1)
                                think_buf = t_part.replace("<think>", "")
                                answer_buf = a_part
                                if in_think:
                                    in_think = False
                                    if t_think_start:
                                        think_dur = time.time() - t_think_start
                            elif "<think>" in raw_content:
                                if not in_think:
                                    in_think = True
                                    t_think_start = t_think_start or time.time()
                                think_buf = raw_content.split("<think>", 1)[1]
                                answer_buf = ""
                            else:
                                answer_buf = raw_content
                    live.update(build_view())

            is_done = True
            if in_think and t_think_start:
                in_think = False
                think_dur = time.time() - t_think_start
            live.update(build_view())
    except KeyboardInterrupt:
        is_done = True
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

    final_reply = answer_buf.strip()

    # Встроенный поиск <search>...</search> как в приложении
    if allow_search and cfg.get("web_search", True):
        m_search = re.search(r"<search>(.*?)</search>", final_reply, re.S)
        if m_search:
            q = m_search.group(1).strip()
            console.print(f"[{C_STAR}]🔎 Поиск:[/] {q}")
            results = web_search_ddg(q)
            sub_msgs = messages + [
                {"role": "assistant", "content": final_reply},
                {"role": "user", "content": f"Результаты поиска по запросу «{q}»:\n{results}\nДай точный ответ на основе этих данных."},
            ]
            return chat_turn(sub_msgs, cfg, allow_search=False)

    if final_reply:
        handle_viz_and_agent(final_reply, cfg)
    return final_reply


def draw_chat_header(cfg: dict):
    console.clear()
    render_status_bar(cfg)
    t_lbl, t_col = THINK_MODES.get(cfg.get("think_mode", "think"), ("Думающий", C_STAR))
    bar = (
        f"[{C_FRONT}][0][/] [{C_DIM}]Меню[/]  •  "
        f"[{C_FRONT}][!][/] [{C_DIM}]Режим:[/] [{t_col}]{t_lbl}[/]  •  "
        f"[{C_FRONT}][+][/] [{C_DIM}]Сброс[/]"
    )
    console.print(mk_line(bar))
    console.print(Rule(style=C_BORDER))


def chat_screen(cfg: dict, history: list):
    if not loaded_model_path:
        if cfg.get("active_model") and Path(cfg["active_model"]).exists():
            if not start_server(Path(cfg["active_model"]), cfg):
                return
        else:
            models_screen(cfg)
            if not loaded_model_path:
                return

    draw_chat_header(cfg)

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
        if text == "!":
            pick_think_mode(cfg)
            draw_chat_header(cfg)
            continue
        if text == "+":
            history.clear()
            draw_chat_header(cfg)
            continue

        history.append({"role": "user", "content": text})
        reply = chat_turn(history, cfg)
        if reply:
            history.append({"role": "assistant", "content": reply})


# === Главный экран ===
def main():
    cfg = load_config()
    history = []
    first_boot = True
    has_update = check_update_available()

    while True:
        console.clear()
        term = shutil.get_terminal_size((44, 24))
        if term.lines >= 21:
            render_logo(animated=first_boot and cfg.get("animate_logo", True))
        else:
            console.print(Align.center(Text.from_markup(f"[bold {C_FRONT}]⚡⚡[/][bold {C_STAR}]✦[/] [bold {C_TEXT}]VOLTAGE[/]")))
        first_boot = False
        render_status_bar(cfg)

        chat_label = "Агент" if cfg.get("agent_mode") else "Чат"
        hist_badge = f"[{C_DIM}]({len(history)})[/]" if history else ""
        upd_badge = f"[{C_OK}]↑ Доступно[/]" if has_update else f"[{C_DIM}]v{CLI_VERSION}[/]"

        menu_items = [
            {"title": chat_label, "badge": hist_badge, "value": "chat"},
            {"title": "Модели", "value": "models"},
            {"title": "Настройки", "value": "settings"},
            {"title": "Обновить Volt CLI", "badge": upd_badge, "value": "update"},
            {"title": "Сбросить чат", "value": "clear"},
            {"title": "Выход", "value": "exit"},
        ]

        action = pick_menu("⚡ Меню", menu_items, allow_back=False)
        if action == "chat":
            chat_screen(cfg, history)
        elif action == "models":
            models_screen(cfg)
        elif action == "settings":
            settings_screen(cfg)
        elif action == "update":
            run_self_update()
            has_update = check_update_available()
        elif action == "clear":
            history.clear()
        elif action == "exit":
            stop_server()
            console.print(f"[{C_DIM}]До встречи ⚡[/]")
            break


if __name__ == "__main__":
    main()
