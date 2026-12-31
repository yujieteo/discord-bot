#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes.util
import importlib
import json
import os
import platform
import shlex
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUS_PASS = "PASS"
STATUS_WARN = "WARN"
STATUS_FAIL = "FAIL"
DEFAULT_TOKEN_FILE = "~/.config/discord-bot/token"
DEFAULT_GEMINI_KEY_FILE = "~/.config/discord-bot/gemini-api-key"
GIB = 1024.0 * 1024.0 * 1024.0


@dataclass(frozen=True, slots=True)
class CheckResult:
    category: str
    name: str
    status: str
    required: bool
    detail: str
    fix: str = ""


def _config() -> object:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return importlib.import_module("friendbot.config")


def _cfg_str(attr: str) -> str:
    return str(getattr(_config(), attr)())


def _cfg_bool(attr: str) -> bool:
    return bool(getattr(_config(), attr)())


def _cfg_int(attr: str) -> int:
    return int(getattr(_config(), attr)())


def _cfg_path(attr: str) -> Path:
    value = getattr(_config(), attr)()
    return value if isinstance(value, Path) else Path(str(value))


def _read_linux_meminfo() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0, 0
    total_kb = 0
    swap_kb = 0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("SwapTotal:"):
                swap_kb = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0, 0
    return total_kb * 1024, swap_kb * 1024


def _read_macos_memory() -> tuple[int, int]:
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            return int(proc.stdout.strip()), 0
    except (OSError, subprocess.SubprocessError):
        pass
    return 0, 0


def _memory_bytes() -> tuple[int, int]:
    if platform.system() == "Linux":
        return _read_linux_meminfo()
    if platform.system() == "Darwin":
        return _read_macos_memory()
    return 0, 0


def _has_gemini_key() -> bool:
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return True
    key_file = Path(
        os.environ.get("GEMINI_API_KEY_FILE", DEFAULT_GEMINI_KEY_FILE)
    ).expanduser()
    try:
        return key_file.is_file() and bool(key_file.read_text(encoding="utf-8").strip())
    except OSError:
        return False


def _has_discord_token() -> tuple[bool, str]:
    if os.environ.get("DISCORD_TOKEN", "").strip():
        return True, "DISCORD_TOKEN env var"
    token_file = Path(DEFAULT_TOKEN_FILE).expanduser()
    try:
        if token_file.is_file() and token_file.read_text(encoding="utf-8").strip():
            return True, str(token_file)
    except OSError:
        pass
    return False, "missing"


def _find_sd_server_bin() -> str | None:
    override = _cfg_str("image_server_bin")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_file():
            return str(candidate)
        found = shutil.which(override)
        if found is not None:
            return found
    found = shutil.which("sd-server")
    if found is not None:
        return found
    for path in (
        Path("~/.local/bin/sd-server").expanduser(),
        Path("/usr/local/bin/sd-server"),
    ):
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _check_system() -> list[CheckResult]:
    results: list[CheckResult] = []
    os_label = f"{platform.system()} {platform.release()}"
    arch = platform.machine()
    cpus = os.cpu_count() or 1
    ram_bytes, swap_bytes = _memory_bytes()
    ram_gb = ram_bytes / GIB if ram_bytes else 0.0
    swap_gb = swap_bytes / GIB if swap_bytes else 0.0
    mem_text = (
        f"{ram_gb:.1f} GiB RAM, {swap_gb:.1f} GiB swap" if ram_bytes else "RAM unknown"
    )
    results.append(
        CheckResult(
            category="system",
            name="host",
            status=STATUS_PASS,
            required=False,
            detail=f"{os_label} ({arch}), {cpus} CPU(s), {mem_text}",
        )
    )
    total_gb = ram_gb + swap_gb
    backend = _cfg_str("image_backend")
    if (
        ram_bytes
        and backend in {"auto", "local"}
        and _find_sd_server_bin()
        and total_gb < 6.0
    ):
        results.append(
            CheckResult(
                category="system",
                name="memory_sd",
                status=STATUS_WARN,
                required=False,
                detail=(
                    f"{ram_gb:.1f} GiB RAM (+ {swap_gb:.1f} GiB swap) is tight "
                    "for local SD-Turbo (~5 GiB)"
                ),
                fix=(
                    "Set IMAGE_BACKEND=gemini with GEMINI_API_KEY, or use an "
                    "Ampere A1 instance (24 GiB RAM)."
                ),
            )
        )
    if ram_bytes and _cfg_bool("kokoro_enabled") and total_gb < 1.5:
        results.append(
            CheckResult(
                category="system",
                name="memory_kokoro",
                status=STATUS_WARN,
                required=False,
                detail=(
                    f"{ram_gb:.1f} GiB RAM (+ {swap_gb:.1f} GiB swap) is tight "
                    "for Kokoro ONNX (~600 MiB)"
                ),
                fix=(
                    "Add a 2 GiB swapfile or set KOKORO_ENABLED=0 with GEMINI_API_KEY."
                ),
            )
        )
    return results


def _check_sqlite_capabilities(db_file: Path) -> tuple[bool, str]:
    parent = db_file.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=parent, prefix=".doctor-", delete=True):
            pass
    except OSError as exc:
        return False, f"DB parent {parent} not writable: {exc}"
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _doc_fts USING fts5(body)")
            conn.execute("DROP TABLE _doc_fts")
        finally:
            conn.close()
        with tempfile.TemporaryDirectory(dir=parent, prefix=".doctor-wal-") as tmp:
            probe = Path(tmp) / "probe.db"
            conn = sqlite3.connect(probe)
            try:
                mode = conn.execute("PRAGMA journal_mode=WAL").fetchone()
                wal_ok = bool(mode and str(mode[0]).lower() == "wal")
            finally:
                conn.close()
        if not wal_ok:
            return False, f"SQLite WAL unavailable under {parent}"
    except sqlite3.Error as exc:
        return False, f"SQLite FTS5/WAL check failed: {exc}"
    return True, f"SQLite {sqlite3.sqlite_version} (WAL + FTS5 OK) at {db_file}"


def _check_discord_and_config() -> list[CheckResult]:
    results: list[CheckResult] = []
    has_token, source = _has_discord_token()
    results.append(
        CheckResult(
            category="discord",
            name="token",
            status=STATUS_PASS if has_token else STATUS_FAIL,
            required=True,
            detail=(
                f"Discord token loaded via {source}"
                if has_token
                else "Discord token missing"
            ),
            fix=(
                ""
                if has_token
                else (
                    "Set DISCORD_TOKEN in capyslop.env or write "
                    "~/.config/discord-bot/token."
                )
            ),
        )
    )
    allowed_env = os.environ.get("ALLOWED_CHANNELS", "<default>")
    super_env = os.environ.get("SUPER_GUILD_IDS", "<default>")
    prefix = _cfg_str("bot_prefix")
    owner = _cfg_str("bot_owner_name")
    results.append(
        CheckResult(
            category="discord",
            name="routing_config",
            status=STATUS_PASS,
            required=False,
            detail=(
                f"prefix={prefix!r}, owner={owner!r}, "
                f"ALLOWED_CHANNELS={allowed_env}, SUPER_GUILD_IDS={super_env}"
            ),
        )
    )
    ok, detail = _check_sqlite_capabilities(_cfg_path("db_path"))
    results.append(
        CheckResult(
            category="discord",
            name="sqlite_db",
            status=STATUS_PASS if ok else STATUS_FAIL,
            required=True,
            detail=detail,
            fix=(
                ""
                if ok
                else "Ensure DISCORD_BOT_DB parent is writable with FTS5 + WAL."
            ),
        )
    )
    return results


def _probe_libopus() -> tuple[bool, str]:
    try:
        discord_opus = importlib.import_module("discord.opus")
        if discord_opus.is_loaded():
            return True, "discord.opus loaded"
        loader = getattr(discord_opus, "_load_default", None)
        if callable(loader):
            try:
                if loader() or discord_opus.is_loaded():
                    return True, "discord.opus default loaded"
            except OSError:
                pass
        lib = ctypes.util.find_library("opus")
        if lib:
            discord_opus.load_opus(lib)
            if discord_opus.is_loaded():
                return True, f"loaded {lib}"
    except (ImportError, OSError):
        lib = ctypes.util.find_library("opus")
        if lib:
            return True, f"found {lib}"
    return False, "libopus not found"


def _check_python_and_native() -> list[CheckResult]:
    results: list[CheckResult] = []
    py_ok = sys.version_info >= (3, 12)
    results.append(
        CheckResult(
            category="python",
            name="interpreter",
            status=STATUS_PASS if py_ok else STATUS_FAIL,
            required=True,
            detail=f"Python {platform.python_version()} ({sys.executable})",
            fix="" if py_ok else "Install Python 3.12+ (via uv or Ubuntu 24.04).",
        )
    )
    packages: tuple[tuple[str, bool, str], ...] = (
        ("discord", True, "Run uv sync or pip install 'discord.py[voice]>=2.7.1'."),
        ("davey", True, "Install discord.py[voice]>=2.7.1 (includes davey)."),
        ("nacl", True, "Install PyNaCl (included in discord.py[voice])."),
        ("psutil", True, "Install psutil>=6.0."),
        ("sympy", False, "Install sympy>=1.13 for CAS math features."),
    )
    for mod_name, required, fix in packages:
        try:
            mod = importlib.import_module(mod_name)
            version = str(getattr(mod, "__version__", "installed"))
            results.append(
                CheckResult(
                    category="python",
                    name=mod_name,
                    status=STATUS_PASS,
                    required=required,
                    detail=f"{mod_name} {version}",
                )
            )
        except ImportError:
            results.append(
                CheckResult(
                    category="python",
                    name=mod_name,
                    status=STATUS_FAIL if required else STATUS_WARN,
                    required=required,
                    detail=f"{mod_name} not installed",
                    fix=fix,
                )
            )
    opus_ok, opus_detail = _probe_libopus()
    results.append(
        CheckResult(
            category="python",
            name="libopus",
            status=STATUS_PASS if opus_ok else STATUS_FAIL,
            required=True,
            detail=opus_detail,
            fix=(
                ""
                if opus_ok
                else "Install libopus0 (sudo apt-get install -y libopus0)."
            ),
        )
    )
    ext = "dylib" if platform.system() == "Darwin" else "so"
    fast_lib = ROOT / "friendbot" / f"libcapyfast.{ext}"
    wordle_lib = ROOT / "friendbot" / f"libcapywordle.{ext}"
    fast_env = os.environ.get("CAPY_FAST_LIB", "").strip()
    wordle_env = os.environ.get("CAPY_WORDLE_EXACT_LIB", "").strip()
    has_fast = fast_lib.is_file() or (bool(fast_env) and Path(fast_env).is_file())
    has_wordle = wordle_lib.is_file() or (
        bool(wordle_env) and Path(wordle_env).is_file()
    )
    results.append(
        CheckResult(
            category="python",
            name="native_kernels",
            status=STATUS_PASS if (has_fast and has_wordle) else STATUS_WARN,
            required=False,
            detail=(
                f"libcapyfast={'ok' if has_fast else 'fallback'}, "
                f"libcapywordle={'ok' if has_wordle else 'fallback'}"
            ),
            fix=(
                ""
                if (has_fast and has_wordle)
                else "Run ./scripts/build_fast.sh to compile native SIMD kernels."
            ),
        )
    )
    return results


def _probe_ffmpeg_features(binary: str) -> tuple[bool, bool]:
    has_opus = False
    has_soxr = False
    try:
        enc = subprocess.run(
            [binary, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        has_opus = "libopus" in enc.stdout
        cfg = subprocess.run(
            [binary, "-hide_banner", "-buildconf"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        has_soxr = "libsoxr" in cfg.stdout or "soxr" in cfg.stderr
    except (OSError, subprocess.SubprocessError):
        return False, False
    return has_opus, has_soxr


def _check_media() -> list[CheckResult]:
    results: list[CheckResult] = []
    ffmpeg_raw = _cfg_str("ffmpeg_bin")
    ffmpeg_path = ffmpeg_raw if Path(ffmpeg_raw).is_file() else shutil.which(ffmpeg_raw)
    if ffmpeg_path is None:
        results.append(
            CheckResult(
                category="media",
                name="ffmpeg",
                status=STATUS_FAIL,
                required=True,
                detail=f"{ffmpeg_raw!r} not found",
                fix=(
                    "Install ffmpeg (sudo apt-get install -y ffmpeg) "
                    "or set KOKORO_FFMPEG."
                ),
            )
        )
    else:
        has_opus, has_soxr = _probe_ffmpeg_features(ffmpeg_path)
        if has_opus and has_soxr:
            status = STATUS_PASS
            fix = ""
        elif has_opus:
            status = STATUS_WARN
            fix = (
                "Install an ffmpeg build with --enable-libsoxr for high-precision "
                "capybara pitch shifting."
            )
        else:
            status = STATUS_FAIL
            fix = "Install an ffmpeg build with libopus encoder support."
        opus_tag = "ok" if has_opus else "missing"
        soxr_tag = "ok" if has_soxr else "missing"
        results.append(
            CheckResult(
                category="media",
                name="ffmpeg",
                status=status,
                required=True,
                detail=f"{ffmpeg_path} (libopus={opus_tag}, libsoxr={soxr_tag})",
                fix=fix,
            )
        )
    ytdlp_raw = _cfg_str("ytdlp_bin")
    ytdlp_path = ytdlp_raw if Path(ytdlp_raw).is_file() else shutil.which(ytdlp_raw)
    results.append(
        CheckResult(
            category="media",
            name="yt_dlp",
            status=STATUS_PASS if ytdlp_path else STATUS_WARN,
            required=False,
            detail=(
                ytdlp_path
                if ytdlp_path
                else f"{ytdlp_raw!r} not found (YouTube playback disabled)"
            ),
            fix=(
                ""
                if ytdlp_path
                else "Install yt-dlp (pip install yt-dlp or apt install yt-dlp)."
            ),
        )
    )
    return results


def _probe_llm_models(url: str, api_key: str) -> tuple[bool, str]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(f"{url}/v1/models", headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = body.get("data") if isinstance(body, dict) else None
        if isinstance(items, list) and items:
            first_id = str(items[0].get("id", "unknown"))
            return True, f"reachable at {url} (model={first_id})"
        return True, f"reachable at {url}"
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        return False, f"unreachable at {url} ({exc})"


def _check_llm() -> list[CheckResult]:
    results: list[CheckResult] = []
    url = _cfg_str("llm_url")
    api_key = _cfg_str("llm_api_key")
    has_gemini = _has_gemini_key()
    fallback = _cfg_bool("llm_fallback_gemini")
    if not url or url.casefold() == "gemini":
        if has_gemini and fallback:
            results.append(
                CheckResult(
                    category="llm",
                    name="endpoint",
                    status=STATUS_PASS,
                    required=False,
                    detail="Gemini cloud LLM active (LLM_FALLBACK_GEMINI=1)",
                )
            )
        else:
            results.append(
                CheckResult(
                    category="llm",
                    name="endpoint",
                    status=STATUS_WARN,
                    required=False,
                    detail=(
                        "LLM_URL is empty/gemini without "
                        "GEMINI_API_KEY + LLM_FALLBACK_GEMINI=1"
                    ),
                    fix=(
                        "Set GEMINI_API_KEY and LLM_FALLBACK_GEMINI=1, or point "
                        "LLM_URL to llama-server/OpenAI endpoint."
                    ),
                )
            )
        return results
    ok, detail = _probe_llm_models(url, api_key)
    if ok:
        results.append(
            CheckResult(
                category="llm",
                name="endpoint",
                status=STATUS_PASS,
                required=False,
                detail=detail,
            )
        )
    elif has_gemini and fallback:
        results.append(
            CheckResult(
                category="llm",
                name="endpoint",
                status=STATUS_PASS,
                required=False,
                detail=f"local LLM {detail}; Gemini cloud fallback enabled",
            )
        )
    else:
        results.append(
            CheckResult(
                category="llm",
                name="endpoint",
                status=STATUS_WARN,
                required=False,
                detail=detail,
                fix=(
                    "Start llama-server, set LLM_URL + LLM_API_KEY + LLM_MODEL, "
                    "or set GEMINI_API_KEY + LLM_FALLBACK_GEMINI=1."
                ),
            )
        )
    return results


def _check_voice() -> list[CheckResult]:
    results: list[CheckResult] = []
    enabled = _cfg_bool("kokoro_enabled")
    has_gemini = _has_gemini_key()
    assets = _cfg_path("kokoro_assets")
    model_ok = (assets / "kokoro-v1.0.onnx").is_file()
    voices_ok = (assets / "voices-v1.0.bin").is_file()
    runtime_ok = (assets / "runtime/bin/python").is_file() or (
        ROOT / "speech/.venv/bin/python"
    ).is_file()
    if not enabled:
        status = STATUS_PASS if has_gemini else STATUS_WARN
        detail = (
            "KOKORO_ENABLED=0 (using Gemini Live/REST TTS)"
            if has_gemini
            else "KOKORO_ENABLED=0 and GEMINI_API_KEY unset (TTS disabled)"
        )
        results.append(
            CheckResult(
                category="voice",
                name="kokoro",
                status=status,
                required=False,
                detail=detail,
                fix=(
                    ""
                    if has_gemini
                    else "Set GEMINI_API_KEY or set KOKORO_ENABLED=1 and run "
                    "./speech/setup.sh."
                ),
            )
        )
        return results
    override = os.environ.get("KOKORO_COMMAND", "").strip()
    launcher_ok = False
    launcher_desc = ""
    if override:
        parts = shlex.split(override)
        exe = parts[0] if parts else ""
        launcher_ok = bool(exe) and (
            Path(exe).is_file() or shutil.which(exe) is not None
        )
        launcher_desc = f"KOKORO_COMMAND={exe}"
    elif runtime_ok:
        launcher_ok = True
        launcher_desc = f"local runtime Python (threads={_cfg_int('kokoro_threads')})"
    elif shutil.which("uv") is not None:
        launcher_ok = True
        launcher_desc = "speech/run.sh via uv"
    elif shutil.which("nix") is not None:
        launcher_ok = True
        launcher_desc = "speech/run.sh via nix"
    else:
        launcher_desc = "no runtime Python, uv, or nix found"
    all_ok = model_ok and voices_ok and launcher_ok
    results.append(
        CheckResult(
            category="voice",
            name="kokoro",
            status=STATUS_PASS if all_ok else STATUS_WARN,
            required=False,
            detail=(
                f"assets={assets} (model={'ok' if model_ok else 'missing'}, "
                f"voices={'ok' if voices_ok else 'missing'}, {launcher_desc})"
            ),
            fix=(
                ""
                if all_ok
                else (
                    "Run ./speech/setup.sh (installs Kokoro weights + "
                    "isolated Python 3.12 runtime)."
                )
            ),
        )
    )
    results.append(
        CheckResult(
            category="voice",
            name="gemini_live",
            status=STATUS_PASS if has_gemini else STATUS_WARN,
            required=False,
            detail=(
                "GEMINI_API_KEY configured"
                if has_gemini
                else "GEMINI_API_KEY not set (optional super voice/TTS)"
            ),
            fix=(
                ""
                if has_gemini
                else (
                    "Set GEMINI_API_KEY in capyslop.env to enable ?super voice "
                    "and Gemini fallback."
                )
            ),
        )
    )
    return results


def _check_image() -> list[CheckResult]:
    results: list[CheckResult] = []
    backend = _cfg_str("image_backend")
    has_gemini = _has_gemini_key()
    gemini_model = os.environ.get("GEMINI_IMAGE_MODEL", "").strip()
    if backend == "off":
        results.append(
            CheckResult(
                category="image",
                name="backend",
                status=STATUS_PASS,
                required=False,
                detail="IMAGE_BACKEND=off (image generation disabled)",
            )
        )
        return results
    if backend == "gemini":
        chosen_model = gemini_model or "models/gemini-2.5-flash-image"
        detail = (
            f"IMAGE_BACKEND=gemini (model={chosen_model})"
            if has_gemini
            else "IMAGE_BACKEND=gemini but GEMINI_API_KEY is missing"
        )
        results.append(
            CheckResult(
                category="image",
                name="backend",
                status=STATUS_PASS if has_gemini else STATUS_FAIL,
                required=True,
                detail=detail,
                fix=(
                    ""
                    if has_gemini
                    else (
                        "Set GEMINI_API_KEY (and optionally GEMINI_IMAGE_MODEL) "
                        "in capyslop.env."
                    )
                ),
            )
        )
        return results
    ext_url = _cfg_str("image_url")
    models_dir = _cfg_path("image_models_dir")
    sd_model = (models_dir / "sd_turbo.safetensors").is_file()
    taesd_model = (models_dir / "taesd.safetensors").is_file()
    sd_bin = _find_sd_server_bin()
    has_nix = shutil.which("nix") is not None
    local_ok = bool(ext_url) or (
        sd_model and taesd_model and (sd_bin is not None or has_nix)
    )
    if local_ok:
        source = ext_url or sd_bin or "nix shell stable-diffusion-cpp"
        results.append(
            CheckResult(
                category="image",
                name="backend",
                status=STATUS_PASS,
                required=False,
                detail=(
                    f"IMAGE_BACKEND={backend}, local SD ready "
                    f"({source}, models={models_dir})"
                ),
            )
        )
    elif backend == "auto" and has_gemini:
        chosen_model = gemini_model or "models/gemini-2.5-flash-image"
        results.append(
            CheckResult(
                category="image",
                name="backend",
                status=STATUS_PASS,
                required=False,
                detail=(
                    f"IMAGE_BACKEND=auto, local SD absent; routing ?draw via "
                    f"Gemini ({chosen_model})"
                ),
            )
        )
    else:
        sd_tag = "ok" if (sd_bin or has_nix) else "missing"
        turbo_tag = "ok" if sd_model else "missing"
        taesd_tag = "ok" if taesd_model else "missing"
        results.append(
            CheckResult(
                category="image",
                name="backend",
                status=STATUS_WARN,
                required=False,
                detail=(
                    f"IMAGE_BACKEND={backend}, sd-server={sd_tag}, "
                    f"sd_turbo={turbo_tag}, taesd={taesd_tag}"
                ),
                fix=(
                    "Run ./deploy/oracle/install.sh --with-sd, or set "
                    "IMAGE_BACKEND=gemini with GEMINI_API_KEY."
                ),
            )
        )
    return results


def _check_optional_tools() -> list[CheckResult]:
    results: list[CheckResult] = []
    tools = {
        name: shutil.which(name)
        for name in ("typst", "xelatex", "pdftoppm", "pdfinfo", "pdftotext")
    }
    present = [name for name, path in tools.items() if path is not None]
    missing = [name for name, path in tools.items() if path is None]
    results.append(
        CheckResult(
            category="math_search",
            name="optional_binaries",
            status=STATUS_PASS if not missing else STATUS_WARN,
            required=False,
            detail=(
                f"present: {', '.join(present) or 'none'}; "
                f"missing: {', '.join(missing) or 'none'}"
            ),
            fix=(
                ""
                if not missing
                else (
                    "Install typst and poppler-utils (or run "
                    "./deploy/oracle/install.sh --with-math)."
                )
            ),
        )
    )
    return results


def run_diagnostics() -> dict[str, object]:
    checks: list[CheckResult] = []
    checks.extend(_check_system())
    checks.extend(_check_discord_and_config())
    checks.extend(_check_python_and_native())
    checks.extend(_check_media())
    checks.extend(_check_llm())
    checks.extend(_check_voice())
    checks.extend(_check_image())
    checks.extend(_check_optional_tools())
    passed = sum(1 for item in checks if item.status == STATUS_PASS)
    warned = sum(1 for item in checks if item.status == STATUS_WARN)
    failed = sum(1 for item in checks if item.status == STATUS_FAIL)
    return {
        "summary": {
            "pass": passed,
            "warn": warned,
            "fail": failed,
            "ok": failed == 0,
        },
        "checks": [asdict(item) for item in checks],
    }


def _print_table(report: dict[str, object]) -> None:
    checks = report["checks"]
    if not isinstance(checks, list):
        return
    for raw in checks:
        if not isinstance(raw, dict):
            continue
        status = str(raw.get("status", ""))
        cat = str(raw.get("category", ""))
        name = str(raw.get("name", ""))
        detail = str(raw.get("detail", ""))
        fix = str(raw.get("fix", ""))
        print(f"[{status:4s}] {cat}.{name}: {detail}")
        if fix:
            print(f"       fix: {fix}")
    summary = report["summary"]
    if isinstance(summary, dict):
        print(
            f"\nSummary: {summary.get('pass', 0)} passed, "
            f"{summary.get('warn', 0)} warnings, {summary.get('fail', 0)} failed"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Preflight diagnostics for Capyslop (OCI ARM64 / x86_64 / NixOS)"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument(
        "--strict", action="store_true", help="Exit non-zero on warnings as well"
    )
    args = parser.parse_args(argv)
    report = run_diagnostics()
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_table(report)
    summary = report["summary"]
    if not isinstance(summary, dict):
        return 1
    fails = int(summary.get("fail", 0))
    warns = int(summary.get("warn", 0))
    if fails > 0:
        return 1
    if args.strict and warns > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
