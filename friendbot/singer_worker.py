from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import shlex
import signal
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from friendbot import kokoro, kokoro_audio, voice_filters
from friendbot.midi_score import ScoreSegment
from friendbot.speech import Clip

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOULX_HOME = Path.home() / ".local/share/discord-bot/soulx-singer"
SYNTH_TIMEOUT = float(os.environ.get("SOULX_TIMEOUT", "180"))
PREP_TIMEOUT = float(os.environ.get("SOULX_PREP_TIMEOUT", "420"))
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class SoulXPreprocessResult:
    """Outputs of sequential Mel-Band RoFormer + RMVPE + ROSVOT preprocessing."""

    backend: str
    instrumental_path: Path
    vocal_path: Path
    duration_sec: float
    f0_hop_sec: float
    f0_hz: tuple[float, ...]
    rosvot_notes: tuple[tuple[float, float, int], ...]
    elapsed_sec: float = 0.0
    peak_rss_mb: float = 0.0


def _soulx_env_enabled() -> bool:
    raw = os.environ.get("SOULX_ENABLED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _soulx_home() -> Path:
    return Path(os.environ.get("SOULX_HOME", str(DEFAULT_SOULX_HOME))).expanduser()


def _default_worker_command() -> list[str]:
    custom = os.environ.get("SOULX_COMMAND", "").strip()
    if custom:
        return shlex.split(custom)
    # Invoke the venv Python directly so systemd units with minimal PATH
    # (without bash or /usr/bin/env) can always launch the worker cleanly.
    py_bin = _soulx_home() / ".venv/bin/python"
    worker_py = ROOT / "singer/worker.py"
    if py_bin.is_file() and worker_py.is_file():
        return [str(py_bin), str(worker_py)]
    return [str(ROOT / "singer/run.sh")]


def _default_worker_env() -> dict[str, str]:
    home = _soulx_home()
    env = dict(os.environ)
    env.setdefault("SOULX_HOME", str(home))
    env.setdefault("SOULX_REPO", str(home / "repo"))
    env.setdefault("NLTK_DATA", str(home / "nltk_data"))
    env.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-bundle.crt")
    return env


def _default_assets_present() -> bool:
    home = _soulx_home()
    py_bin = home / ".venv/bin/python"
    model_pt = home / "repo/pretrained_models/SoulX-Singer/model.pt"
    worker_py = ROOT / "singer/worker.py"
    return worker_py.is_file() and py_bin.is_file() and model_pt.is_file()


class SoulXSingerClient:
    """Persistent async JSON-lines (or optional HTTP) client for SoulX-Singer."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        worker_url: str | None = None,
        worker_token: str | None = None,
        encoder: str | None = None,
        synth_timeout: float = SYNTH_TIMEOUT,
        prep_timeout: float = PREP_TIMEOUT,
    ) -> None:
        self._explicit_command = list(command) if command is not None else None
        self.command = (
            list(command) if command is not None else _default_worker_command()
        )
        self.worker_url = (
            worker_url
            if worker_url is not None
            else os.environ.get("SOULX_WORKER_URL", "").strip().rstrip("/")
        )
        self.worker_token = (
            worker_token
            if worker_token is not None
            else os.environ.get("SOULX_WORKER_TOKEN", "").strip()
        )
        self.encoder = encoder or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
        self.synth_timeout = synth_timeout
        self.prep_timeout = prep_timeout

        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._req_id = 0
        self._ready_info: dict[str, Any] = {}

    def available(self) -> bool:
        if not _soulx_env_enabled():
            return False
        if self.worker_url:
            return True
        if self._explicit_command is not None:
            return True
        if os.environ.get("SOULX_COMMAND", "").strip():
            return True
        return _default_assets_present()

    @property
    def ready_info(self) -> dict[str, Any]:
        return dict(self._ready_info)

    async def start(self) -> None:
        if self.worker_url:
            return
        async with self._lock:
            await self._ensure_process()

    async def _ensure_process(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        await self._terminate_process()
        proc = await asyncio.create_subprocess_exec(
            *self.command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_default_worker_env(),
            limit=MAX_RESPONSE_BYTES,
            start_new_session=True,
        )
        if proc.stdout is None or proc.stdin is None:
            await self._kill_proc(proc)
            msg = "SoulX-Singer worker failed to open stdio pipes"
            raise RuntimeError(msg)
        try:
            raw = await asyncio.wait_for(proc.stdout.readline(), timeout=60.0)
        except TimeoutError as exc:
            await self._kill_proc(proc)
            msg = "SoulX-Singer worker timed out on startup"
            raise RuntimeError(msg) from exc
        if not raw:
            err = ""
            if proc.stderr is not None:
                with contextlib.suppress(Exception):
                    err = (
                        (await asyncio.wait_for(proc.stderr.read(), timeout=2.0))
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
            await self._kill_proc(proc)
            msg = f"SoulX-Singer worker exited during startup: {err or proc.returncode}"
            raise RuntimeError(msg)
        try:
            info = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            await self._kill_proc(proc)
            msg = f"Invalid SoulX-Singer startup banner: {raw[:200]!r}"
            raise RuntimeError(msg) from exc
        if not isinstance(info, dict) or not info.get("ready"):
            await self._kill_proc(proc)
            msg = f"Unexpected SoulX-Singer startup payload: {info!r}"
            raise RuntimeError(msg)
        self._proc = proc
        self._ready_info = info
        log.info(
            "SoulX-Singer worker started: device=%s n_steps=%s",
            info.get("device"),
            info.get("n_steps"),
        )
        return proc

    @staticmethod
    async def _kill_proc(proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGTERM)
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=3.0)

    async def _terminate_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            await self._kill_proc(proc)

    async def close(self) -> None:
        async with self._lock:
            await self._terminate_process()

    async def _rpc_http(
        self, payload: dict[str, Any], *, timeout: float
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.worker_token:
            headers["Authorization"] = f"Bearer {self.worker_token}"
        action = str(payload.get("action") or "rpc")
        url = f"{self.worker_url}/{action}"
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        async with (
            aiohttp.ClientSession(timeout=client_timeout) as session,
            session.post(url, json=payload, headers=headers) as resp,
        ):
            data = await resp.json()
            if resp.status >= 400 or not isinstance(data, dict) or not data.get("ok"):
                err = data.get("error") if isinstance(data, dict) else resp.status
                msg = f"SoulX HTTP worker error ({action}): {err}"
                raise RuntimeError(msg)
            return data

    async def _rpc(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        if self.worker_url:
            return await self._rpc_http(payload, timeout=timeout)
        async with self._lock:
            proc = await self._ensure_process()
            assert proc.stdin is not None and proc.stdout is not None
            self._req_id += 1
            req = dict(payload)
            req["id"] = self._req_id
            line = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
            try:
                proc.stdin.write(line)
                await proc.stdin.drain()
                raw = await asyncio.wait_for(proc.stdout.readline(), timeout=timeout)
            except TimeoutError as exc:
                await self._terminate_process()
                msg = (
                    f"SoulX-Singer worker timed out after {timeout:.0f}s "
                    f"on action={payload.get('action')!r}"
                )
                raise RuntimeError(msg) from exc
            except Exception:
                await self._terminate_process()
                raise
            if not raw:
                await self._terminate_process()
                msg = "SoulX-Singer worker closed stdout unexpectedly"
                raise RuntimeError(msg)
            resp = json.loads(raw.decode("utf-8"))
            if not isinstance(resp, dict) or not resp.get("ok"):
                err = resp.get("error") if isinstance(resp, dict) else repr(resp)
                msg = f"SoulX-Singer worker error: {err}"
                raise RuntimeError(msg)
            return resp

    async def ping(self) -> dict[str, Any]:
        return await self._rpc({"action": "ping"}, timeout=15.0)

    async def synthesize_score_wav(
        self,
        segments: Sequence[ScoreSegment | dict[str, Any]],
        *,
        voice: str = "en",
        control: str = "score",
        auto_shift: bool = False,
        pitch_shift: int = 0,
        octave_lock: bool = False,
        n_steps: int | None = None,
        cfg: float = 3.0,
    ) -> tuple[bytes, dict[str, Any]]:
        if not segments:
            msg = "No score segments to synthesize"
            raise ValueError(msg)
        serialized: list[dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            if isinstance(seg, ScoreSegment):
                meta = seg.to_soulx_metadata()
                meta["index"] = idx
                serialized.append(meta)
            else:
                meta = dict(seg)
                meta.setdefault("index", idx)
                serialized.append(meta)

        req: dict[str, Any] = {
            "action": "synthesize_score",
            "segments": serialized,
            "voice": voice,
            "control": control,
            "auto_shift": auto_shift,
            "pitch_shift": pitch_shift,
            "octave_lock": octave_lock,
            "cfg": cfg,
        }
        if n_steps is not None:
            req["n_steps"] = n_steps

        resp = await self._rpc(req, timeout=self.synth_timeout)
        wav_b64 = str(resp.get("wav_base64") or "")
        if not wav_b64:
            msg = "SoulX-Singer worker returned empty audio"
            raise RuntimeError(msg)
        wav_bytes = base64.b64decode(wav_b64, validate=True)
        meta_out = {k: v for k, v in resp.items() if k != "wav_base64"}
        return wav_bytes, meta_out

    async def synthesize_score_pcm(
        self,
        segments: Sequence[ScoreSegment | dict[str, Any]],
        *,
        voice: str = "en",
        control: str = "score",
        auto_shift: bool = False,
        pitch_shift: int = 0,
        octave_lock: bool = False,
        filter_name: str = "",
        n_steps: int | None = None,
    ) -> bytes:
        wav, _meta = await self.synthesize_score_wav(
            segments,
            voice=voice,
            control=control,
            auto_shift=auto_shift,
            pitch_shift=pitch_shift,
            octave_lock=octave_lock,
            n_steps=n_steps,
        )
        if filter_name:
            wav = await voice_filters.apply_filter_wav(wav, filter_name, self.encoder)
        return await asyncio.to_thread(kokoro_audio.to_voice_pcm, wav)

    async def synthesize_score_ogg(
        self,
        segments: Sequence[ScoreSegment | dict[str, Any]],
        *,
        voice: str = "en",
        control: str = "score",
        auto_shift: bool = False,
        pitch_shift: int = 0,
        octave_lock: bool = False,
        filter_name: str = "",
        n_steps: int | None = None,
    ) -> Clip:
        wav, _meta = await self.synthesize_score_wav(
            segments,
            voice=voice,
            control=control,
            auto_shift=auto_shift,
            pitch_shift=pitch_shift,
            octave_lock=octave_lock,
            n_steps=n_steps,
        )
        if filter_name:
            wav = await voice_filters.apply_filter_wav(wav, filter_name, self.encoder)
        return await kokoro.encode(
            wav, self.encoder, application="audio", bitrate="64k"
        )

    async def preprocess_karaoke(
        self,
        audio_path: Path,
        out_dir: Path,
        *,
        language: str = "English",
        transcribe_notes: bool = True,
        use_dereverb: bool = True,
    ) -> SoulXPreprocessResult:
        req: dict[str, Any] = {
            "action": "preprocess_karaoke",
            "audio_path": str(audio_path),
            "out_dir": str(out_dir),
            "language": language,
            "transcribe_notes": transcribe_notes,
            "use_dereverb": use_dereverb,
        }
        resp = await self._rpc(req, timeout=self.prep_timeout)
        raw_notes = resp.get("rosvot_notes") or []
        notes: list[tuple[float, float, int]] = []
        for item in raw_notes:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                notes.append((float(item[0]), float(item[1]), int(item[2])))
        f0_raw = resp.get("f0_hz") or []
        return SoulXPreprocessResult(
            backend=str(resp.get("backend") or "soulx-roformer+rmvpe"),
            instrumental_path=Path(str(resp["instrumental_path"])),
            vocal_path=Path(str(resp["vocal_path"])),
            duration_sec=float(resp.get("duration_sec") or 0.0),
            f0_hop_sec=float(resp.get("f0_hop_sec") or 0.02),
            f0_hz=tuple(float(v) for v in f0_raw),
            rosvot_notes=tuple(notes),
            elapsed_sec=float(resp.get("elapsed_sec") or 0.0),
            peak_rss_mb=float(resp.get("peak_rss_mb") or 0.0),
        )
