from __future__ import annotations

import contextlib
import io
import os
import subprocess
import threading
from collections.abc import Buffer
from typing import override

import discord
from discord.oggparse import OggStream

from friendbot.music_models import MUSIC_AUDIO_FILTER, Track


def _ffmpeg_before_args(track: Track, *, seek_seconds: float = 0.0) -> list[str]:
    before: list[str] = []
    if track.stream_url.startswith(("http://", "https://")):
        before.extend(
            [
                "-reconnect",
                "1",
                "-reconnect_streamed",
                "1",
                "-reconnect_on_network_error",
                "1",
                "-reconnect_on_http_error",
                "4xx,5xx",
                "-reconnect_delay_max",
                "5",
                "-rw_timeout",
                "15000000",
            ]
        )
    before.extend(
        [
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
        ]
    )
    if seek_seconds >= 1.0:
        before.extend(["-ss", f"{seek_seconds:.2f}"])
    if track.http_headers:
        header_blob = "".join(f"{k}: {v}\r\n" for k, v in track.http_headers.items())
        before.extend(["-headers", header_blob])
    return before


class _BoundedStderr(io.RawIOBase):
    """Thread-safe bounded stderr sink for discord.py FFmpegAudio._pipe_reader."""

    def __init__(self, max_bytes: int = 2048) -> None:
        self._max = max_bytes
        self._buf = bytearray()
        self._lock = threading.Lock()

    @override
    def writable(self) -> bool:
        return True

    @override
    def write(self, b: Buffer) -> int:
        raw = bytes(b)
        if not raw:
            return 0
        with self._lock:
            self._buf.extend(raw)
            if len(self._buf) > self._max:
                del self._buf[: len(self._buf) - self._max]
        return len(raw)

    def tail(self) -> str:
        with self._lock:
            text = self._buf.decode("utf-8", "replace").strip()
        if not text:
            return ""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return " | ".join(lines[-3:])[:300]


class OpusCopyAudioSource(discord.FFmpegAudio):
    """Zero-transcode FFmpeg demuxer copying raw 20 ms Opus packets via Ogg."""

    def __init__(
        self,
        stream_url: str,
        *,
        executable: str = "ffmpeg",
        before_args: list[str] | None = None,
    ) -> None:
        self._stderr_sink = _BoundedStderr()
        self.last_returncode: int | None = None
        args: list[str] = list(before_args or [])
        args.extend(
            [
                "-i",
                stream_url,
                "-vn",
                "-map_metadata",
                "-1",
                "-c:a",
                "copy",
                "-f",
                "ogg",
                "-loglevel",
                "warning",
                "pipe:1",
            ]
        )
        super().__init__(
            stream_url,
            executable=executable,
            args=args,
            stdin=subprocess.DEVNULL,
            stderr=self._stderr_sink,
        )
        self._packet_iter = OggStream(self._stdout).iter_packets()

    @property
    def stderr_tail(self) -> str:
        return self._stderr_sink.tail()

    @override
    def read(self) -> bytes:
        while True:
            try:
                pkt = next(self._packet_iter, b"")
            except (OSError, RuntimeError, ValueError, discord.ClientException):
                self._check_process_returncode()
                return b""
            if not pkt:
                self._check_process_returncode()
                return b""
            if pkt.startswith((b"OpusHead", b"OpusTags")):
                continue
            return pkt

    @override
    def is_opus(self) -> bool:
        return True

    @override
    def cleanup(self) -> None:
        proc = getattr(self, "_process", None)
        rc = getattr(proc, "returncode", None)
        if isinstance(rc, int):
            self.last_returncode = rc
        stdout = getattr(self, "_stdout", None)
        stderr = getattr(self, "_stderr", None)
        super().cleanup()
        for pipe in (stdout, stderr):
            if pipe is not None and not isinstance(pipe, int):
                with contextlib.suppress(Exception):
                    pipe.close()


def build_ffmpeg_source(
    track: Track,
    *,
    ffmpeg: str | None = None,
    normalize: bool = True,
    seek_seconds: float = 0.0,
    allow_opus_copy: bool = True,
) -> discord.FFmpegAudio:
    before = _ffmpeg_before_args(track, seek_seconds=seek_seconds)
    exe = ffmpeg or os.environ.get("KOKORO_FFMPEG", "ffmpeg")
    if normalize and allow_opus_copy and track.can_opus_passthrough:
        return OpusCopyAudioSource(
            track.stream_url,
            executable=exe,
            before_args=before,
        )
    before_str = " ".join(
        f'"{part}"' if (" " in part or "\r" in part) else part for part in before
    )
    if normalize and track.sample_rate != 48000:
        opts = f"-vn -af {MUSIC_AUDIO_FILTER}"
    else:
        opts = "-vn"
    return discord.FFmpegPCMAudio(
        track.stream_url,
        executable=exe,
        before_options=before_str,
        options=opts,
    )
