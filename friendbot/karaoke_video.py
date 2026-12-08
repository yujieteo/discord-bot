from __future__ import annotations

import asyncio
import math
import tempfile
from collections.abc import Sequence
from pathlib import Path

from friendbot.karaoke_dsp import (
    BACKING_RATE,
    FFMPEG_BIN,
    F0Contour,
    LyricLine,
    line_pitch_guide,
)

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 24
RENDER_TIMEOUT = 120.0


def _fmt_ass_time(seconds: float) -> str:
    clamped = max(0.0, seconds)
    total_cs = round(clamped * 100.0)
    cs = total_cs % 100
    total_s = total_cs // 100
    secs = total_s % 60
    total_m = total_s // 60
    mins = total_m % 60
    hours = total_m // 60
    return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"


def _ass_escape(text: str) -> str:
    return (
        text.replace("\\", r"\\")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("\r", " ")
        .replace("\n", r"\N")
    )


def _ffmpeg_filter_path(path: Path) -> str:
    raw = str(path.resolve()).replace("\\", "/")
    return raw.replace(":", r"\:").replace("'", r"\'")


def build_karaoke_ass(
    title: str,
    lines: Sequence[LyricLine],
    duration_sec: float,
    *,
    singing_label: str = "Synced Karaoke · Original key (0 st)",
    f0: F0Contour | None = None,
    pitch_shift: int = 0,
    font_name: str = "DejaVu Sans",
) -> str:
    """Build an ASS subtitle script with smooth ``{\\kf}`` word-sweep karaoke tags."""
    header = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {VIDEO_WIDTH}",
            f"PlayResY: {VIDEO_HEIGHT}",
            "ScaledBorderAndShadow: yes",
            "WrapStyle: 2",
            "",
            "[V4+ Styles]",
            (
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
                "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
                "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                "Alignment, MarginL, MarginR, MarginV, Encoding"
            ),
            # Title banner (top-center)
            (
                f"Style: Title,{font_name},28,&H0066D1FF,&H0066D1FF,"
                "&H0012101A,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,8,48,48,34,1"
            ),
            # Subtitle badge (top-center under title)
            (
                f"Style: Sub,{font_name},20,&H00B5AFC4,&H00B5AFC4,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,0,0,1,1,0,8,48,48,70,1"
            ),
            # Lead-in countdown dots above main line
            (
                f"Style: Countdown,{font_name},26,&H003CB7F6,&H003CB7F6,"
                "&H0012101A,&H80000000,-1,0,0,0,100,100,6,0,1,1,0,5,60,60,130,1"
            ),
            # Transposed melody pitch guide above active lyric line
            (
                f"Style: Pitch,{font_name},24,&H00D4F5A8,&H00D4F5A8,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,1,0,1,2,0,8,60,60,185,1"
            ),
            # Primary active karaoke line (gold fill sweeping over soft cream)
            (
                f"Style: Karaoke,{font_name},54,&H0066D1FF,&H55E6EFF3,"
                "&H0012101A,&H90000000,-1,0,0,0,100,100,0,0,1,3,1,5,72,72,20,1"
            ),
            # Next-line preview (lower center)
            (
                f"Style: Next,{font_name},30,&H009A95AD,&H009A95AD,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,72,72,115,1"
            ),
            "",
            "[Events]",
            (
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
                "MarginV, Effect, Text"
            ),
        ]
    )

    events: list[str] = []
    end_all = _fmt_ass_time(max(0.5, duration_sec))
    events.append(
        f"Dialogue: 0,0:00:00.00,{end_all},Title,,0,0,0,,{_ass_escape(title[:76])}"
    )
    events.append(
        f"Dialogue: 0,0:00:00.00,{end_all},Sub,,0,0,0,,{_ass_escape(singing_label)}"
    )

    n = len(lines)
    if n > 0 and lines[0].start_sec > 0.6:
        intro_end = _fmt_ass_time(max(0.1, lines[0].start_sec - 0.35))
        events.append(
            f"Dialogue: 0,0:00:00.00,{intro_end},Next,,0,0,0,,"
            f"Up next: {_ass_escape(lines[0].text)}"
        )

    for idx, ln in enumerate(lines):
        prev_end = lines[idx - 1].end_sec if idx > 0 else 0.0
        next_start = lines[idx + 1].start_sec if idx + 1 < n else duration_sec

        # Anticipate line display by up to 0.40 s without colliding with prior line
        lead_in = min(0.40, max(0.0, ln.start_sec - prev_end))
        disp_start = max(0.0, ln.start_sec - lead_in)
        disp_end = min(
            max(ln.end_sec + 0.20, ln.start_sec + 0.30),
            max(ln.end_sec, next_start - 0.02) if idx + 1 < n else duration_sec,
        )

        # Countdown dots before vocal entry after an intro or break >= 2.0 s
        gap = ln.start_sec - prev_end
        if gap >= 2.0:
            for step in range(4):
                dot_s = ln.start_sec - 2.0 + step * 0.5
                dot_e = dot_s + 0.5
                if dot_s >= 0.0 and dot_e > dot_s:
                    lit = "● " * (step + 1) + "○ " * (3 - step)
                    events.append(
                        f"Dialogue: 1,{_fmt_ass_time(dot_s)},{_fmt_ass_time(dot_e)},"
                        f"Countdown,,0,0,0,,{lit.strip()}"
                    )

        # Build progressive {\kf<cs>} word-sweep markup
        parts: list[str] = []
        cursor = disp_start
        words = ln.words
        if words:
            for w_idx, w in enumerate(words):
                pre_gap = max(0.0, w.start_sec - cursor)
                pre_cs = round(pre_gap * 100.0)
                if pre_cs > 0:
                    parts.append(f"{{\\k{pre_cs}}}")
                dur_cs = max(4, round(max(0.04, w.end_sec - w.start_sec) * 100.0))
                suffix = " " if w_idx + 1 < len(words) else ""
                parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(w.text)}{suffix}")
                cursor = max(cursor, w.end_sec)
        else:
            pre_cs = round(max(0.0, ln.start_sec - disp_start) * 100.0)
            if pre_cs > 0:
                parts.append(f"{{\\k{pre_cs}}}")
            dur_cs = max(10, round(max(0.1, ln.end_sec - ln.start_sec) * 100.0))
            parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(ln.text)}")

        events.append(
            f"Dialogue: 2,{_fmt_ass_time(disp_start)},{_fmt_ass_time(disp_end)},"
            f"Karaoke,,0,0,0,,{''.join(parts)}"
        )

        # Render transposed melody pitch guide above the active lyric line
        if f0 is not None and f0.hz:
            guide = line_pitch_guide(
                f0, ln.start_sec, ln.end_sec, pitch_shift=pitch_shift
            )
            if guide:
                t_s = _fmt_ass_time(disp_start)
                t_e = _fmt_ass_time(disp_end)
                events.append(
                    f"Dialogue: 1,{t_s},{t_e},Pitch,,0,0,0,,{_ass_escape(guide)}"
                )

        # Show upcoming line below while this line plays
        if idx + 1 < n:
            nxt_text = _ass_escape(lines[idx + 1].text)
            events.append(
                f"Dialogue: 1,{_fmt_ass_time(disp_start)},{_fmt_ass_time(disp_end)},"
                f"Next,,0,0,0,,{nxt_text}"
            )

    return header + "\n" + "\n".join(events) + "\n"


async def render_karaoke_mp4(
    pcm48_stereo: bytes,
    title: str,
    lines: Sequence[LyricLine],
    *,
    singing_label: str = "Synced Karaoke · Original key (0 st)",
    f0: F0Contour | None = None,
    pitch_shift: int = 0,
    ffmpeg: str | None = None,
) -> bytes:
    """Render an inline-playable H.264/AAC MP4 with ``{\\kf}`` karaoke lyrics."""
    binary = ffmpeg or FFMPEG_BIN
    duration_sec = max(0.5, len(pcm48_stereo) / float(BACKING_RATE * 4))
    ass_text = build_karaoke_ass(
        title,
        lines,
        duration_sec,
        singing_label=singing_label,
        f0=f0,
        pitch_shift=pitch_shift,
    )
    with tempfile.TemporaryDirectory(prefix="capyslop-kar-mp4-") as td:
        tmp_dir = Path(td)
        pcm_path = tmp_dir / "mix.pcm"
        ass_path = tmp_dir / "lyrics.ass"
        mp4_path = tmp_dir / "karaoke.mp4"
        pcm_path.write_bytes(pcm48_stereo)
        ass_path.write_text(ass_text, encoding="utf-8")

        dur_str = f"{math.ceil(duration_sec * 10.0) / 10.0:.2f}"
        vf = f"ass=filename='{_ffmpeg_filter_path(ass_path)}'"
        proc = await asyncio.create_subprocess_exec(
            binary,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x12101a:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:r={VIDEO_FPS}:d={dur_str}",
            "-f",
            "s16le",
            "-ar",
            str(BACKING_RATE),
            "-ac",
            "2",
            "-i",
            str(pcm_path),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "24",
            "-tune",
            "stillimage",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
            "-shortest",
            str(mp4_path),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            _, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=RENDER_TIMEOUT
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            msg = "Karaoke MP4 rendering timed out."
            raise RuntimeError(msg) from exc
        if proc.returncode != 0 or not mp4_path.exists():
            detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
            reason = detail[-1] if detail else proc.returncode
            msg = f"Karaoke MP4 render failed: {reason}"
            raise RuntimeError(msg)
        return mp4_path.read_bytes()
