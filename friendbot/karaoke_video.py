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
    WordTiming,
    extract_line_pitch_segments,
)
from friendbot.speculate import communicate_cancel_safe

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 24
RENDER_TIMEOUT = 120.0

LANE_X = 160
LANE_Y = 130
LANE_W = 960
LANE_H = 140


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


def _ass_rect(w: int, h: int) -> str:
    return f"m 0 0 l {max(1, w)} 0 {max(1, w)} {max(1, h)} 0 {max(1, h)}"


def _build_ass_header(font_name: str) -> str:
    return "\n".join(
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
            (
                f"Style: Title,{font_name},28,&H0066D1FF,&H0066D1FF,"
                "&H0012101A,&H80000000,-1,0,0,0,100,100,0,0,1,2,0,8,48,48,28,1"
            ),
            (
                f"Style: Sub,{font_name},20,&H00B5AFC4,&H00B5AFC4,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,0,0,1,1,0,8,48,48,66,1"
            ),
            (
                f"Style: LaneLabel,{font_name},16,&H008D86A6,&H008D86A6,"
                "&H0012101A,&H00000000,0,0,0,0,100,100,0,0,1,0,0,6,0,0,0,1"
            ),
            (
                f"Style: PitchDraw,{font_name},16,&H00FFFFFF,&H00FFFFFF,"
                "&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1"
            ),
            (
                f"Style: Countdown,{font_name},26,&H003CB7F6,&H003CB7F6,"
                "&H0012101A,&H80000000,-1,0,0,0,100,100,6,0,1,1,0,8,60,60,295,1"
            ),
            (
                f"Style: Karaoke,{font_name},52,&H0066D1FF,&H55E6EFF3,"
                "&H0012101A,&H90000000,-1,0,0,0,100,100,0,0,1,3,1,2,72,72,225,1"
            ),
            (
                f"Style: Romaji,{font_name},30,&H00A8F5B4,&H66D6D1E8,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,72,72,165,1"
            ),
            (
                f"Style: Next,{font_name},28,&H009A95AD,&H009A95AD,"
                "&H0012101A,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,72,72,92,1"
            ),
            "",
            "[Events]",
            (
                "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
                "MarginV, Effect, Text"
            ),
        ]
    )


def _pitch_lane_backdrop_events(end_all: str) -> list[str]:
    events = [
        f"Dialogue: 0,0:00:00.00,{end_all},PitchDraw,,0,0,0,,"
        f"{{\\an7\\pos({LANE_X},{LANE_Y})\\1c&H241E34&\\1a&H38&\\p1}}"
        f"{_ass_rect(LANE_W, LANE_H)}"
    ]
    for label, frac in (("High", 0.20), ("Mid", 0.50), ("Low", 0.80)):
        gy = LANE_Y + round(LANE_H * frac)
        events.append(
            f"Dialogue: 1,0:00:00.00,{end_all},PitchDraw,,0,0,0,,"
            f"{{\\an7\\pos({LANE_X},{gy})\\1c&H484062&\\1a&H70&\\p1}}"
            f"{_ass_rect(LANE_W, 1)}"
        )
        events.append(
            f"Dialogue: 1,0:00:00.00,{end_all},LaneLabel,,0,0,0,,"
            f"{{\\an6\\pos({LANE_X - 12},{gy})}}{label}"
        )
    return events


def _countdown_events(line_start_sec: float, prev_end_sec: float) -> list[str]:
    if line_start_sec - prev_end_sec < 2.0:
        return []
    events: list[str] = []
    for step in range(4):
        dot_s = line_start_sec - 2.0 + step * 0.5
        dot_e = dot_s + 0.5
        if dot_s >= 0.0 and dot_e > dot_s:
            lit = "● " * (step + 1) + "○ " * (3 - step)
            events.append(
                f"Dialogue: 1,{_fmt_ass_time(dot_s)},{_fmt_ass_time(dot_e)},"
                f"Countdown,,0,0,0,,{lit.strip()}"
            )
    return events


def _build_kf_sweep_markup(
    disp_start: float,
    line_start: float,
    line_end: float,
    fallback_text: str,
    words: Sequence[WordTiming],
    *,
    use_romaji: bool = False,
) -> str:
    parts: list[str] = []
    use_words = bool(words) and (not use_romaji or any(w.romaji for w in words))
    if use_words:
        cursor = disp_start
        for w_idx, w in enumerate(words):
            pre_cs = round(max(0.0, w.start_sec - cursor) * 100.0)
            if pre_cs > 0:
                parts.append(f"{{\\k{pre_cs}}}")
            dur_cs = max(4, round(max(0.04, w.end_sec - w.start_sec) * 100.0))
            tok_text = (w.romaji or w.text) if use_romaji else w.text
            suffix = " " if w_idx + 1 < len(words) else ""
            parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(tok_text)}{suffix}")
            cursor = max(cursor, w.end_sec)
        return "".join(parts)

    pre_cs = round(max(0.0, line_start - disp_start) * 100.0)
    if pre_cs > 0:
        parts.append(f"{{\\k{pre_cs}}}")
    dur_cs = max(10, round(max(0.1, line_end - line_start) * 100.0))
    parts.append(f"{{\\kf{dur_cs}}}{_ass_escape(fallback_text)}")
    return "".join(parts)


def _line_pitch_events(
    f0: F0Contour,
    ln: LyricLine,
    pitch_shift: int,
    t_disp_s: str,
    t_disp_e: str,
) -> list[str]:
    events: list[str] = []
    segs = extract_line_pitch_segments(
        f0, ln.start_sec, ln.end_sec, pitch_shift=pitch_shift
    )
    for rel_s, rel_e, norm_h in segs:
        bx = LANE_X + round(rel_s * LANE_W)
        bw = max(10, round((rel_e - rel_s) * LANE_W) - 4)
        by = LANE_Y + LANE_H - 18 - round(norm_h * (LANE_H - 30))
        events.append(
            f"Dialogue: 2,{t_disp_s},{t_disp_e},PitchDraw,,0,0,0,,"
            f"{{\\an7\\pos({bx},{by})\\1c&HA8F5B4&\\1a&H18&\\p1}}"
            f"{_ass_rect(bw, 12)}"
        )
    play_s = _fmt_ass_time(ln.start_sec)
    play_e = _fmt_ass_time(max(ln.start_sec + 0.1, ln.end_sec))
    events.append(
        f"Dialogue: 4,{play_s},{play_e},PitchDraw,,0,0,0,,"
        f"{{\\an7\\move({LANE_X},{LANE_Y},{LANE_X + LANE_W - 4},{LANE_Y})"
        f"\\1c&H66D1FF&\\1a&H10&\\p1}}"
        f"{_ass_rect(4, LANE_H)}"
    )
    return events


def _line_events(
    lines: Sequence[LyricLine],
    idx: int,
    duration_sec: float,
    f0: F0Contour | None,
    pitch_shift: int,
) -> list[str]:
    ln = lines[idx]
    n = len(lines)
    prev_end = lines[idx - 1].end_sec if idx > 0 else 0.0
    next_start = lines[idx + 1].start_sec if idx + 1 < n else duration_sec

    lead_in = min(0.40, max(0.0, ln.start_sec - prev_end))
    disp_start = max(0.0, ln.start_sec - lead_in)
    disp_end = min(
        max(ln.end_sec + 0.20, ln.start_sec + 0.30),
        max(ln.end_sec, next_start - 0.02) if idx + 1 < n else duration_sec,
    )
    t_disp_s = _fmt_ass_time(disp_start)
    t_disp_e = _fmt_ass_time(disp_end)

    events = _countdown_events(ln.start_sec, prev_end)
    primary_markup = _build_kf_sweep_markup(
        disp_start, ln.start_sec, ln.end_sec, ln.text, ln.words
    )
    events.append(f"Dialogue: 3,{t_disp_s},{t_disp_e},Karaoke,,0,0,0,,{primary_markup}")
    if ln.romaji and ln.romaji.casefold() != ln.text.casefold():
        romaji_markup = _build_kf_sweep_markup(
            disp_start, ln.start_sec, ln.end_sec, ln.romaji, ln.words, use_romaji=True
        )
        events.append(
            f"Dialogue: 3,{t_disp_s},{t_disp_e},Romaji,,0,0,0,,{romaji_markup}"
        )
    if f0 is not None and f0.hz:
        events.extend(_line_pitch_events(f0, ln, pitch_shift, t_disp_s, t_disp_e))
    if idx + 1 < n:
        nxt_text = _ass_escape(lines[idx + 1].text)
        events.append(f"Dialogue: 1,{t_disp_s},{t_disp_e},Next,,0,0,0,,{nxt_text}")
    return events


def build_karaoke_ass(
    title: str,
    lines: Sequence[LyricLine],
    duration_sec: float,
    *,
    singing_label: str = "Synced Karaoke · Original pitch",
    f0: F0Contour | None = None,
    pitch_shift: int = 0,
    font_name: str = "DejaVu Sans",
) -> str:
    """Build an ASS subtitle script with {\\kf} word sweeps and KTV pitch lane."""
    header = _build_ass_header(font_name)
    end_all = _fmt_ass_time(max(0.5, duration_sec))
    events = [
        f"Dialogue: 0,0:00:00.00,{end_all},Title,,0,0,0,,{_ass_escape(title[:76])}",
        f"Dialogue: 0,0:00:00.00,{end_all},Sub,,0,0,0,,{_ass_escape(singing_label)}",
    ]
    if f0 is not None and f0.hz:
        events.extend(_pitch_lane_backdrop_events(end_all))
    if lines and lines[0].start_sec > 0.6:
        intro_end = _fmt_ass_time(max(0.1, lines[0].start_sec - 0.35))
        events.append(
            f"Dialogue: 0,0:00:00.00,{intro_end},Next,,0,0,0,,"
            f"Up next: {_ass_escape(lines[0].text)}"
        )
    for idx in range(len(lines)):
        events.extend(_line_events(lines, idx, duration_sec, f0, pitch_shift))
    return header + "\n" + "\n".join(events) + "\n"


def _build_ffmpeg_mp4_args(
    binary: str,
    pcm_path: Path,
    ass_path: Path,
    mp4_path: Path,
    dur_str: str,
) -> list[str]:
    vf = f"ass=filename='{_ffmpeg_filter_path(ass_path)}'"
    return [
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
    ]


async def render_karaoke_mp4(
    pcm48_stereo: bytes,
    title: str,
    lines: Sequence[LyricLine],
    *,
    singing_label: str = "Synced Karaoke · Original pitch",
    f0: F0Contour | None = None,
    pitch_shift: int = 0,
    ffmpeg: str | None = None,
) -> bytes:
    """Render an inline-playable H.264/AAC MP4 with {\\kf} lyrics and KTV pitch lane."""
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
        cmd = _build_ffmpeg_mp4_args(binary, pcm_path, ass_path, mp4_path, dur_str)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, stderr = await communicate_cancel_safe(proc, timeout_s=RENDER_TIMEOUT)
        except TimeoutError as exc:
            msg = "Karaoke MP4 rendering timed out."
            raise RuntimeError(msg) from exc
        if proc.returncode != 0 or not mp4_path.exists():
            detail = stderr.decode("utf-8", errors="replace").strip().splitlines()
            reason = detail[-1] if detail else proc.returncode
            msg = f"Karaoke MP4 render failed: {reason}"
            raise RuntimeError(msg)
        return mp4_path.read_bytes()
