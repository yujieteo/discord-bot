from __future__ import annotations

import contextlib
import re
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from friendbot import autotune

NOTE_TYPE_REST = 1
NOTE_TYPE_ATTACK = 2
NOTE_TYPE_SLUR = 3

DEFAULT_BPM = 120.0
MIN_NOTE_DUR_SEC = 0.05
REST_GAP_THRESHOLD_SEC = 0.12
PAD_REST_SEC = 0.16

_BPM_RE = re.compile(r"^(?:bpm=|@)(\d+(?:\.\d+)?)$", re.IGNORECASE)
_REST_RE = re.compile(r"^(?:R|<SP>|_)(?:/(\d+(?:\.\d+)?))?$", re.IGNORECASE)
_SLUR_TOKEN_RE = re.compile(
    r"^([A-Ga-g][#b]?[2-6](?:-[A-Ga-g][#b]?[2-6])*)(?:/(\d+(?:\.\d+)?))?:(.+)$"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CANTONESE_MARKERS = frozenset("咗喺唔冇嘅啲畀嘢嗰睇嚟係啩咁佢乜咩諗揀搵嗌靚瞓黐")


@dataclass(frozen=True)
class ScoreNote:
    """Canonical note-level IR aligned with SoulX-Singer metadata JSON."""

    text: str
    pitch: int
    duration_sec: float
    note_type: int = NOTE_TYPE_ATTACK
    start_sec: float = 0.0

    @property
    def end_sec(self) -> float:
        return self.start_sec + self.duration_sec

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "pitch": self.pitch,
            "duration_sec": round(self.duration_sec, 4),
            "note_type": self.note_type,
            "start_sec": round(self.start_sec, 4),
        }


@dataclass(frozen=True)
class ScoreSegment:
    """One contiguous singing segment ready for SoulX-Singer inference."""

    index: str
    language: str
    start_ms: int
    end_ms: int
    notes: tuple[ScoreNote, ...]
    f0_hz: tuple[float, ...] = ()

    @property
    def duration_sec(self) -> float:
        return sum(n.duration_sec for n in self.notes)

    @property
    def lyrics_text(self) -> str:
        parts: list[str] = []
        for n in self.notes:
            if n.note_type == NOTE_TYPE_ATTACK and n.text and n.text != "<SP>":
                parts.append(n.text)
        return " ".join(parts)

    def to_soulx_metadata(
        self,
        *,
        phoneme_fn: Callable[[Sequence[str], str], Sequence[str]] | None = None,
        hop_sec: float = 0.02,
    ) -> dict[str, object]:
        texts = [n.text for n in self.notes]
        durs = [f"{max(MIN_NOTE_DUR_SEC, n.duration_sec):.3f}" for n in self.notes]
        pitches = [str(n.pitch) for n in self.notes]
        types = [str(n.note_type) for n in self.notes]
        if phoneme_fn is not None:
            phones = list(phoneme_fn(texts, self.language))
        else:
            phones = texts
        if self.f0_hz:
            f0_list = [f"{v:.1f}" for v in self.f0_hz]
        else:
            # Synthesize step-wise reference F0 from MIDI pitches at 50 Hz (20 ms hop)
            f0_vals: list[float] = []
            for n in self.notes:
                n_frames = max(1, round(n.duration_sec / hop_sec))
                hz = (
                    autotune.midi_to_hz(float(n.pitch))
                    if n.pitch > 0 and n.note_type != NOTE_TYPE_REST
                    else 0.0
                )
                f0_vals.extend([hz] * n_frames)
            f0_list = [f"{v:.1f}" for v in f0_vals]
        return {
            "index": self.index,
            "language": self.language,
            "time": [self.start_ms, self.end_ms],
            "duration": " ".join(durs),
            "text": " ".join(texts),
            "phoneme": " ".join(phones),
            "note_pitch": " ".join(pitches),
            "note_type": " ".join(types),
            "f0": " ".join(f0_list),
        }


def detect_score_language(text: str, explicit: str = "") -> str:
    low = explicit.strip().casefold()
    if low in ("en", "english"):
        return "English"
    if low in ("zh", "mandarin", "chinese", "cmn"):
        return "Mandarin"
    if low in ("yue", "cantonese", "hk"):
        return "Cantonese"
    if any(ch in _CANTONESE_MARKERS for ch in text):
        return "Cantonese"
    if _CJK_RE.search(text):
        return "Mandarin"
    return "English"


def compute_octave_shift(
    target_pitches: Sequence[int],
    prompt_median_midi: float,
    *,
    min_midi: int = 43,
    max_midi: int = 84,
) -> int:
    """Compute integer-octave shift (-24, -12, 0, +12, +24) for harmonic key lock.

    Guarantees 0-semitone key drift against a backing track while placing notes
    comfortably inside the prompt singer's vocal tessitura.
    """
    voiced = sorted(p for p in target_pitches if p > 0)
    if not voiced or prompt_median_midi <= 0.0:
        return 0
    med = float(voiced[len(voiced) // 2])
    best_shift = 0
    best_dist = float("inf")
    for octaves in (-2, -1, 0, 1, 2):
        semi = octaves * 12
        shifted_med = med + semi
        if not (min_midi <= shifted_med <= max_midi):
            continue
        dist = abs(shifted_med - prompt_median_midi)
        if dist < best_dist:
            best_dist = dist
            best_shift = semi
    return best_shift


def _expand_cjk_syllables(word: str) -> list[str]:
    """Split CJK words into per-character notes while keeping English words intact."""
    if not _CJK_RE.search(word):
        return [word]
    out: list[str] = []
    latin_buf: list[str] = []
    for ch in word:
        if _CJK_RE.fullmatch(ch):
            if latin_buf:
                out.append("".join(latin_buf))
                latin_buf.clear()
            out.append(ch)
        elif ch.strip():
            latin_buf.append(ch)
    if latin_buf:
        out.append("".join(latin_buf))
    return out or [word]


def _wrap_segment_with_rests(
    notes: list[ScoreNote],
    *,
    language: str,
    index: str = "seg_0",
    pad_sec: float = PAD_REST_SEC,
) -> ScoreSegment:
    out: list[ScoreNote] = []
    cursor = 0.0
    if not notes or notes[0].note_type != NOTE_TYPE_REST:
        out.append(
            ScoreNote(
                text="<SP>",
                pitch=0,
                duration_sec=pad_sec,
                note_type=NOTE_TYPE_REST,
                start_sec=0.0,
            )
        )
        cursor = pad_sec
    for n in notes:
        dur = max(MIN_NOTE_DUR_SEC, n.duration_sec)
        out.append(
            ScoreNote(
                text=n.text,
                pitch=n.pitch,
                duration_sec=dur,
                note_type=n.note_type,
                start_sec=cursor,
            )
        )
        cursor += dur
    if not out or out[-1].note_type != NOTE_TYPE_REST:
        out.append(
            ScoreNote(
                text="<SP>",
                pitch=0,
                duration_sec=pad_sec,
                note_type=NOTE_TYPE_REST,
                start_sec=cursor,
            )
        )
        cursor += pad_sec
    return ScoreSegment(
        index=index,
        language=language,
        start_ms=0,
        end_ms=round(cursor * 1000.0),
        notes=tuple(out),
    )


def has_explicit_score_tokens(raw: str) -> bool:
    """Return True if ``raw`` contains explicit MIDI note/slur/rest score tokens."""
    for tok in raw.split():
        if _SLUR_TOKEN_RE.match(tok) or _REST_RE.match(tok) or _BPM_RE.match(tok):
            return True
    return False


def parse_inline_score(
    raw: str,
    *,
    default_bpm: float = DEFAULT_BPM,
    language: str = "",
) -> tuple[ScoreSegment, float, bool]:
    """Compile inline `?sing` score syntax or plain lyrics into a ``ScoreSegment``.

    Supports:
    - ``bpm=120`` / ``@120`` tempo tokens
    - ``C4:hap`` or ``C4/0.5:hap`` (note + optional duration in beats)
    - ``E4-D4-C4/1.5:love`` (melismatic slurs across multiple MIDI pitches)
    - ``R/0.5`` or ``<SP>/0.5`` (explicit rests)
    - Plain style + lyrics (e.g. ``birthday Happy birthday to you``)

    Returns ``(segment, bpm, has_explicit_notes)``.
    """
    tokens = raw.strip().split()
    bpm = default_bpm
    explicit_lang = language
    body_tokens: list[str] = []

    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        low = tok.casefold()
        if low == "--bpm" and idx + 1 < len(tokens):
            with contextlib.suppress(ValueError):
                bpm = max(40.0, min(240.0, float(tokens[idx + 1])))
            idx += 2
            continue
        if low == "--lang" and idx + 1 < len(tokens):
            explicit_lang = tokens[idx + 1]
            idx += 2
            continue
        m_bpm = _BPM_RE.match(tok)
        if m_bpm is not None:
            bpm = max(40.0, min(240.0, float(m_bpm.group(1))))
            idx += 1
            continue
        body_tokens.append(tok)
        idx += 1

    beat_sec = 60.0 / bpm
    style = autotune.STYLES_BY_KEY[autotune.DEFAULT_STYLE]
    if (
        body_tokens
        and body_tokens[0].casefold() in autotune.STYLES_BY_KEY
        and len(body_tokens) > 1
        and _SLUR_TOKEN_RE.match(body_tokens[0]) is None
    ):
        style = autotune.STYLES_BY_KEY[body_tokens[0].casefold()]
        body_tokens = body_tokens[1:]

    notes: list[ScoreNote] = []
    explicit_found = False
    plain_words: list[str] = []

    for tok in body_tokens:
        m_rest = _REST_RE.match(tok)
        if m_rest is not None:
            explicit_found = True
            beats = float(m_rest.group(1) or 0.5)
            notes.append(
                ScoreNote(
                    text="<SP>",
                    pitch=0,
                    duration_sec=max(MIN_NOTE_DUR_SEC, beats * beat_sec),
                    note_type=NOTE_TYPE_REST,
                )
            )
            continue
        m_slur = _SLUR_TOKEN_RE.match(tok)
        if m_slur is not None:
            pitch_tokens = m_slur.group(1).split("-")
            midis = [autotune.note_to_midi(pt) for pt in pitch_tokens]
            if all(m is not None for m in midis):
                explicit_found = True
                total_beats = float(m_slur.group(2) or 1.0)
                lyric = m_slur.group(3).strip()
                valid_midis = [int(m) for m in midis if m is not None]
                per_dur = max(
                    MIN_NOTE_DUR_SEC, (total_beats * beat_sec) / len(valid_midis)
                )
                for k, midi in enumerate(valid_midis):
                    notes.append(
                        ScoreNote(
                            text=lyric,
                            pitch=midi,
                            duration_sec=per_dur,
                            note_type=NOTE_TYPE_ATTACK if k == 0 else NOTE_TYPE_SLUR,
                        )
                    )
                continue
        plain_words.append(tok)

    if explicit_found and notes:
        lang = detect_score_language(
            " ".join(n.text for n in notes if n.text != "<SP>"), explicit_lang
        )
        return _wrap_segment_with_rests(notes, language=lang), bpm, True

    # Plain lyrics without explicit notes: compile style preset melody into ScoreNotes
    expanded: list[str] = []
    for w in plain_words:
        expanded.extend(_expand_cjk_syllables(w))
    lang = detect_score_language(" ".join(expanded), explicit_lang)
    base_midi = 60  # C4
    auto_notes: list[ScoreNote] = []
    for k, word in enumerate(expanded):
        offset = style.notes[k % len(style.notes)]
        sylls = autotune.estimate_syllables(word)
        dur = max(0.22, min(0.95, 0.32 * sylls * (120.0 / bpm)))
        auto_notes.append(
            ScoreNote(
                text=word,
                pitch=base_midi + offset,
                duration_sec=dur,
                note_type=NOTE_TYPE_ATTACK,
            )
        )
    return _wrap_segment_with_rests(auto_notes, language=lang), bpm, False


def _read_vlq(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            break
    return val, pos


def parse_midi_bytes(
    data: bytes,
    *,
    language: str = "",
    max_segment_sec: float = 30.0,
    split_gap_sec: float = 2.0,
) -> list[ScoreSegment]:
    """Parse a Standard MIDI File (SMF format 0/1) with lyrics into ScoreSegments.

    Pure-Python parser reading tempo changes, note_on/note_off pairs, and Lyric
    (FF 05) / Text (FF 01) meta-events. Handles explicit ``<SP>`` rests and
    ``-`` / ``+`` slur continuation markers.
    """
    if len(data) < 14 or data[:4] != b"MThd":
        msg = "Not a valid Standard MIDI File (missing MThd header)"
        raise ValueError(msg)
    hdr_len = struct.unpack(">I", data[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        msg = "SMPTE timecode MIDI division is not supported"
        raise ValueError(msg)
    ticks_per_beat = max(1, division)

    pos = 8 + hdr_len
    tempo_changes: list[tuple[int, int]] = [(0, 500_000)]  # (tick, us_per_beat)
    raw_notes: list[tuple[int, int, int, str]] = []  # (start_tick, end_tick, midi, lyr)
    lyrics_at_tick: dict[int, list[str]] = {}

    for _ in range(n_tracks):
        if pos + 8 > len(data) or data[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", data[pos + 4 : pos + 8])[0]
        trk_end = min(len(data), pos + 8 + trk_len)
        cur = pos + 8
        tick = 0
        running_status = 0
        active: dict[tuple[int, int], tuple[int, str]] = {}
        pending_lyric = ""

        while cur < trk_end:
            delta, cur = _read_vlq(data, cur)
            tick += delta
            if cur >= trk_end:
                break
            status = data[cur]
            if status < 0x80:
                status = running_status
            else:
                cur += 1
                if status < 0xF0:
                    running_status = status

            if status == 0xFF:
                if cur >= trk_end:
                    break
                meta_type = data[cur]
                cur += 1
                meta_len, cur = _read_vlq(data, cur)
                meta_data = data[cur : cur + meta_len]
                cur += meta_len
                if meta_type == 0x51 and len(meta_data) == 3:
                    tempo_us = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    tempo_changes.append((tick, max(100_000, tempo_us)))
                elif meta_type in (0x05, 0x01):
                    txt = meta_data.decode("utf-8", errors="ignore").strip()
                    if txt:
                        pending_lyric = txt
                        lyrics_at_tick.setdefault(tick, []).append(txt)
            elif status in (0xF0, 0xF7):
                syx_len, cur = _read_vlq(data, cur)
                cur += syx_len
            else:
                ev_type = status & 0xF0
                ch = status & 0x0F
                if ev_type in (0xC0, 0xD0):
                    cur += 1
                elif ev_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if cur + 2 > trk_end:
                        break
                    d1, d2 = data[cur], data[cur + 1]
                    cur += 2
                    if ev_type == 0x90 and d2 > 0:
                        lyr = pending_lyric
                        pending_lyric = ""
                        if not lyr and lyrics_at_tick.get(tick):
                            lyr = lyrics_at_tick[tick].pop(0)
                        active[(ch, d1)] = (tick, lyr)
                    elif ev_type == 0x80 or (ev_type == 0x90 and d2 == 0):
                        started = active.pop((ch, d1), None)
                        if started is not None:
                            s_tick, lyr = started
                            if tick > s_tick:
                                raw_notes.append((s_tick, tick, d1, lyr))
                else:
                    break
        pos = trk_end

    if not raw_notes:
        msg = "MIDI file contains no playable notes"
        raise ValueError(msg)

    tempo_changes.sort(key=lambda item: item[0])

    def _tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        prev_t = 0
        cur_tempo = 500_000
        for t_change, us in tempo_changes:
            if t_change >= target_tick:
                break
            sec += ((t_change - prev_t) / ticks_per_beat) * (cur_tempo / 1_000_000.0)
            prev_t = t_change
            cur_tempo = us
        sec += ((target_tick - prev_t) / ticks_per_beat) * (cur_tempo / 1_000_000.0)
        return sec

    raw_notes.sort(key=lambda item: (item[0], item[2]))
    all_lyrics_str = " ".join(lyr for _, _, _, lyr in raw_notes if lyr)
    resolved_lang = detect_score_language(all_lyrics_str, language)
    default_syll = "la" if resolved_lang == "English" else "啦"

    # Build monotonic timeline of ScoreNotes with explicit rests & slurs
    timeline: list[ScoreNote] = []
    prev_end = 0.0
    prev_word = default_syll
    for s_tick, e_tick, midi_pitch, lyr in raw_notes:
        s_sec = _tick_to_sec(s_tick)
        e_sec = _tick_to_sec(e_tick)
        if s_sec < prev_end:
            s_sec = prev_end
        dur = e_sec - s_sec
        if dur < 0.02:
            continue
        gap = s_sec - prev_end
        if gap > REST_GAP_THRESHOLD_SEC:
            timeline.append(
                ScoreNote(
                    text="<SP>",
                    pitch=0,
                    duration_sec=gap,
                    note_type=NOTE_TYPE_REST,
                    start_sec=prev_end,
                )
            )
        elif timeline and gap > 0.0:
            last = timeline[-1]
            timeline[-1] = ScoreNote(
                text=last.text,
                pitch=last.pitch,
                duration_sec=last.duration_sec + gap,
                note_type=last.note_type,
                start_sec=last.start_sec,
            )

        clean_lyr = lyr.strip()
        if clean_lyr == "<SP>":
            n_type = NOTE_TYPE_REST
            n_text = "<SP>"
            midi_val = 0
        elif clean_lyr in ("-", "+"):
            n_type = NOTE_TYPE_SLUR
            n_text = prev_word
            midi_val = midi_pitch
        else:
            n_type = NOTE_TYPE_ATTACK
            n_text = clean_lyr or default_syll
            prev_word = n_text
            midi_val = midi_pitch

        timeline.append(
            ScoreNote(
                text=n_text,
                pitch=midi_val,
                duration_sec=dur,
                note_type=n_type,
                start_sec=s_sec,
            )
        )
        prev_end = e_sec

    # Split into SoulX-Singer segments at long rests (>= split_gap_sec) or max dur
    segments: list[ScoreSegment] = []
    cur_notes: list[ScoreNote] = []
    seg_dur = 0.0

    def _flush() -> None:
        nonlocal cur_notes, seg_dur
        # Trim leading/trailing rests inside segment, keeping clean 0.16s padding
        trimmed = list(cur_notes)
        while trimmed and trimmed[0].note_type == NOTE_TYPE_REST:
            trimmed.pop(0)
        while trimmed and trimmed[-1].note_type == NOTE_TYPE_REST:
            trimmed.pop()
        if not trimmed:
            cur_notes = []
            seg_dur = 0.0
            return
        seg_start = max(0.0, trimmed[0].start_sec - PAD_REST_SEC)
        lead_pad = trimmed[0].start_sec - seg_start
        packed: list[ScoreNote] = []
        if lead_pad >= MIN_NOTE_DUR_SEC:
            packed.append(
                ScoreNote(
                    text="<SP>",
                    pitch=0,
                    duration_sec=lead_pad,
                    note_type=NOTE_TYPE_REST,
                    start_sec=seg_start,
                )
            )
        packed.extend(trimmed)
        tail_start = trimmed[-1].end_sec
        packed.append(
            ScoreNote(
                text="<SP>",
                pitch=0,
                duration_sec=PAD_REST_SEC,
                note_type=NOTE_TYPE_REST,
                start_sec=tail_start,
            )
        )
        seg_end = tail_start + PAD_REST_SEC
        segments.append(
            ScoreSegment(
                index=f"midi_seg_{len(segments)}",
                language=resolved_lang,
                start_ms=round(seg_start * 1000.0),
                end_ms=round(seg_end * 1000.0),
                notes=tuple(packed),
            )
        )
        cur_notes = []
        seg_dur = 0.0

    for note in timeline:
        if (
            note.note_type == NOTE_TYPE_REST
            and note.duration_sec >= split_gap_sec
            and cur_notes
        ):
            _flush()
            continue
        if seg_dur + note.duration_sec > max_segment_sec and cur_notes:
            _flush()
        cur_notes.append(note)
        seg_dur += note.duration_sec
    _flush()
    return segments


def build_midi_bytes_from_segment(
    segment: ScoreSegment, *, bpm: float = DEFAULT_BPM
) -> bytes:
    """Serialize a ``ScoreSegment`` into a Standard MIDI File (Format 0) with lyrics."""
    tpb = 480
    tempo_us = round(60_000_000.0 / max(40.0, bpm))

    def _encode_vlq(val: int) -> bytes:
        out = [val & 0x7F]
        val >>= 7
        while val:
            out.append((val & 0x7F) | 0x80)
            val >>= 7
        out.reverse()
        return bytes(out)

    events: list[tuple[int, bytes]] = [
        (0, b"\xff\x51\x03" + tempo_us.to_bytes(3, "big"))
    ]
    cursor_sec = 0.0
    for note in segment.notes:
        s_tick = round(cursor_sec * (1_000_000.0 / tempo_us) * tpb)
        e_tick = round(
            (cursor_sec + note.duration_sec) * (1_000_000.0 / tempo_us) * tpb
        )
        if note.note_type != NOTE_TYPE_REST and note.pitch > 0 and e_tick > s_tick:
            lyr = "-" if note.note_type == NOTE_TYPE_SLUR else note.text
            lyr_b = lyr.encode("utf-8")
            events.append((s_tick, b"\xff\x05" + _encode_vlq(len(lyr_b)) + lyr_b))
            events.append((s_tick, bytes([0x90, note.pitch & 0x7F, 80])))
            events.append((e_tick, bytes([0x80, note.pitch & 0x7F, 0])))
        cursor_sec += note.duration_sec

    events.sort(key=lambda item: item[0])
    track = bytearray()
    prev_tick = 0
    for tick, payload in events:
        delta = max(0, tick - prev_tick)
        track.extend(_encode_vlq(delta))
        track.extend(payload)
        prev_tick = tick
    track.extend(b"\x00\xff\x2f\x00")
    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpb)
    return header + b"MTrk" + struct.pack(">I", len(track)) + bytes(track)


def segments_from_rosvot_and_lyrics(
    rosvot_notes: Sequence[tuple[float, float, int]],
    lyric_lines: Sequence[tuple[str, float, float, Sequence[tuple[str, float, float]]]],
    *,
    language: str = "English",
    max_segment_sec: float = 25.0,
) -> list[ScoreSegment]:
    """Attach canonical lyrics onto ROSVOT-transcribed ``(start_s, end_s, midi)`` notes.

    Used by `?karaoke` so SoulX-Singer receives exact MIDI pitches and durations
    transcribed from the dry Mel-Band RoFormer vocal stem, paired with the true
    canonical lyrics (including slurs when multiple ROSVOT notes span one word!).
    """
    if not lyric_lines:
        return []

    def _notes_in_span(s_sec: float, e_sec: float) -> list[tuple[float, float, int]]:
        found: list[tuple[float, float, int]] = []
        for ns, ne, pitch in rosvot_notes:
            if pitch <= 0 or ne <= s_sec or ns >= e_sec:
                continue
            cs = max(s_sec, ns)
            ce = min(e_sec, ne)
            if ce - cs >= 0.04:
                found.append((cs, ce, pitch))
        return found

    segments: list[ScoreSegment] = []
    cur_notes: list[ScoreNote] = []
    cur_start = 0.0
    cur_end = 0.0

    def _flush() -> None:
        nonlocal cur_notes, cur_start, cur_end
        if not cur_notes:
            return
        seg_start = max(0.0, cur_start - PAD_REST_SEC)
        lead = cur_start - seg_start
        packed: list[ScoreNote] = []
        if lead >= MIN_NOTE_DUR_SEC:
            packed.append(
                ScoreNote(
                    text="<SP>",
                    pitch=0,
                    duration_sec=lead,
                    note_type=NOTE_TYPE_REST,
                    start_sec=seg_start,
                )
            )
        packed.extend(cur_notes)
        packed.append(
            ScoreNote(
                text="<SP>",
                pitch=0,
                duration_sec=PAD_REST_SEC,
                note_type=NOTE_TYPE_REST,
                start_sec=cur_end,
            )
        )
        seg_end = cur_end + PAD_REST_SEC
        segments.append(
            ScoreSegment(
                index=f"kar_seg_{len(segments)}",
                language=language,
                start_ms=round(seg_start * 1000.0),
                end_ms=round(seg_end * 1000.0),
                notes=tuple(packed),
            )
        )
        cur_notes = []

    fallback_pitch = 60
    valid_pitches = sorted(p for _, _, p in rosvot_notes if p > 0)
    if valid_pitches:
        fallback_pitch = valid_pitches[len(valid_pitches) // 2]

    for _line_text, line_s, line_e, words in lyric_lines:
        if not words:
            continue
        if cur_notes and (
            (line_s - cur_end) >= 1.5 or (line_e - cur_start) > max_segment_sec
        ):
            _flush()
        if not cur_notes:
            cur_start = words[0][1]
            cur_end = cur_start

        for word_text, ws, we in words:
            if we <= ws + 0.02:
                continue
            gap = ws - cur_end
            if cur_notes and gap >= REST_GAP_THRESHOLD_SEC:
                cur_notes.append(
                    ScoreNote(
                        text="<SP>",
                        pitch=0,
                        duration_sec=gap,
                        note_type=NOTE_TYPE_REST,
                        start_sec=cur_end,
                    )
                )
            elif cur_notes and gap > 0.0:
                last = cur_notes[-1]
                cur_notes[-1] = ScoreNote(
                    text=last.text,
                    pitch=last.pitch,
                    duration_sec=last.duration_sec + gap,
                    note_type=last.note_type,
                    start_sec=last.start_sec,
                )

            sub_notes = _notes_in_span(ws, we)
            if not sub_notes:
                cur_notes.append(
                    ScoreNote(
                        text=word_text,
                        pitch=fallback_pitch,
                        duration_sec=max(MIN_NOTE_DUR_SEC, we - ws),
                        note_type=NOTE_TYPE_ATTACK,
                        start_sec=ws,
                    )
                )
            else:
                # Multiple ROSVOT notes under one word become ATTACK + SLUR melismas!
                span_cursor = ws
                for k, (_ns, ne, pitch) in enumerate(sub_notes):
                    dur = (
                        (we - span_cursor)
                        if k == len(sub_notes) - 1
                        else (ne - span_cursor)
                    )
                    dur = max(MIN_NOTE_DUR_SEC, dur)
                    cur_notes.append(
                        ScoreNote(
                            text=word_text,
                            pitch=pitch,
                            duration_sec=dur,
                            note_type=NOTE_TYPE_ATTACK if k == 0 else NOTE_TYPE_SLUR,
                            start_sec=span_cursor,
                        )
                    )
                    fallback_pitch = pitch
                    span_cursor += dur
            cur_end = max(cur_end, we)
    _flush()
    return segments
