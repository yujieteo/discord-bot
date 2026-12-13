"""Canonical span-aligned phonetic IR and non-destructive edit folding.

Every karaoke track is represented as a versioned ``KaraokeDocument`` whose
``LyricPhraseSpan`` and ``TokenSpan`` nodes bind:
  grapheme span <-> morphological/phonemic reading <-> singable romaji
                <-> syllable/mora timestamps <-> pinned manual overrides
                <-> repeated-section (chorus) fold groups.

All downstream consumers (Discord teleprompter, ASS video renderer, WebSocket
stage, and local FTS5 phonetic search index) project directly from this IR so
romanization, search keys, and timing can never drift out of sync.
"""

from __future__ import annotations

import difflib
from collections.abc import Sequence
from dataclasses import dataclass, replace

from friendbot.karaoke_dsp import LyricLine, WordTiming
from friendbot.karaoke_phonetics import (
    AnalyzedToken,
    ReadingCandidate,
    analyze_phrase,
    apply_korean_phonology,
    count_kana_morae,
    disambiguate_reading_by_mora_duration,
    has_non_latin_script,
    is_hangul_syllable,
    is_kana,
    kana_to_romaji_and_phonemes,
    strip_diacritics_nfkc,
)


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """One aligned token binding surface script, reading, romaji, and timing."""

    span_id: str
    surface: str
    char_start: int
    char_end: int
    reading: str
    romaji: str
    phonemes: str
    mora_count: int
    start_sec: float
    end_sec: float
    confidence: float = 0.8
    language: str = "en"
    pos: str = "UNK"
    alternatives: tuple[ReadingCandidate, ...] = ()
    override_pinned: bool = False
    override_source: str = ""

    @property
    def is_ambiguous(self) -> bool:
        return len(self.alternatives) > 1

    def to_word_timing(
        self, *, offset_sec: float = 0.0, hi_cap: float = 0.0
    ) -> WordTiming:
        cap = hi_cap if hi_cap > 0.0 else float("inf")
        s = max(0.0, min(cap, self.start_sec + offset_sec))
        e = max(s + 0.02, min(cap, self.end_sec + offset_sec))
        return WordTiming(
            text=self.surface,
            start_sec=s,
            end_sec=e,
            confidence=self.confidence,
            romaji=self.romaji if self.language in ("ja", "ko") else "",
            reading=self.reading if self.language in ("ja", "ko") else "",
            span_id=self.span_id,
            override_pinned=self.override_pinned,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "span_id": self.span_id,
            "text": self.surface,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "reading": self.reading,
            "romaji": self.romaji,
            "phonemes": self.phonemes,
            "mora_count": self.mora_count,
            "start_ms": round(self.start_sec * 1000.0, 1),
            "end_ms": round(self.end_sec * 1000.0, 1),
            "confidence": round(self.confidence, 3),
            "language": self.language,
            "override_pinned": self.override_pinned,
            "alternatives": [
                {
                    "reading": a.reading,
                    "romaji": a.romaji,
                    "note": a.note,
                    "weight": round(a.weight, 3),
                }
                for a in self.alternatives
            ],
        }


@dataclass(frozen=True, slots=True)
class LyricPhraseSpan:
    """One timed phonological phrase (lyric line) inside a KaraokeDocument."""

    phrase_id: str
    line_index: int
    surface: str
    romaji: str
    phonemes: str
    language: str
    start_sec: float
    end_sec: float
    tokens: tuple[TokenSpan, ...]
    fold_group: str | None = None
    folded: bool = False

    def to_lyric_line(
        self, *, offset_sec: float = 0.0, hi_cap: float = 0.0
    ) -> LyricLine:
        cap = hi_cap if hi_cap > 0.0 else float("inf")
        ns = max(0.0, min(cap, self.start_sec + offset_sec))
        ne = max(ns + 0.05, min(cap, self.end_sec + offset_sec))
        words = tuple(
            t.to_word_timing(offset_sec=offset_sec, hi_cap=hi_cap) for t in self.tokens
        )
        show_romaji = self.romaji if has_non_latin_script(self.surface) else ""
        return LyricLine(
            text=self.surface,
            start_sec=ns,
            end_sec=ne,
            words=words,
            romaji=show_romaji,
            language=self.language,
            phrase_id=self.phrase_id,
            fold_group=self.fold_group,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "phrase_id": self.phrase_id,
            "line_index": self.line_index,
            "text": self.surface,
            "romaji": self.romaji if has_non_latin_script(self.surface) else "",
            "language": self.language,
            "start_ms": round(self.start_sec * 1000.0, 1),
            "end_ms": round(self.end_sec * 1000.0, 1),
            "fold_group": self.fold_group,
            "folded": self.folded,
            "words": [t.to_dict() for t in self.tokens],
        }


@dataclass(frozen=True, slots=True)
class PinnedOverride:
    """A human- or acoustics-pinned reading override anchored to a token span."""

    span_id: str
    phrase_id: str
    surface: str
    occurrence: int
    reading: str
    romaji: str
    phonemes: str
    mora_count: int
    source: str = "user"


@dataclass(frozen=True, slots=True)
class EditOp:
    """Declarative edit operation supporting coalescing/batching."""

    kind: str  # "edit_line" | "override_reading" | "toggle_fold"
    line_index: int = 0
    text: str = ""
    token_ref: int | str = 0
    reading: str = ""
    romaji: str | None = None
    fold_group: str = ""
    propagate_fold: bool = False


@dataclass(frozen=True, slots=True)
class EditPatch:
    """Result of an incremental edit or coalesced edit batch."""

    doc_version: int
    touched_lines: tuple[int, ...]
    reanalyzed_phrases: int
    preserved_overrides: int
    summary: str


@dataclass(frozen=True, slots=True)
class _DocSnapshot:
    phrases: tuple[LyricPhraseSpan, ...]
    pinned_overrides: dict[str, PinnedOverride]
    folded_groups: frozenset[str]


def _normalize_fold_signature(text: str) -> str:
    """Normalize a line for repeated-section (chorus/refrain) grouping."""
    folded = strip_diacritics_nfkc(text)
    return " ".join(folded.split())


def _project_override_reading(
    surface: str,
    reading: str,
    romaji: str | None,
) -> tuple[str, str, str, int]:
    """Derive canonical (reading, romaji, phonemes, morae) for a manual override."""
    rd = reading.strip()
    if rd and any(is_kana(c) for c in rd):
        auto_rom, ipa, morae = kana_to_romaji_and_phonemes(rd)
        return rd, (romaji.strip() if romaji else auto_rom), ipa, morae
    if rd and any(is_hangul_syllable(c) for c in rd):
        pron, auto_rom, ipa = apply_korean_phonology(rd)
        syls = max(1, sum(1 for c in rd if is_hangul_syllable(c)))
        return pron, (romaji.strip() if romaji else auto_rom), ipa, syls
    # Direct romaji override (e.g. "asu" or "sadame")
    chosen_rom = (romaji or rd or surface).strip()
    vowel_groups = sum(
        1
        for i, ch in enumerate(chosen_rom.lower())
        if ch in "aeiou" and (i == 0 or chosen_rom.lower()[i - 1] not in "aeiou")
    )
    return rd or chosen_rom, chosen_rom, chosen_rom.lower(), max(1, vowel_groups)


def _distribute_mora_timings(
    analyzed_tokens: Sequence[AnalyzedToken],
    start_sec: float,
    end_sec: float,
    *,
    existing_words: Sequence[WordTiming] = (),
    default_confidence: float = 0.8,
) -> list[tuple[float, float, float]]:
    """Assign strictly monotonic, non-overlapping timestamps inside [start, end]."""
    n = len(analyzed_tokens)
    if n == 0:
        return []
    safe_start = max(0.0, start_sec)
    safe_end = max(safe_start + 0.04 * n, end_sec)

    # Reuse exact existing word timings when token count & surfaces align
    if len(existing_words) == n and all(
        w.text == t.surface
        for w, t in zip(existing_words, analyzed_tokens, strict=True)
    ):
        raw = [
            (
                max(safe_start, min(safe_end, w.start_sec)),
                max(safe_start, min(safe_end, w.end_sec)),
                w.confidence,
            )
            for w in existing_words
        ]
        return _enforce_monotonic_spans(raw, safe_start, safe_end)

    # Mora/syllable-weighted distribution across [safe_start, safe_end]
    weights = [float(max(1, tok.mora_count)) for tok in analyzed_tokens]
    total_w = sum(weights) or float(n)
    span = safe_end - safe_start
    out: list[tuple[float, float, float]] = []
    cursor = safe_start
    for idx, w in enumerate(weights):
        nxt = safe_end if idx == n - 1 else cursor + span * (w / total_w)
        out.append((cursor, max(cursor + 0.01, nxt), default_confidence))
        cursor = nxt
    return _enforce_monotonic_spans(out, safe_start, safe_end)


def _enforce_monotonic_spans(
    spans: Sequence[tuple[float, float, float]],
    lo: float,
    hi: float,
) -> list[tuple[float, float, float]]:
    """Guarantee lo <= s_0 < e_0 <= s_1 < e_1 <= ... <= hi."""
    n = len(spans)
    if n == 0:
        return []
    hi_eff = max(lo + 0.01 * n, hi)
    min_slot = min(0.02, (hi_eff - lo) / max(1, n * 2))
    out: list[tuple[float, float, float]] = []
    cursor = lo
    for idx, (s, e, conf) in enumerate(spans):
        remaining_slots = n - 1 - idx
        max_start = hi_eff - min_slot * (remaining_slots + 1)
        ns = max(cursor, min(max_start, s))
        max_end = hi_eff - min_slot * remaining_slots
        ne = max(ns + min_slot, min(max_end, e))
        if idx == n - 1:
            ne = max(ns + min_slot, min(hi_eff, max(ne, e)))
        out.append((ns, ne, conf))
        cursor = ne
    return out


def _token_occurrences(surfaces: Sequence[str]) -> list[int]:
    """Compute 0-based within-phrase occurrence index for each token surface."""
    counts: dict[str, int] = {}
    out: list[int] = []
    for surf in surfaces:
        occ = counts.get(surf, 0)
        out.append(occ)
        counts[surf] = occ + 1
    return out


class KaraokeDocument:
    """Versioned, span-aligned karaoke document supporting non-destructive edits."""

    def __init__(
        self,
        *,
        track_id: str,
        title: str,
        artist: str = "",
        duration_sec: float = 0.0,
        phrases: Sequence[LyricPhraseSpan] = (),
        pinned_overrides: dict[str, PinnedOverride] | None = None,
        folded_groups: set[str] | frozenset[str] | None = None,
    ) -> None:
        self.track_id = track_id
        self.title = title
        self.artist = artist
        self.duration_sec = duration_sec
        self.version = 1
        self._next_span_seq = 1
        self.phrases: list[LyricPhraseSpan] = list(phrases)
        self.pinned_overrides: dict[str, PinnedOverride] = dict(pinned_overrides or {})
        self.folded_groups: set[str] = set(folded_groups or ())
        self.fold_groups: dict[str, list[int]] = {}
        self._undo_stack: list[_DocSnapshot] = []
        self._redo_stack: list[_DocSnapshot] = []
        self._recompute_fold_groups()

    @classmethod
    def from_lyric_lines(
        cls,
        *,
        track_id: str,
        title: str,
        lines: Sequence[LyricLine],
        artist: str = "",
        duration_sec: float = 0.0,
    ) -> KaraokeDocument:
        """Build a canonical KaraokeDocument from aligned LyricLine objects."""
        doc = cls(
            track_id=track_id,
            title=title,
            artist=artist,
            duration_sec=duration_sec,
        )
        built: list[LyricPhraseSpan] = []
        prev_end = 0.0
        for idx, ln in enumerate(lines):
            phrase_id = ln.phrase_id or f"p{idx:04d}"
            start_sec = max(prev_end, max(0.0, ln.start_sec))
            end_sec = max(start_sec + 0.08, ln.end_sec)
            phrase = doc._build_phrase_fresh(
                phrase_id=phrase_id,
                line_index=idx,
                surface=ln.text,
                start_sec=start_sec,
                end_sec=end_sec,
                existing_words=ln.words,
            )
            built.append(phrase)
            prev_end = phrase.end_sec
        doc.phrases = built
        if doc.duration_sec <= 0.0 and built:
            doc.duration_sec = built[-1].end_sec
        doc._recompute_fold_groups()
        return doc

    def _alloc_span_id(self, phrase_id: str) -> str:
        sid = f"{phrase_id}:s{self._next_span_seq}"
        self._next_span_seq += 1
        return sid

    def _build_phrase_fresh(
        self,
        *,
        phrase_id: str,
        line_index: int,
        surface: str,
        start_sec: float,
        end_sec: float,
        existing_words: Sequence[WordTiming] = (),
        overrides_by_key: dict[tuple[str, int], PinnedOverride] | None = None,
    ) -> LyricPhraseSpan:
        analyzed = analyze_phrase(surface)
        timings = _distribute_mora_timings(
            analyzed.tokens,
            start_sec,
            end_sec,
            existing_words=existing_words,
        )
        occs = _token_occurrences([t.surface for t in analyzed.tokens])
        spans: list[TokenSpan] = []
        for tok, (ts, te, conf), occ in zip(
            analyzed.tokens, timings, occs, strict=True
        ):
            pinned = (
                overrides_by_key.get((tok.surface, occ))
                if overrides_by_key is not None
                else None
            )
            if pinned is not None:
                spans.append(
                    TokenSpan(
                        span_id=pinned.span_id,
                        surface=tok.surface,
                        char_start=tok.char_start,
                        char_end=tok.char_end,
                        reading=pinned.reading,
                        romaji=pinned.romaji,
                        phonemes=pinned.phonemes,
                        mora_count=pinned.mora_count,
                        start_sec=ts,
                        end_sec=te,
                        confidence=conf,
                        language=tok.language,
                        pos=tok.pos,
                        alternatives=tok.alternatives,
                        override_pinned=True,
                        override_source=pinned.source,
                    )
                )
            else:
                spans.append(
                    TokenSpan(
                        span_id=self._alloc_span_id(phrase_id),
                        surface=tok.surface,
                        char_start=tok.char_start,
                        char_end=tok.char_end,
                        reading=tok.reading,
                        romaji=tok.romaji,
                        phonemes=tok.phonemes,
                        mora_count=tok.mora_count,
                        start_sec=ts,
                        end_sec=te,
                        confidence=conf,
                        language=tok.language,
                        pos=tok.pos,
                        alternatives=tok.alternatives,
                        override_pinned=False,
                        override_source="",
                    )
                )

        romaji_line = " ".join(sp.romaji for sp in spans if sp.romaji).strip()
        phonemes_line = " ".join(sp.phonemes for sp in spans if sp.phonemes).strip()
        return LyricPhraseSpan(
            phrase_id=phrase_id,
            line_index=line_index,
            surface=analyzed.surface,
            romaji=romaji_line,
            phonemes=phonemes_line,
            language=analyzed.language,
            start_sec=start_sec,
            end_sec=max(start_sec + 0.05, end_sec),
            tokens=tuple(spans),
        )

    def _recompute_fold_groups(self) -> None:
        """Detect repeated chorus/refrain lines and assign stable fold_group IDs."""
        by_sig: dict[str, list[int]] = {}
        for idx, ph in enumerate(self.phrases):
            sig = _normalize_fold_signature(ph.surface)
            if not sig:
                continue
            by_sig.setdefault(sig, []).append(idx)

        new_groups: dict[str, list[int]] = {}
        line_to_group: dict[int, str] = {}
        group_num = 1
        for indices in by_sig.values():
            if len(indices) >= 2:
                gid = f"fg{group_num}"
                group_num += 1
                new_groups[gid] = indices
                for i in indices:
                    line_to_group[i] = gid

        self.fold_groups = new_groups
        # Prune folded_groups that no longer exist
        self.folded_groups &= set(new_groups)

        updated: list[LyricPhraseSpan] = []
        for idx, ph in enumerate(self.phrases):
            gid = line_to_group.get(idx)
            is_folded = bool(
                gid is not None
                and gid in self.folded_groups
                and new_groups[gid][0] != idx
            )
            if ph.line_index != idx or ph.fold_group != gid or ph.folded != is_folded:
                updated.append(
                    replace(ph, line_index=idx, fold_group=gid, folded=is_folded)
                )
            else:
                updated.append(ph)
        self.phrases = updated

    def _push_undo(self) -> None:
        self._undo_stack.append(
            _DocSnapshot(
                phrases=tuple(self.phrases),
                pinned_overrides=dict(self.pinned_overrides),
                folded_groups=frozenset(self.folded_groups),
            )
        )
        self._redo_stack.clear()

    def _edit_single_phrase_inplace(
        self, line_index: int, new_text: str
    ) -> tuple[int, int]:
        """Diff & update one phrase; returns (reanalyzed=1, preserved_overrides)."""
        old_ph = self.phrases[line_index]
        analyzed = analyze_phrase(new_text)
        old_tokens = old_ph.tokens
        new_analyzed = analyzed.tokens

        old_surfs = [t.surface for t in old_tokens]
        new_surfs = [t.surface for t in new_analyzed]
        new_occs = _token_occurrences(new_surfs)

        matcher = difflib.SequenceMatcher(a=old_surfs, b=new_surfs, autojunk=False)
        matched_old_for_new: dict[int, TokenSpan] = {}
        for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    matched_old_for_new[j1 + k] = old_tokens[i1 + k]

        # Build updated timing array preserving matched token anchors where valid
        raw_timings = _distribute_mora_timings(
            new_analyzed,
            old_ph.start_sec,
            old_ph.end_sec,
        )
        blended_timings: list[tuple[float, float, float]] = []
        for j, (ds, de, dconf) in enumerate(raw_timings):
            old_tok = matched_old_for_new.get(j)
            if old_tok is not None and len(new_analyzed) == len(old_tokens):
                blended_timings.append(
                    (old_tok.start_sec, old_tok.end_sec, old_tok.confidence)
                )
            else:
                blended_timings.append((ds, de, dconf))
        final_timings = _enforce_monotonic_spans(
            blended_timings, old_ph.start_sec, old_ph.end_sec
        )

        # Prune old phrase's overrides and re-anchor surviving pinned overrides
        old_override_ids = {
            sid
            for sid, ov in self.pinned_overrides.items()
            if ov.phrase_id == old_ph.phrase_id
        }
        kept_ids: set[str] = set()
        preserved_count = 0
        new_spans: list[TokenSpan] = []

        for j, (tok, (ts, te, conf), occ) in enumerate(
            zip(new_analyzed, final_timings, new_occs, strict=True)
        ):
            old_tok = matched_old_for_new.get(j)
            if old_tok is not None and old_tok.override_pinned:
                ov = self.pinned_overrides.get(old_tok.span_id)
                if ov is not None:
                    kept_ids.add(ov.span_id)
                    preserved_count += 1
                    # Keep occurrence index exact so cold rebuild reproduces identically
                    self.pinned_overrides[ov.span_id] = replace(ov, occurrence=occ)
                    new_spans.append(
                        TokenSpan(
                            span_id=ov.span_id,
                            surface=tok.surface,
                            char_start=tok.char_start,
                            char_end=tok.char_end,
                            reading=ov.reading,
                            romaji=ov.romaji,
                            phonemes=ov.phonemes,
                            mora_count=ov.mora_count,
                            start_sec=ts,
                            end_sec=te,
                            confidence=conf,
                            language=tok.language,
                            pos=tok.pos,
                            alternatives=tok.alternatives,
                            override_pinned=True,
                            override_source=ov.source,
                        )
                    )
                    continue

            span_id = (
                old_tok.span_id
                if old_tok is not None
                else self._alloc_span_id(old_ph.phrase_id)
            )
            new_spans.append(
                TokenSpan(
                    span_id=span_id,
                    surface=tok.surface,
                    char_start=tok.char_start,
                    char_end=tok.char_end,
                    reading=tok.reading,
                    romaji=tok.romaji,
                    phonemes=tok.phonemes,
                    mora_count=tok.mora_count,
                    start_sec=ts,
                    end_sec=te,
                    confidence=conf,
                    language=tok.language,
                    pos=tok.pos,
                    alternatives=tok.alternatives,
                    override_pinned=False,
                    override_source="",
                )
            )

        for stale_sid in old_override_ids - kept_ids:
            self.pinned_overrides.pop(stale_sid, None)

        romaji_line = " ".join(sp.romaji for sp in new_spans if sp.romaji).strip()
        phonemes_line = " ".join(sp.phonemes for sp in new_spans if sp.phonemes).strip()
        self.phrases[line_index] = LyricPhraseSpan(
            phrase_id=old_ph.phrase_id,
            line_index=line_index,
            surface=analyzed.surface,
            romaji=romaji_line,
            phonemes=phonemes_line,
            language=analyzed.language,
            start_sec=old_ph.start_sec,
            end_sec=old_ph.end_sec,
            tokens=tuple(new_spans),
            fold_group=old_ph.fold_group,
            folded=old_ph.folded,
        )
        return 1, preserved_count

    def edit_line(
        self,
        line_index: int,
        new_text: str,
        *,
        propagate_fold: bool = False,
        _record_undo: bool = True,
    ) -> EditPatch:
        """Incrementally edit one lyric line (optionally across its fold group)."""
        if not (0 <= line_index < len(self.phrases)):
            msg = f"Line index {line_index} out of range (0..{len(self.phrases) - 1})"
            raise IndexError(msg)
        if _record_undo:
            self._push_undo()

        gid = self.phrases[line_index].fold_group
        targets = (
            list(self.fold_groups.get(gid, [line_index]))
            if (propagate_fold and gid is not None)
            else [line_index]
        )
        reanalyzed = 0
        preserved = 0
        for idx in targets:
            r, p = self._edit_single_phrase_inplace(idx, new_text)
            reanalyzed += r
            preserved += p

        self._recompute_fold_groups()
        self.version += 1
        return EditPatch(
            doc_version=self.version,
            touched_lines=tuple(targets),
            reanalyzed_phrases=reanalyzed,
            preserved_overrides=preserved,
            summary=f"Edited line {line_index + 1}"
            + (f" (+{len(targets) - 1} folded repeats)" if len(targets) > 1 else ""),
        )

    def override_token_reading(
        self,
        line_index: int,
        token_ref: int | str,
        reading: str,
        romaji: str | None = None,
        *,
        propagate_fold: bool = True,
        source: str = "user",
        _record_undo: bool = True,
    ) -> EditPatch:
        """Pin a singing reading override (optionally folding across repeats)."""
        if not (0 <= line_index < len(self.phrases)):
            msg = f"Line index {line_index} out of range (0..{len(self.phrases) - 1})"
            raise IndexError(msg)

        ph = self.phrases[line_index]
        target_tok_idx: int | None = None
        if isinstance(token_ref, int):
            if 0 <= token_ref < len(ph.tokens):
                target_tok_idx = token_ref
        else:
            ref_s = token_ref.strip()
            for i, t in enumerate(ph.tokens):
                if t.surface == ref_s or t.romaji.casefold() == ref_s.casefold():
                    target_tok_idx = i
                    break
        if target_tok_idx is None:
            msg = f"Token {token_ref!r} not found in line {line_index + 1}"
            raise KeyError(msg)

        if _record_undo:
            self._push_undo()

        target_surface = ph.tokens[target_tok_idx].surface
        proj_rd, proj_rom, proj_ipa, proj_morae = _project_override_reading(
            target_surface, reading, romaji
        )

        # Target phrases: this line plus any sibling lines in the same fold group
        gid = ph.fold_group
        if propagate_fold and gid is not None:
            target_lines = list(self.fold_groups.get(gid, [line_index]))
        else:
            target_lines = [line_index]

        touched: list[int] = []
        for l_idx in target_lines:
            cur_ph = self.phrases[l_idx]
            occs = _token_occurrences([t.surface for t in cur_ph.tokens])
            new_tokens: list[TokenSpan] = []
            changed = False
            for t_idx, (tok, occ) in enumerate(zip(cur_ph.tokens, occs, strict=True)):
                match_here = (
                    t_idx == target_tok_idx
                    if l_idx == line_index
                    else tok.surface == target_surface
                )
                if match_here:
                    ov = PinnedOverride(
                        span_id=tok.span_id,
                        phrase_id=cur_ph.phrase_id,
                        surface=tok.surface,
                        occurrence=occ,
                        reading=proj_rd,
                        romaji=proj_rom,
                        phonemes=proj_ipa,
                        mora_count=proj_morae,
                        source=source,
                    )
                    self.pinned_overrides[tok.span_id] = ov
                    new_tokens.append(
                        replace(
                            tok,
                            reading=proj_rd,
                            romaji=proj_rom,
                            phonemes=proj_ipa,
                            mora_count=proj_morae,
                            override_pinned=True,
                            override_source=source,
                        )
                    )
                    changed = True
                else:
                    new_tokens.append(tok)
            if changed:
                rom_line = " ".join(t.romaji for t in new_tokens if t.romaji).strip()
                ipa_line = " ".join(
                    t.phonemes for t in new_tokens if t.phonemes
                ).strip()
                self.phrases[l_idx] = replace(
                    cur_ph,
                    romaji=rom_line,
                    phonemes=ipa_line,
                    tokens=tuple(new_tokens),
                )
                touched.append(l_idx)

        self.version += 1
        return EditPatch(
            doc_version=self.version,
            touched_lines=tuple(touched),
            reanalyzed_phrases=0,
            preserved_overrides=len(self.pinned_overrides),
            summary=f"Pinned {target_surface} → {proj_rom} on {len(touched)} line(s)",
        )

    def toggle_fold_group(
        self, fold_group: str, *, _record_undo: bool = True
    ) -> EditPatch:
        """Fold or unfold duplicate occurrences of a repeated chorus/refrain group."""
        if fold_group not in self.fold_groups:
            msg = f"Unknown fold group {fold_group!r}"
            raise KeyError(msg)
        if _record_undo:
            self._push_undo()
        if fold_group in self.folded_groups:
            self.folded_groups.remove(fold_group)
            action = "Unfolded"
        else:
            self.folded_groups.add(fold_group)
            action = "Folded"
        self._recompute_fold_groups()
        self.version += 1
        return EditPatch(
            doc_version=self.version,
            touched_lines=tuple(self.fold_groups[fold_group]),
            reanalyzed_phrases=0,
            preserved_overrides=len(self.pinned_overrides),
            summary=f"{action} repeat group {fold_group}",
        )

    def coalesce_edits(self, ops: Sequence[EditOp]) -> EditPatch:
        """Fold rapid burst edits into minimal dirty-phrase recomputations."""
        if not ops:
            return EditPatch(self.version, (), 0, len(self.pinned_overrides), "No-op")
        self._push_undo()

        # Coalesce consecutive edit_line operations on the same (line_index, propagate)
        reduced: list[EditOp] = []
        for op in ops:
            if (
                reduced
                and op.kind == "edit_line"
                and reduced[-1].kind == "edit_line"
                and reduced[-1].line_index == op.line_index
                and reduced[-1].propagate_fold == op.propagate_fold
            ):
                reduced[-1] = op
            else:
                reduced.append(op)

        touched: set[int] = set()
        reanalyzed = 0
        preserved = 0
        for op in reduced:
            if op.kind == "edit_line":
                p = self.edit_line(
                    op.line_index,
                    op.text,
                    propagate_fold=op.propagate_fold,
                    _record_undo=False,
                )
            elif op.kind == "override_reading":
                p = self.override_token_reading(
                    op.line_index,
                    op.token_ref,
                    op.reading,
                    op.romaji,
                    propagate_fold=op.propagate_fold,
                    _record_undo=False,
                )
            elif op.kind == "toggle_fold":
                p = self.toggle_fold_group(op.fold_group, _record_undo=False)
            else:
                continue
            touched.update(p.touched_lines)
            reanalyzed += p.reanalyzed_phrases
            preserved = p.preserved_overrides

        return EditPatch(
            doc_version=self.version,
            touched_lines=tuple(sorted(touched)),
            reanalyzed_phrases=reanalyzed,
            preserved_overrides=preserved,
            summary=f"Coalesced {len(ops)} ops into {len(reduced)} applied edits",
        )

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        self._redo_stack.append(
            _DocSnapshot(
                phrases=tuple(self.phrases),
                pinned_overrides=dict(self.pinned_overrides),
                folded_groups=frozenset(self.folded_groups),
            )
        )
        snap = self._undo_stack.pop()
        self.phrases = list(snap.phrases)
        self.pinned_overrides = dict(snap.pinned_overrides)
        self.folded_groups = set(snap.folded_groups)
        self._recompute_fold_groups()
        self.version += 1
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        self._undo_stack.append(
            _DocSnapshot(
                phrases=tuple(self.phrases),
                pinned_overrides=dict(self.pinned_overrides),
                folded_groups=frozenset(self.folded_groups),
            )
        )
        snap = self._redo_stack.pop()
        self.phrases = list(snap.phrases)
        self.pinned_overrides = dict(snap.pinned_overrides)
        self.folded_groups = set(snap.folded_groups)
        self._recompute_fold_groups()
        self.version += 1
        return True

    def disambiguate_with_vocal_timings(self) -> int:
        """Select singing heteronyms whose mora count matches aligned vocal durations.

        Skips human-pinned overrides. Returns number of tokens updated.
        """
        updated_count = 0
        for l_idx, ph in enumerate(self.phrases):
            if ph.language not in ("ja", "mixed"):
                continue
            # Estimate line singing tempo (sec/mora) from unambiguous tokens
            unambig_dur = 0.0
            unambig_morae = 0
            for tok in ph.tokens:
                if not tok.is_ambiguous and tok.language == "ja":
                    unambig_dur += max(0.0, tok.end_sec - tok.start_sec)
                    unambig_morae += max(1, tok.mora_count)
            if unambig_morae <= 0 or unambig_dur <= 0.0:
                continue
            sec_per_mora = unambig_dur / float(unambig_morae)

            changed = False
            new_tokens: list[TokenSpan] = []
            for tok in ph.tokens:
                if tok.override_pinned or not tok.is_ambiguous:
                    new_tokens.append(tok)
                    continue
                obs_dur = tok.end_sec - tok.start_sec
                best = disambiguate_reading_by_mora_duration(
                    tok.alternatives, obs_dur, sec_per_mora
                )
                if best is not None and best.reading != tok.reading:
                    morae = count_kana_morae(best.reading)
                    new_tokens.append(
                        replace(
                            tok,
                            reading=best.reading,
                            romaji=best.romaji,
                            phonemes=best.phonemes,
                            mora_count=morae,
                        )
                    )
                    changed = True
                    updated_count += 1
                else:
                    new_tokens.append(tok)
            if changed:
                rom_line = " ".join(t.romaji for t in new_tokens if t.romaji).strip()
                ipa_line = " ".join(
                    t.phonemes for t in new_tokens if t.phonemes
                ).strip()
                self.phrases[l_idx] = replace(
                    ph, romaji=rom_line, phonemes=ipa_line, tokens=tuple(new_tokens)
                )
        if updated_count:
            self.version += 1
        return updated_count

    def rebuild_cold(self) -> KaraokeDocument:
        """Rebuild the document from scratch preserving only text, timing, and pins.

        Used as an oracle to prove incremental edit folding equals a full cold rebuild.
        """
        rebuilt = KaraokeDocument(
            track_id=self.track_id,
            title=self.title,
            artist=self.artist,
            duration_sec=self.duration_sec,
            pinned_overrides=dict(self.pinned_overrides),
            folded_groups=set(self.folded_groups),
        )
        ov_by_phrase: dict[str, dict[tuple[str, int], PinnedOverride]] = {}
        for ov in self.pinned_overrides.values():
            ov_by_phrase.setdefault(ov.phrase_id, {})[(ov.surface, ov.occurrence)] = ov

        new_phrases: list[LyricPhraseSpan] = []
        for idx, ph in enumerate(self.phrases):
            existing_words = tuple(t.to_word_timing() for t in ph.tokens)
            fresh = rebuilt._build_phrase_fresh(
                phrase_id=ph.phrase_id,
                line_index=idx,
                surface=ph.surface,
                start_sec=ph.start_sec,
                end_sec=ph.end_sec,
                existing_words=existing_words,
                overrides_by_key=ov_by_phrase.get(ph.phrase_id),
            )
            new_phrases.append(fresh)
        rebuilt.phrases = new_phrases
        rebuilt.folded_groups = set(self.folded_groups)
        rebuilt._recompute_fold_groups()
        return rebuilt

    def to_lyric_lines(
        self,
        *,
        offset_sec: float = 0.0,
    ) -> tuple[LyricLine, ...]:
        """Project canonical IR into LyricLine objects for video/teleprompter/stage."""
        return tuple(
            ph.to_lyric_line(offset_sec=offset_sec, hi_cap=self.duration_sec)
            for ph in self.phrases
        )

    def to_stage_lines(self, *, offset_sec: float = 0.0) -> list[dict[str, object]]:
        """Serialize phrases with word-level romaji, ambiguity, and fold metadata."""
        out: list[dict[str, object]] = []
        cap = self.duration_sec if self.duration_sec > 0.0 else float("inf")
        for ph in self.phrases:
            d = ph.to_dict()
            if abs(offset_sec) >= 1e-6:
                ns = max(0.0, min(cap, ph.start_sec + offset_sec))
                ne = max(ns + 0.05, min(cap, ph.end_sec + offset_sec))
                d["start_ms"] = round(ns * 1000.0, 1)
                d["end_ms"] = round(ne * 1000.0, 1)
                words_list = []
                for tok in ph.tokens:
                    wd = tok.to_dict()
                    ws = max(0.0, min(cap, tok.start_sec + offset_sec))
                    we = max(ws + 0.02, min(cap, tok.end_sec + offset_sec))
                    wd["start_ms"] = round(ws * 1000.0, 1)
                    wd["end_ms"] = round(we * 1000.0, 1)
                    words_list.append(wd)
                d["words"] = words_list
            out.append(d)
        return out

    def full_lyrics_text(self) -> str:
        return "\n".join(ph.surface for ph in self.phrases)

    def full_romaji_text(self) -> str:
        return "\n".join(ph.romaji for ph in self.phrases if ph.romaji)

    def ambiguous_tokens(self) -> list[tuple[int, int, TokenSpan]]:
        """Return ``(line_idx, token_idx, token)`` for tokens with alt readings."""
        found: list[tuple[int, int, TokenSpan]] = []
        for l_idx, ph in enumerate(self.phrases):
            for t_idx, tok in enumerate(ph.tokens):
                if tok.is_ambiguous:
                    found.append((l_idx, t_idx, tok))
        return found
