"""Local SQLite FTS5 phonetic-folded search index and latency-hiding coordinator.

Combines:
1. A deterministic SQLite FTS5 index keyed on the shared phonetic folding
   pipeline (NFKC + diacritic strip + Japanese/Korean G2P + confusion-class
   skeletons + spaceless compact keys + bounded Damerau-Levenshtein typo
   matching).
2. Atomic incremental patching when a live ``KaraokeDocument`` is edited or
   pinned so edited lines are searchable immediately with zero ghost hits.
3. A ``LatencyHidingSearchCoordinator`` with monotonic sequence tokens and
   task cancellation so out-of-order async network replies never overwrite
   newer queries, plus speculative top-K candidate prefetching.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
import time
from array import array
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import EllipsisType

from friendbot import fast
from friendbot.karaoke_ir import KaraokeDocument
from friendbot.karaoke_phonetics import (
    FoldedQuery,
    fold_for_search,
    strip_diacritics_nfkc,
)
from friendbot.speculate import SpeculativeGovernor, default_governor

log = logging.getLogger(__name__)
MAX_TRACKED_SCOPES = 512
MAX_SEARCH_SCOPES = 1024

type _S3Pack = tuple[
    bytes,
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    array[int],
]
type _S4Pack = tuple[
    bytes,
    array[int],
    array[int],
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    array[int],
    bytes,
    array[int],
    array[int],
    array[int],
]


@dataclass(frozen=True, slots=True)
class IndexedTrack:
    """Metadata + lyrics payload stored in the local phonetic search index."""

    track_id: str
    title: str
    artist: str = ""
    album: str = ""
    duration_sec: int = 0
    synced_lyrics: str = ""
    plain_lyrics: str = ""
    romaji_lyrics: str = ""
    doc_version: int = 1
    source: str = "local"

    @property
    def has_synced(self) -> bool:
        return bool(self.synced_lyrics)

    @property
    def lyrics_text(self) -> str:
        return self.synced_lyrics or self.plain_lyrics


@dataclass(frozen=True, slots=True)
class SearchHit:
    """Ranked search match with score breakdown and match provenance."""

    track: IndexedTrack
    score: float
    match_kind: str
    snippet: str = ""


@dataclass(frozen=True, slots=True)
class SearchSnapshot:
    """Versioned search result snapshot emitted during optimistic two-phase search."""

    seq: int
    query: str
    hits: tuple[SearchHit, ...]
    is_final: bool
    elapsed_ms: float
    source: str


@dataclass(slots=True)
class _CompactRecord:
    track: IndexedTrack
    raw_folded: str
    title_compact: str
    artist_compact: str
    meta_compact: str
    lyrics_compact: str
    title_tokens: frozenset[str]
    artist_tokens: frozenset[str]
    all_tokens: frozenset[str]
    title_phon_tokens: frozenset[str]
    artist_phon_tokens: frozenset[str]
    all_phon_tokens: frozenset[str]
    phon_tok_buf: bytes
    phon_tok_offs: array[int]
    phon_tok_lens: array[int]
    phon_tok_masks: array[int]
    non_ascii_phon_tokens: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PackedCatalog:
    tids: list[str]
    recs: list[_CompactRecord]
    has_non_ascii: bool
    s3_pack: _S3Pack
    s4_pack: _S4Pack
    exact_p14: frozenset[str]
    phon_p14: frozenset[str]
    extra_raw_tok_tracks: dict[str, list[int]]


def _osa_dp_bounded(a: str, b: str, max_dist: int) -> int:
    la, lb = len(a), len(b)
    prev2 = [0] * (lb + 1)
    prev1 = list(range(lb + 1))
    cur = [0] * (lb + 1)

    for i in range(1, la + 1):
        cur[0] = i
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(prev1[j] + 1, cur[j - 1] + 1, prev1[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, prev2[j - 2] + 1)
            cur[j] = best
            if best < row_min:
                row_min = best
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, cur = prev1, cur, prev2
    return prev1[lb]


def damerau_levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    """Fast optimal-string-alignment distance bounded by ``max_dist``."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0 or lb == 0:
        return max(la, lb)
    if la >= 6 and lb >= 6:
        native = fast.damerau_levenshtein_bounded(a, b, max_dist)
        if native is not None:
            return native
    return _osa_dp_bounded(a, b, max_dist)


def _fts_prefix_expr(tokens: Sequence[str]) -> str:
    """Build a safe FTS5 prefix-AND query expression from alphanumeric tokens."""
    clean = [t for t in tokens if t and t.isalnum()]
    if not clean:
        return ""
    return " AND ".join(f'"{t}"*' for t in clean[:12])


def _fts_or_expr(tokens: Sequence[str]) -> str:
    clean = [t for t in tokens if t and t.isalnum()]
    if not clean:
        return ""
    return " OR ".join(f'"{t}"*' for t in clean[:12])


def _build_compact_record(
    track: IndexedTrack,
    *,
    title_fold: FoldedQuery,
    artist_fold: FoldedQuery,
    lyrics_fold: FoldedQuery,
) -> _CompactRecord:
    raw_folded = strip_diacritics_nfkc(
        f"{track.artist} {track.title} {track.lyrics_text}"
    )
    t_comp = title_fold.phonetic_compact
    a_comp = artist_fold.phonetic_compact
    meta_comp = a_comp + t_comp
    lyr_comp = lyrics_fold.phonetic_compact
    t_toks = frozenset(title_fold.tokens)
    a_toks = frozenset(artist_fold.tokens)
    all_toks = t_toks | a_toks | frozenset(lyrics_fold.tokens)
    t_ptoks = frozenset(title_fold.phonetic_tokens)
    a_ptoks = frozenset(artist_fold.phonetic_tokens)
    all_ptoks = t_ptoks | a_ptoks | frozenset(lyrics_fold.phonetic_tokens)
    ptok_buf, ptok_offs, ptok_lens, ptok_masks = fast.pack_ascii_fuzzy_tokens(
        tuple(all_ptoks)
    )
    non_ascii_ptoks = tuple(t for t in all_ptoks if t and not t.isascii())
    return _CompactRecord(
        track=track,
        raw_folded=raw_folded,
        title_compact=t_comp,
        artist_compact=a_comp,
        meta_compact=meta_comp,
        lyrics_compact=lyr_comp,
        title_tokens=t_toks,
        artist_tokens=a_toks,
        all_tokens=all_toks,
        title_phon_tokens=t_ptoks,
        artist_phon_tokens=a_ptoks,
        all_phon_tokens=all_ptoks,
        phon_tok_buf=ptok_buf,
        phon_tok_offs=ptok_offs,
        phon_tok_lens=ptok_lens,
        phon_tok_masks=ptok_masks,
        non_ascii_phon_tokens=non_ascii_ptoks,
    )


def _add_prefixes_1_to_4(tokens: Iterable[str], dest: set[str]) -> None:
    for tok in tokens:
        for sub in tok.split("_") if "_" in tok else (tok,):
            for k in range(1, min(4, len(sub)) + 1):
                dest.add(sub[:k])


def _ascii_char_bitmask(data: bytes) -> int:
    mask = 0
    for b in data:
        if 97 <= b <= 122:
            mask |= 1 << (b - 97)
        elif 48 <= b <= 57:
            mask |= 1 << (26 + (b - 48) % 6)
    return mask


def _pack_utf8_strings(
    items: Iterable[str],
) -> tuple[bytes, array[int], array[int]]:
    parts: list[bytes] = []
    offs: array[int] = array("i")
    lens: array[int] = array("i")
    pos = 0
    for text in items:
        encoded = text.encode("utf-8")
        parts.append(encoded)
        offs.append(pos)
        lens.append(len(encoded))
        pos += len(encoded)
    return b"".join(parts), offs, lens


def _pack_utf8_token_sets(
    sets: Iterable[Iterable[str]],
) -> tuple[bytes, array[int], array[int], array[int]]:
    parts: list[bytes] = []
    offs: array[int] = array("i")
    lens: array[int] = array("i")
    starts: array[int] = array("i")
    pos = 0
    for group in sets:
        starts.append(len(offs))
        for tok in group:
            encoded = tok.encode("utf-8")
            parts.append(encoded)
            offs.append(pos)
            lens.append(len(encoded))
            pos += len(encoded)
    starts.append(len(offs))
    return b"".join(parts), offs, lens, starts


def _pack_ascii_masked_column(
    values: Sequence[str],
) -> tuple[bytes, array[int], array[int], array[int], bool]:
    parts: list[bytes] = []
    offs: array[int] = array("i")
    lens: array[int] = array("i")
    masks: array[int] = array("I")
    pos = 0
    saw_non_ascii = False
    for val in values:
        if val and val.isascii() and len(val) < 126:
            enc = val.encode("ascii")
            parts.append(enc)
            offs.append(pos)
            lens.append(len(enc))
            masks.append(_ascii_char_bitmask(enc))
            pos += len(enc)
        else:
            if val and not val.isascii():
                saw_non_ascii = True
            offs.append(0)
            lens.append(0)
            masks.append(0)
    return b"".join(parts), offs, lens, masks, saw_non_ascii


def _pack_s4_catalog(
    recs: Sequence[_CompactRecord],
) -> tuple[_S4Pack, bool]:
    tok_parts: list[bytes] = []
    tok_offs: array[int] = array("i")
    tok_lens: array[int] = array("i")
    tok_masks: array[int] = array("I")
    track_tok_start: array[int] = array("i")
    has_non_ascii = False
    tok_byte_pos = 0

    for rec in recs:
        track_tok_start.append(len(tok_offs))
        if rec.non_ascii_phon_tokens:
            has_non_ascii = True
        if rec.phon_tok_offs:
            tok_parts.append(rec.phon_tok_buf)
            for off in rec.phon_tok_offs:
                tok_offs.append(tok_byte_pos + off)
            tok_lens.extend(rec.phon_tok_lens)
            tok_masks.extend(rec.phon_tok_masks)
            tok_byte_pos += len(rec.phon_tok_buf)
    track_tok_start.append(len(tok_offs))

    t_buf, t_offs, t_lens, t_masks, t_non_ascii = _pack_ascii_masked_column(
        [rec.title_compact for rec in recs]
    )
    a_buf, a_offs, a_lens, a_masks, a_non_ascii = _pack_ascii_masked_column(
        [rec.artist_compact for rec in recs]
    )
    pack: _S4Pack = (
        b"".join(tok_parts),
        tok_offs,
        tok_lens,
        tok_masks,
        track_tok_start,
        t_buf,
        t_offs,
        t_lens,
        t_masks,
        a_buf,
        a_offs,
        a_lens,
        a_masks,
    )
    return pack, (has_non_ascii or t_non_ascii or a_non_ascii)


def _pack_s3_catalog(recs: Sequence[_CompactRecord]) -> _S3Pack:
    raw_f_buf, raw_f_offs, raw_f_lens = _pack_utf8_strings(
        rec.raw_folded for rec in recs
    )
    tc_buf, tc_offs, tc_lens = _pack_utf8_strings(rec.title_compact for rec in recs)
    mc_buf, mc_offs, mc_lens = _pack_utf8_strings(rec.meta_compact for rec in recs)
    lc_buf, lc_offs, lc_lens = _pack_utf8_strings(rec.lyrics_compact for rec in recs)
    tt_buf, tt_offs, tt_lens, tt_starts = _pack_utf8_token_sets(
        rec.title_phon_tokens for rec in recs
    )
    at_buf, at_offs, at_lens, at_starts = _pack_utf8_token_sets(
        rec.artist_phon_tokens for rec in recs
    )
    return (
        raw_f_buf,
        raw_f_offs,
        raw_f_lens,
        tc_buf,
        tc_offs,
        tc_lens,
        mc_buf,
        mc_offs,
        mc_lens,
        lc_buf,
        lc_offs,
        lc_lens,
        tt_buf,
        tt_offs,
        tt_lens,
        tt_starts,
        at_buf,
        at_offs,
        at_lens,
        at_starts,
    )


def _collect_prefix_indices(
    recs: Sequence[_CompactRecord],
) -> tuple[frozenset[str], frozenset[str], dict[str, list[int]]]:
    exact_p14: set[str] = set()
    phon_p14: set[str] = set()
    extra_raw_tok_tracks: dict[str, list[int]] = {}
    for t_idx, rec in enumerate(recs):
        _add_prefixes_1_to_4(rec.all_tokens, exact_p14)
        for tok in rec.all_tokens:
            if len(tok) >= 3 and tok not in rec.all_phon_tokens:
                extra_raw_tok_tracks.setdefault(tok, []).append(t_idx)
        _add_prefixes_1_to_4(rec.all_phon_tokens, phon_p14)
    return frozenset(exact_p14), frozenset(phon_p14), extra_raw_tok_tracks


def _boost_score(
    scores: dict[str, tuple[float, str]], tid: str, delta: float, kind: str
) -> None:
    prev = scores.get(tid)
    if prev is None:
        scores[tid] = (delta, kind)
    else:
        new_kind = kind if delta > prev[0] else prev[1]
        scores[tid] = (prev[0] + delta, new_kind)


def _count_prefix_overlap(q_ptoks: Sequence[str], target_tokens: frozenset[str]) -> int:
    hits = 0
    for qt in q_ptoks:
        if qt in target_tokens or any(tt.startswith(qt) for tt in target_tokens):
            hits += 1
    return hits


def _collect_extra_raw_hits(
    extra_raw_tok_tracks: dict[str, list[int]],
    q_ptoks: Sequence[str],
) -> dict[int, float]:
    extra_hits: dict[int, float] = {}
    if not extra_raw_tok_tracks:
        return extra_hits
    for qt in q_ptoks:
        if len(qt) >= 3 and (trks := extra_raw_tok_tracks.get(qt)) is not None:
            for ti in trks:
                extra_hits[ti] = extra_hits.get(ti, 0.0) + 1.0
    return extra_hits


def _apply_sparse_s4_scores(
    scores: dict[str, tuple[float, str]],
    cat: _PackedCatalog,
    q_ptoks: Sequence[str],
    s4_sparse: Sequence[tuple[int, float, float]],
) -> None:
    inv_qpt = 1.0 / len(q_ptoks)
    extra_hits = _collect_extra_raw_hits(cat.extra_raw_tok_tracks, q_ptoks)
    seen_s4: set[int] = set()
    for idx_t, fh, cb in s4_sparse:
        if extra_hits:
            fh += extra_hits.get(idx_t, 0.0)
            seen_s4.add(idx_t)
        tid = cat.tids[idx_t]
        if fh > 0.0 and (ratio := fh * inv_qpt) >= 0.5:
            _boost_score(scores, tid, 28.0 * ratio, "fuzzy")
        if cb > 0.0:
            _boost_score(scores, tid, cb, "fuzzy")
    for idx_t, add_fh in extra_hits.items():
        if idx_t not in seen_s4 and (ratio := add_fh * inv_qpt) >= 0.5:
            _boost_score(scores, cat.tids[idx_t], 28.0 * ratio, "fuzzy")


def _compact_match_bonus(q_comp: str, rec: _CompactRecord) -> float:
    if q_comp == rec.title_compact or q_comp == rec.meta_compact:
        return 75.0
    if q_comp in rec.title_compact:
        return 52.0
    if q_comp in rec.meta_compact:
        return 44.0
    if q_comp in rec.lyrics_compact:
        return 34.0
    return 0.0


def _record_fuzzy_hits(rec: _CompactRecord, q_ptoks: Sequence[str]) -> float:
    fuzzy_hits = 0.0
    for qt in q_ptoks:
        if len(qt) < 3:
            continue
        if qt in rec.all_phon_tokens or qt in rec.all_tokens:
            fuzzy_hits += 1.0
            continue
        max_d = 1 if len(qt) <= 4 else 2
        best_d = max_d + 1
        for cand_tok in rec.all_phon_tokens:
            if abs(len(cand_tok) - len(qt)) > max_d:
                continue
            d = damerau_levenshtein_bounded(qt, cand_tok, max_d)
            if d < best_d:
                best_d = d
                if best_d == 1:
                    break
        if best_d <= max_d:
            fuzzy_hits += 0.85 if best_d == 1 else 0.55
    return fuzzy_hits


class KaraokeSearchIndex:
    """Local SQLite FTS5 + phonetic-folded search index with instant edit patching."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._closed = False
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self._db_path != ":memory:":
            with contextlib.suppress(sqlite3.DatabaseError):
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
                self._conn.execute("PRAGMA cache_size=-32768")
                self._conn.execute("PRAGMA mmap_size=268435456")
                self._conn.execute("PRAGMA temp_store=MEMORY")
        self._compact: dict[str, _CompactRecord] = {}
        self._cat_cache: _PackedCatalog | None = None
        self._init_schema()
        self._warm_compact_cache()

    def _get_packed_catalog(self) -> _PackedCatalog:
        if self._cat_cache is not None:
            return self._cat_cache
        tids = list(self._compact.keys())
        recs = list(self._compact.values())
        exact_p14, phon_p14, extra_raw_tok_tracks = _collect_prefix_indices(recs)
        s4_pack, has_non_ascii = _pack_s4_catalog(recs)
        s3_pack = _pack_s3_catalog(recs)
        self._cat_cache = _PackedCatalog(
            tids=tids,
            recs=recs,
            has_non_ascii=has_non_ascii,
            s3_pack=s3_pack,
            s4_pack=s4_pack,
            exact_p14=exact_p14,
            phon_p14=phon_p14,
            extra_raw_tok_tracks=extra_raw_tok_tracks,
        )
        return self._cat_cache

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS karaoke_tracks (
                    track_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    artist TEXT NOT NULL,
                    album TEXT NOT NULL,
                    duration_sec INTEGER NOT NULL,
                    synced_lyrics TEXT NOT NULL,
                    plain_lyrics TEXT NOT NULL,
                    romaji_lyrics TEXT NOT NULL,
                    doc_version INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS karaoke_tracks_fts USING fts5(
                    track_id UNINDEXED,
                    raw_meta,
                    folded_title,
                    folded_artist,
                    folded_lyrics,
                    phonetic_title,
                    phonetic_artist,
                    phonetic_lyrics,
                    tokenize='unicode61 remove_diacritics 2'
                );
                """
            )

    def _warm_compact_cache(self) -> None:
        cur = self._conn.execute("SELECT * FROM karaoke_tracks")
        for row in cur.fetchall():
            track = IndexedTrack(
                track_id=str(row["track_id"]),
                title=str(row["title"]),
                artist=str(row["artist"]),
                album=str(row["album"]),
                duration_sec=int(row["duration_sec"]),
                synced_lyrics=str(row["synced_lyrics"]),
                plain_lyrics=str(row["plain_lyrics"]),
                romaji_lyrics=str(row["romaji_lyrics"]),
                doc_version=int(row["doc_version"]),
                source=str(row["source"]),
            )
            t_f = fold_for_search(track.title)
            a_f = fold_for_search(track.artist)
            l_src = (
                f"{track.lyrics_text} {track.romaji_lyrics}".strip()
                if track.romaji_lyrics
                else track.lyrics_text
            )
            l_f = fold_for_search(l_src)
            self._compact[track.track_id] = _build_compact_record(
                track, title_fold=t_f, artist_fold=a_f, lyrics_fold=l_f
            )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._conn.close()

    def __enter__(self) -> KaraokeSearchIndex:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._compact)

    def upsert_track(self, track: IndexedTrack) -> None:
        """Atomically upsert a track in FTS5 and compact cache (zero ghost hits)."""
        t_fold = fold_for_search(track.title)
        a_fold = fold_for_search(track.artist)
        l_src = (
            f"{track.lyrics_text} {track.romaji_lyrics}".strip()
            if track.romaji_lyrics
            else track.lyrics_text
        )
        l_fold = fold_for_search(l_src)
        raw_meta = strip_diacritics_nfkc(f"{track.artist} {track.title}")

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO karaoke_tracks (
                    track_id, title, artist, album, duration_sec,
                    synced_lyrics, plain_lyrics, romaji_lyrics,
                    doc_version, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    title=excluded.title,
                    artist=excluded.artist,
                    album=excluded.album,
                    duration_sec=excluded.duration_sec,
                    synced_lyrics=excluded.synced_lyrics,
                    plain_lyrics=excluded.plain_lyrics,
                    romaji_lyrics=excluded.romaji_lyrics,
                    doc_version=excluded.doc_version,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                (
                    track.track_id,
                    track.title,
                    track.artist,
                    track.album,
                    track.duration_sec,
                    track.synced_lyrics,
                    track.plain_lyrics,
                    track.romaji_lyrics,
                    track.doc_version,
                    track.source,
                    time.time(),
                ),
            )
            self._conn.execute(
                "DELETE FROM karaoke_tracks_fts WHERE track_id = ?",
                (track.track_id,),
            )
            self._conn.execute(
                """
                INSERT INTO karaoke_tracks_fts (
                    track_id, raw_meta, folded_title, folded_artist, folded_lyrics,
                    phonetic_title, phonetic_artist, phonetic_lyrics
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    track.track_id,
                    raw_meta,
                    t_fold.exact_folded,
                    a_fold.exact_folded,
                    l_fold.exact_folded,
                    t_fold.phonetic_spaced,
                    a_fold.phonetic_spaced,
                    l_fold.phonetic_spaced,
                ),
            )
        self._compact[track.track_id] = _build_compact_record(
            track, title_fold=t_fold, artist_fold=a_fold, lyrics_fold=l_fold
        )
        self._cat_cache = None

    def upsert_document(self, doc: KaraokeDocument) -> None:
        """Project a live KaraokeDocument (with pinned overrides) into the index."""
        plain = doc.full_lyrics_text()
        rom = doc.full_romaji_text()
        self.upsert_track(
            IndexedTrack(
                track_id=doc.track_id,
                title=doc.title,
                artist=doc.artist,
                duration_sec=round(doc.duration_sec),
                plain_lyrics=plain,
                romaji_lyrics=rom,
                doc_version=doc.version,
                source="document",
            )
        )

    def delete_track(self, track_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM karaoke_tracks WHERE track_id = ?", (track_id,)
            )
            self._conn.execute(
                "DELETE FROM karaoke_tracks_fts WHERE track_id = ?", (track_id,)
            )
        self._compact.pop(track_id, None)
        self._cat_cache = None

    def _score_fts_query(
        self,
        scores: dict[str, tuple[float, str]],
        match_expr: str,
        bm25_weights: str,
        row_limit: int,
        base: float,
        scale: float,
        cap: float,
        kind: str,
    ) -> None:
        sql = (
            f"SELECT track_id, bm25(karaoke_tracks_fts, {bm25_weights}) AS r "
            "FROM karaoke_tracks_fts WHERE karaoke_tracks_fts MATCH ? "
            "ORDER BY r LIMIT ?"
        )
        for row in self._conn.execute(sql, (match_expr, row_limit)):
            tid = str(row["track_id"])
            if tid in self._compact:
                bm = max(0.1, -float(row["r"]))
                _boost_score(scores, tid, base + min(cap, bm * scale), kind)

    def _score_fts_stages(
        self,
        scores: dict[str, tuple[float, str]],
        q_fold: FoldedQuery,
        cat: _PackedCatalog,
        limit: int,
    ) -> None:
        exact_clean = [t for t in q_fold.tokens if t and t.isalnum()][:12]
        if exact_clean and all(t[:4] in cat.exact_p14 for t in exact_clean):
            exact_and = " AND ".join(f'"{t}"*' for t in exact_clean)
            self._score_fts_query(
                scores,
                f"{{folded_title folded_artist folded_lyrics}} : ({exact_and})",
                "0.0, 4.0, 5.0, 3.5, 1.5, 3.0, 2.0, 1.0",
                limit * 4,
                55.0,
                4.0,
                30.0,
                "fts_exact",
            )

        phon_clean = [t for t in q_fold.phonetic_tokens if t and t.isalnum()][:12]
        phon_matchable = [t for t in phon_clean if t[:4] in cat.phon_p14]
        if phon_clean and len(phon_matchable) == len(phon_clean):
            phon_and = " AND ".join(f'"{t}"*' for t in phon_clean)
            self._score_fts_query(
                scores,
                f"{{phonetic_title phonetic_artist phonetic_lyrics}} : ({phon_and})",
                "0.0, 4.0, 5.0, 3.5, 1.5, 4.5, 3.0, 1.8",
                limit * 4,
                45.0,
                3.5,
                25.0,
                "fts_phonetic",
            )

        if len(scores) < limit and len(q_fold.phonetic_tokens) >= 2 and phon_matchable:
            phon_or = " OR ".join(f'"{t}"*' for t in phon_matchable)
            self._score_fts_query(
                scores,
                f"{{phonetic_title phonetic_artist phonetic_lyrics}} : ({phon_or})",
                "0.0, 4.0, 5.0, 3.5, 1.5, 4.0, 2.5, 1.5",
                limit * 5,
                16.0,
                2.0,
                12.0,
                "fts_phonetic",
            )

    def _score_stage34_sparse_c(
        self,
        scores: dict[str, tuple[float, str]],
        cat: _PackedCatalog,
        raw_norm: str,
        q_comp: str,
        q_ptoks: Sequence[str],
        use_q_comp: bool,
        all_q_ascii: bool,
    ) -> tuple[bool, bool]:
        if not fast.has_c_ext():
            return False, False
        sparse = fast.karaoke_stage34_scan_sparse(
            raw_norm.encode("utf-8") if raw_norm else b"",
            q_comp.encode("utf-8") if use_q_comp else b"",
            q_ptoks,
            cat.s3_pack,
            run_s4=all_q_ascii,
            q_comp_s4=q_comp.encode("ascii") if (all_q_ascii and q_comp) else b"",
            s4_pack=cat.s4_pack,
            n_tracks=len(cat.tids),
        )
        if sparse is None:
            return False, False
        s3_sparse, s4_sparse = sparse
        for idx_t, ex_v, cb_v, ta_v in s3_sparse:
            tid = cat.tids[idx_t]
            if ex_v > 0.0:
                _boost_score(scores, tid, ex_v, "exact")
            if cb_v > 0.0:
                _boost_score(scores, tid, cb_v, "compact")
            if ta_v > 0.0:
                _boost_score(scores, tid, ta_v, "fts_phonetic")
        if s4_sparse is not None:
            _apply_sparse_s4_scores(scores, cat, q_ptoks, s4_sparse)
            return True, True
        return True, False

    def _score_stage3_dense_c(
        self,
        scores: dict[str, tuple[float, str]],
        cat: _PackedCatalog,
        raw_norm: str,
        q_comp: str,
        q_ptoks: Sequence[str],
        use_q_comp: bool,
    ) -> bool:
        if not fast.is_available():
            return False
        q_s3_buf, q_s3_offs, q_s3_lens = _pack_utf8_strings(q_ptoks)
        s3_res = fast.karaoke_stage3_catalog_scan(
            raw_norm.encode("utf-8") if raw_norm else b"",
            q_comp.encode("utf-8") if use_q_comp else b"",
            q_s3_buf,
            q_s3_offs,
            q_s3_lens,
            *cat.s3_pack,
            len(cat.tids),
        )
        if s3_res is None:
            return False
        s3_ex, s3_cb, s3_ta = s3_res
        for idx_t, tid in enumerate(cat.tids):
            if (ex_v := float(s3_ex[idx_t])) > 0.0:
                _boost_score(scores, tid, ex_v, "exact")
            if (cb_v := float(s3_cb[idx_t])) > 0.0:
                _boost_score(scores, tid, cb_v, "compact")
            if (ta_v := float(s3_ta[idx_t])) > 0.0:
                _boost_score(scores, tid, ta_v, "fts_phonetic")
        return True

    def _score_stage3_python(
        self,
        scores: dict[str, tuple[float, str]],
        raw_norm: str,
        q_comp: str,
        q_ptoks: Sequence[str],
        use_q_comp: bool,
    ) -> None:
        inv_qpt = (1.0 / len(q_ptoks)) if q_ptoks else 0.0
        for tid, rec in self._compact.items():
            if raw_norm and raw_norm in rec.raw_folded:
                _boost_score(scores, tid, 32.0, "exact")
            if use_q_comp and (cb := _compact_match_bonus(q_comp, rec)) > 0.0:
                _boost_score(scores, tid, cb, "compact")
            if not q_ptoks:
                continue
            if rec.title_phon_tokens and (
                t_hits := _count_prefix_overlap(q_ptoks, rec.title_phon_tokens)
            ):
                _boost_score(scores, tid, 18.0 * (t_hits * inv_qpt), "fts_phonetic")
            if rec.artist_phon_tokens and (
                a_hits := _count_prefix_overlap(q_ptoks, rec.artist_phon_tokens)
            ):
                _boost_score(scores, tid, 14.0 * (a_hits * inv_qpt), "fts_phonetic")

    def _score_stage4_dense_c(
        self,
        scores: dict[str, tuple[float, str]],
        cat: _PackedCatalog,
        q_comp: str,
        q_ptoks: Sequence[str],
    ) -> bool:
        q_buf, q_offs, q_lens, q_masks = fast.pack_ascii_fuzzy_tokens(q_ptoks)
        q_max_ds = array("i", (1 if len(qt) <= 4 else 2 for qt in q_ptoks))
        q_comp_b = q_comp.encode("ascii") if q_comp else b""
        cat_scan = fast.karaoke_fuzzy_catalog_scan(
            q_buf,
            q_offs,
            q_lens,
            q_masks,
            q_max_ds,
            q_comp_b,
            *cat.s4_pack,
            len(cat.tids),
        )
        if cat_scan is None:
            return False
        c_hits, c_cbonus = cat_scan
        n_qpt = len(q_ptoks)
        inv_qpt = 1.0 / n_qpt
        q_ptoks_set = frozenset(q_ptoks)
        for idx_t, tid in enumerate(cat.tids):
            fh = float(c_hits[idx_t])
            rec = cat.recs[idx_t]
            if fh < n_qpt and not q_ptoks_set.isdisjoint(rec.all_tokens):
                fh += sum(
                    1.0
                    for qt in q_ptoks
                    if len(qt) >= 3
                    and qt in rec.all_tokens
                    and qt not in rec.all_phon_tokens
                )
            if fh > 0.0 and (ratio := fh * inv_qpt) >= 0.5:
                _boost_score(scores, tid, 28.0 * ratio, "fuzzy")
            if (cb := float(c_cbonus[idx_t])) > 0.0:
                _boost_score(scores, tid, cb, "fuzzy")
        return True

    def _score_stage4_python(
        self,
        scores: dict[str, tuple[float, str]],
        q_comp: str,
        q_ptoks: Sequence[str],
    ) -> None:
        inv_qpt = 1.0 / len(q_ptoks)
        for tid, rec in self._compact.items():
            if not rec.all_phon_tokens:
                continue
            fuzzy_hits = _record_fuzzy_hits(rec, q_ptoks)
            if fuzzy_hits > 0.0 and (ratio := fuzzy_hits * inv_qpt) >= 0.5:
                _boost_score(scores, tid, 28.0 * ratio, "fuzzy")
        if not (q_comp and 5 <= len(q_comp) <= 28):
            return
        for tid, rec in self._compact.items():
            for target_c, bonus in (
                (rec.title_compact, 38.0),
                (rec.artist_compact, 24.0),
            ):
                if target_c and abs(len(target_c) - len(q_comp)) <= 2:
                    d = damerau_levenshtein_bounded(q_comp, target_c, 2)
                    if d <= 2:
                        _boost_score(scores, tid, bonus - 8.0 * d, "fuzzy")

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        """Run multi-stage FTS5 + phonetic + spaceless + bounded-typo search."""
        raw = query.strip()
        if not raw or not self._compact:
            return []

        q_fold = fold_for_search(raw)
        raw_norm = strip_diacritics_nfkc(raw)
        scores: dict[str, tuple[float, str]] = {}
        cat = self._get_packed_catalog()
        self._score_fts_stages(scores, q_fold, cat, limit)

        q_comp = q_fold.phonetic_compact
        q_ptoks = q_fold.phonetic_tokens
        use_q_comp = bool(q_comp and len(q_comp) >= 3)
        all_q_ascii = (
            bool(q_ptoks)
            and not cat.has_non_ascii
            and all(qt.isascii() and len(qt) < 126 for qt in q_ptoks)
            and (not q_comp or (q_comp.isascii() and len(q_comp) < 126))
        )

        s3_done, s4_done = self._score_stage34_sparse_c(
            scores, cat, raw_norm, q_comp, q_ptoks, use_q_comp, all_q_ascii
        )
        if not s3_done:
            s3_done = self._score_stage3_dense_c(
                scores, cat, raw_norm, q_comp, q_ptoks, use_q_comp
            )
        if not s3_done:
            self._score_stage3_python(scores, raw_norm, q_comp, q_ptoks, use_q_comp)

        if (
            q_ptoks
            and not s4_done
            and not (
                all_q_ascii
                and fast.is_available()
                and self._score_stage4_dense_c(scores, cat, q_comp, q_ptoks)
            )
        ):
            self._score_stage4_python(scores, q_comp, q_ptoks)

        if not scores:
            return []
        ranked = [
            SearchHit(
                track=(tr := self._compact[tid].track),
                score=round(sc + (3.0 if tr.has_synced else 0.0), 3),
                match_kind=kind,
                snippet=tr.title,
            )
            for tid, (sc, kind) in scores.items()
        ]
        ranked.sort(key=lambda h: (-h.score, h.track.title.casefold()))
        return ranked[:limit]


def search_lines_in_document(
    doc: KaraokeDocument, query: str, *, limit: int = 5
) -> list[tuple[int, float]]:
    """Find matching line indices inside one KaraokeDocument via phonetic folding."""
    q = fold_for_search(query)
    if not q.raw:
        return []
    raw_norm = strip_diacritics_nfkc(q.raw)
    hits: list[tuple[int, float]] = []
    for ph in doc.phrases:
        l_fold = fold_for_search(f"{ph.surface} {ph.romaji}")
        score = 0.0
        if raw_norm and raw_norm in strip_diacritics_nfkc(ph.surface):
            score += 60.0
        if (
            q.phonetic_compact
            and len(q.phonetic_compact) >= 3
            and q.phonetic_compact in l_fold.phonetic_compact
        ):
            score += 50.0
        if q.phonetic_tokens:
            l_ptoks = set(l_fold.phonetic_tokens)
            overlap = sum(
                1
                for qt in q.phonetic_tokens
                if qt in l_ptoks or any(lt.startswith(qt) for lt in l_ptoks)
            )
            if overlap:
                score += 40.0 * (overlap / len(q.phonetic_tokens))
        if score > 0.0:
            hits.append((ph.line_index, score))
    hits.sort(key=lambda item: (-item[1], item[0]))
    return hits[:limit]


class SpeculativePrefetcher:
    """Cancel-safe, scope-isolated prefetcher backed by SpeculativeGovernor."""

    def __init__(
        self,
        *,
        governor: SpeculativeGovernor | None = None,
        default_scope: str = "karaoke:prefetch",
        trigger: str = "karaoke.version_top1",
        resource: str | None = "yt_dlp",
        ttl_s: float = 120.0,
    ) -> None:
        self._governor: SpeculativeGovernor | None = governor
        self._default_scope = default_scope
        self._trigger = trigger
        self._resource = resource
        self._ttl_s = ttl_s
        self._scopes: OrderedDict[str, None] = OrderedDict()

    def _gov(self) -> SpeculativeGovernor:
        return self._governor if self._governor is not None else default_governor()

    def prefetch(
        self,
        key: str,
        coro_factory: Callable[[], Awaitable[object]],
        *,
        scope: str | None = None,
        epoch: int | None = None,
        resource: str | EllipsisType | None = ...,
        ttl_s: float | None = None,
    ) -> None:
        sc = scope or self._default_scope
        self._scopes[sc] = None
        self._scopes.move_to_end(sc)
        while len(self._scopes) > MAX_TRACKED_SCOPES:
            old_sc, _ = self._scopes.popitem(last=False)
            self._gov().cancel_scope(old_sc)
        res: str | None = (
            self._resource if isinstance(resource, EllipsisType) else resource
        )
        self._gov().submit(
            self._trigger,
            key,
            coro_factory,
            scope=sc,
            epoch=epoch,
            resource=res,
            ttl_s=self._ttl_s if ttl_s is None else ttl_s,
        )

    async def consume(
        self,
        key: str,
        *,
        scope: str | None = None,
        expected_epoch: int | None = None,
    ) -> object | None:
        return await self._gov().consume(
            key,
            scope=scope,
            expected_epoch=expected_epoch,
        )

    def cancel_scope(self, scope: str, *, keep: str | None = None) -> int:
        cancelled = self._gov().cancel_scope(scope, keep_key=keep)
        if keep is None:
            self._scopes.pop(scope, None)
        return cancelled

    def cancel_all(self, *, keep: str | None = None) -> int:
        cancelled = 0
        for sc in list(self._scopes):
            cancelled += self._gov().cancel_scope(sc, keep_key=keep)
            if keep is None:
                self._scopes.pop(sc, None)
        return cancelled


class LatencyHidingSearchCoordinator:
    """Optimistic local-first search + sequence-guarded async remote enrichment."""

    def __init__(self, index: KaraokeSearchIndex) -> None:
        self.index = index
        self._seq_by_scope: OrderedDict[str, int] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[SearchSnapshot | None]] = {}
        self.prefetcher = SpeculativePrefetcher()
        self.dropped_stale_responses: int = 0

    def current_seq(self, scope: str) -> int:
        return self._seq_by_scope.get(scope, 0)

    def _next_seq(self, scope: str) -> int:
        nxt = self._seq_by_scope.get(scope, 0) + 1
        self._seq_by_scope[scope] = nxt
        self._seq_by_scope.move_to_end(scope)
        while len(self._seq_by_scope) > MAX_SEARCH_SCOPES:
            evicted = False
            for old_scope in list(self._seq_by_scope):
                if old_scope == scope or old_scope in self._inflight:
                    continue
                self._seq_by_scope.pop(old_scope, None)
                evicted = True
                break
            if not evicted:
                break
        return nxt

    def search_local_immediate(
        self, scope: str, query: str, *, limit: int = 8
    ) -> SearchSnapshot:
        """Synchronous sub-frame local search with monotonic sequence assignment."""
        t0 = time.perf_counter()
        seq = self._next_seq(scope)
        prev_task = self._inflight.pop(scope, None)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()
        hits = tuple(self.index.search(query, limit=limit))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SearchSnapshot(
            seq=seq,
            query=query,
            hits=hits,
            is_final=True,
            elapsed_ms=elapsed_ms,
            source="local",
        )

    def search_optimistic(
        self,
        scope: str,
        query: str,
        *,
        remote_fetch: Callable[[str], Awaitable[Sequence[IndexedTrack]]],
        on_update: Callable[[SearchSnapshot], None] | None = None,
        limit: int = 8,
    ) -> tuple[SearchSnapshot, asyncio.Task[SearchSnapshot | None]]:
        """Return immediate local snapshot AND schedule sequence-guarded remote fetch.

        If a newer query arrives for ``scope`` before ``remote_fetch`` completes,
        the stale task is cancelled and any late response is strictly ignored
        (never invoking ``on_update`` out of order).
        """
        t0 = time.perf_counter()
        seq = self._next_seq(scope)
        prev_task = self._inflight.pop(scope, None)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        local_hits = tuple(self.index.search(query, limit=limit))
        local_snap = SearchSnapshot(
            seq=seq,
            query=query,
            hits=local_hits,
            is_final=False,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            source="local",
        )
        if on_update is not None:
            on_update(local_snap)

        async def _enrich() -> SearchSnapshot | None:
            try:
                remote_tracks = await remote_fetch(query)
            except asyncio.CancelledError:
                self.dropped_stale_responses += 1
                return None
            except Exception:
                log.warning(
                    "Remote karaoke search enrichment failed for query %r",
                    query,
                    exc_info=True,
                )
                remote_tracks = ()

            if self.current_seq(scope) != seq:
                self.dropped_stale_responses += 1
                return None

            for tr in remote_tracks:
                self.index.upsert_track(tr)
            merged_hits = tuple(self.index.search(query, limit=limit))
            if self.current_seq(scope) != seq:
                self.dropped_stale_responses += 1
                return None

            final_snap = SearchSnapshot(
                seq=seq,
                query=query,
                hits=merged_hits,
                is_final=True,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                source="merged",
            )
            if on_update is not None:
                on_update(final_snap)
            return final_snap

        task = asyncio.create_task(_enrich())
        self._inflight[scope] = task
        task.add_done_callback(
            lambda t, sc=scope: (
                self._inflight.pop(sc, None) if self._inflight.get(sc) is t else None
            )
        )
        return local_snap, task

    async def close(self) -> None:
        self.prefetcher.cancel_all()
        for task in list(self._inflight.values()):
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
        self._inflight.clear()
