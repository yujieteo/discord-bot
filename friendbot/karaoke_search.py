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
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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
    match_kind: str  # "exact" | "fts_exact" | "fts_phonetic" | "compact" | "fuzzy"
    snippet: str = ""


@dataclass(frozen=True, slots=True)
class SearchSnapshot:
    """Versioned search result snapshot emitted during optimistic two-phase search."""

    seq: int
    query: str
    hits: tuple[SearchHit, ...]
    is_final: bool
    elapsed_ms: float
    source: str  # "local" | "merged"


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


def damerau_levenshtein_bounded(a: str, b: str, max_dist: int = 2) -> int:
    """Fast optimal-string-alignment distance bounded by ``max_dist``."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la >= 6 and lb >= 6:
        native = fast.damerau_levenshtein_bounded(a, b, max_dist)
        if native is not None:
            return native

    prev2 = [0] * (lb + 1)
    prev1 = list(range(lb + 1))
    cur = [0] * (lb + 1)

    for i in range(1, la + 1):
        cur[0] = i
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ai == b[j - 1] else 1
            best = min(
                prev1[j] + 1,
                cur[j - 1] + 1,
                prev1[j - 1] + cost,
            )
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == b[j - 1]:
                trans = prev2[j - 2] + 1
                if trans < best:
                    best = trans
            cur[j] = best
            if best < row_min:
                row_min = best
        if row_min > max_dist:
            return max_dist + 1
        prev2, prev1, cur = prev1, cur, prev2
    return prev1[lb]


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
        self._cat_cache: Any = None
        self._init_schema()
        self._warm_compact_cache()

    def _get_packed_catalog(self):
        if self._cat_cache is not None:
            return self._cat_cache
        tids: list[str] = []
        recs: list[_CompactRecord] = []
        tok_parts: list[bytes] = []
        tok_offs: array[int] = array("i")
        tok_lens: array[int] = array("i")
        tok_masks: array[int] = array("I")
        track_tok_start: array[int] = array("i")
        title_parts: list[bytes] = []
        title_offs: array[int] = array("i")
        title_lens: array[int] = array("i")
        title_masks: array[int] = array("I")
        artist_parts: list[bytes] = []
        artist_offs: array[int] = array("i")
        artist_lens: array[int] = array("i")
        artist_masks: array[int] = array("I")
        raw_f_parts: list[bytes] = []
        raw_f_offs: array[int] = array("i")
        raw_f_lens: array[int] = array("i")
        s3_tc_parts: list[bytes] = []
        s3_tc_offs: array[int] = array("i")
        s3_tc_lens: array[int] = array("i")
        meta_c_parts: list[bytes] = []
        meta_c_offs: array[int] = array("i")
        meta_c_lens: array[int] = array("i")
        lyrics_c_parts: list[bytes] = []
        lyrics_c_offs: array[int] = array("i")
        lyrics_c_lens: array[int] = array("i")
        ttok_parts: list[bytes] = []
        ttok_offs: array[int] = array("i")
        ttok_lens: array[int] = array("i")
        ttok_starts: array[int] = array("i")
        atok_parts: list[bytes] = []
        atok_offs: array[int] = array("i")
        atok_lens: array[int] = array("i")
        atok_starts: array[int] = array("i")
        has_non_ascii = False
        exact_p14: set[str] = set()
        phon_p14: set[str] = set()
        extra_raw_tok_tracks: dict[str, list[int]] = {}
        tok_byte_pos = 0
        title_byte_pos = 0
        artist_byte_pos = 0
        raw_f_pos = 0
        s3_tc_pos = 0
        meta_c_pos = 0
        lyrics_c_pos = 0
        ttok_pos = 0
        atok_pos = 0

        for tid, rec in self._compact.items():
            t_idx = len(tids)
            tids.append(tid)
            recs.append(rec)
            for tok in rec.all_tokens:
                for sub in tok.split("_") if "_" in tok else (tok,):
                    sl = len(sub)
                    if sl >= 1:
                        exact_p14.add(sub[:1])
                        if sl >= 2:
                            exact_p14.add(sub[:2])
                            if sl >= 3:
                                exact_p14.add(sub[:3])
                                if sl >= 4:
                                    exact_p14.add(sub[:4])
                if len(tok) >= 3 and tok not in rec.all_phon_tokens:
                    bucket = extra_raw_tok_tracks.get(tok)
                    if bucket is None:
                        extra_raw_tok_tracks[tok] = [t_idx]
                    else:
                        bucket.append(t_idx)
            for tok in rec.all_phon_tokens:
                for sub in tok.split("_") if "_" in tok else (tok,):
                    sl = len(sub)
                    if sl >= 1:
                        phon_p14.add(sub[:1])
                        if sl >= 2:
                            phon_p14.add(sub[:2])
                            if sl >= 3:
                                phon_p14.add(sub[:3])
                                if sl >= 4:
                                    phon_p14.add(sub[:4])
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

            tc = rec.title_compact
            if tc and tc.isascii() and len(tc) < 126:
                tb = tc.encode("ascii")
                m = 0
                for b in tb:
                    if 97 <= b <= 122:
                        m |= 1 << (b - 97)
                    elif 48 <= b <= 57:
                        m |= 1 << (26 + (b - 48) % 6)
                title_parts.append(tb)
                title_offs.append(title_byte_pos)
                title_lens.append(len(tb))
                title_masks.append(m)
                title_byte_pos += len(tb)
            else:
                if tc and not tc.isascii():
                    has_non_ascii = True
                title_offs.append(0)
                title_lens.append(0)
                title_masks.append(0)

            ac = rec.artist_compact
            if ac and ac.isascii() and len(ac) < 126:
                ab = ac.encode("ascii")
                m = 0
                for b in ab:
                    if 97 <= b <= 122:
                        m |= 1 << (b - 97)
                    elif 48 <= b <= 57:
                        m |= 1 << (26 + (b - 48) % 6)
                artist_parts.append(ab)
                artist_offs.append(artist_byte_pos)
                artist_lens.append(len(ab))
                artist_masks.append(m)
                artist_byte_pos += len(ab)
            else:
                if ac and not ac.isascii():
                    has_non_ascii = True
                artist_offs.append(0)
                artist_lens.append(0)
                artist_masks.append(0)

            rfb = rec.raw_folded.encode("utf-8")
            raw_f_parts.append(rfb)
            raw_f_offs.append(raw_f_pos)
            raw_f_lens.append(len(rfb))
            raw_f_pos += len(rfb)

            tcb = rec.title_compact.encode("utf-8")
            s3_tc_parts.append(tcb)
            s3_tc_offs.append(s3_tc_pos)
            s3_tc_lens.append(len(tcb))
            s3_tc_pos += len(tcb)

            mcb = rec.meta_compact.encode("utf-8")
            meta_c_parts.append(mcb)
            meta_c_offs.append(meta_c_pos)
            meta_c_lens.append(len(mcb))
            meta_c_pos += len(mcb)

            lcb = rec.lyrics_compact.encode("utf-8")
            lyrics_c_parts.append(lcb)
            lyrics_c_offs.append(lyrics_c_pos)
            lyrics_c_lens.append(len(lcb))
            lyrics_c_pos += len(lcb)

            ttok_starts.append(len(ttok_offs))
            for tt in rec.title_phon_tokens:
                tb2 = tt.encode("utf-8")
                ttok_parts.append(tb2)
                ttok_offs.append(ttok_pos)
                ttok_lens.append(len(tb2))
                ttok_pos += len(tb2)

            atok_starts.append(len(atok_offs))
            for at in rec.artist_phon_tokens:
                ab2 = at.encode("utf-8")
                atok_parts.append(ab2)
                atok_offs.append(atok_pos)
                atok_lens.append(len(ab2))
                atok_pos += len(ab2)

        track_tok_start.append(len(tok_offs))
        ttok_starts.append(len(ttok_offs))
        atok_starts.append(len(atok_offs))
        self._cat_cache = (
            tids,
            recs,
            b"".join(tok_parts),
            tok_offs,
            tok_lens,
            tok_masks,
            track_tok_start,
            b"".join(title_parts),
            title_offs,
            title_lens,
            title_masks,
            b"".join(artist_parts),
            artist_offs,
            artist_lens,
            artist_masks,
            has_non_ascii,
            (
                b"".join(raw_f_parts),
                raw_f_offs,
                raw_f_lens,
                b"".join(s3_tc_parts),
                s3_tc_offs,
                s3_tc_lens,
                b"".join(meta_c_parts),
                meta_c_offs,
                meta_c_lens,
                b"".join(lyrics_c_parts),
                lyrics_c_offs,
                lyrics_c_lens,
                b"".join(ttok_parts),
                ttok_offs,
                ttok_lens,
                ttok_starts,
                b"".join(atok_parts),
                atok_offs,
                atok_lens,
                atok_starts,
            ),
            frozenset(exact_p14),
            frozenset(phon_p14),
            extra_raw_tok_tracks,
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

    def search(self, query: str, *, limit: int = 10) -> list[SearchHit]:
        """Run multi-stage FTS5 + phonetic + spaceless + bounded-typo search."""
        raw = query.strip()
        if not raw or not self._compact:
            return []

        q_fold = fold_for_search(raw)
        raw_norm = strip_diacritics_nfkc(raw)
        scores: dict[str, tuple[float, str]] = {}

        def _boost(tid: str, delta: float, kind: str) -> None:
            prev = scores.get(tid)
            if prev is None:
                scores[tid] = (delta, kind)
            else:
                # Keep the strongest provenance label while accumulating score
                new_kind = kind if delta > prev[0] else prev[1]
                scores[tid] = (prev[0] + delta, new_kind)

        cat = self._get_packed_catalog()
        (
            cat_tids,
            cat_recs,
            tok_buf,
            tok_offs,
            tok_lens,
            tok_masks,
            track_tok_start,
            title_buf,
            title_offs,
            title_lens,
            title_masks,
            artist_buf,
            artist_offs,
            artist_lens,
            artist_masks,
            has_non_ascii,
            s3_pack,
            exact_p14,
            phon_p14,
            extra_raw_tok_tracks,
        ) = cat

        # Stage 1: SQLite FTS5 BM25 over exact-folded columns (AND then OR)
        # Zero-false-negative prefix gate: skip SQLite round-trip when any AND token
        # cannot match any indexed prefix in folded_{title,artist,lyrics}.
        exact_clean = [t for t in q_fold.tokens if t and t.isalnum()][:12]
        if exact_clean and all(t[:4] in exact_p14 for t in exact_clean):
            exact_and = " AND ".join(f'"{t}"*' for t in exact_clean)
            for row in self._conn.execute(
                """
                SELECT track_id,
                       bm25(
                           karaoke_tracks_fts,
                           0.0, 4.0, 5.0, 3.5, 1.5, 3.0, 2.0, 1.0
                       ) AS r
                FROM karaoke_tracks_fts
                WHERE karaoke_tracks_fts MATCH ?
                ORDER BY r
                LIMIT ?
                """,
                (
                    f"{{folded_title folded_artist folded_lyrics}} : ({exact_and})",
                    limit * 4,
                ),
            ):
                tid = str(row["track_id"])
                if tid in self._compact:
                    bm = max(0.1, -float(row["r"]))
                    _boost(tid, 55.0 + min(30.0, bm * 4.0), "fts_exact")

        # Stage 2: SQLite FTS5 BM25 over phonetic-folded columns (AND then OR)
        phon_clean = [t for t in q_fold.phonetic_tokens if t and t.isalnum()][:12]
        phon_matchable = [t for t in phon_clean if t[:4] in phon_p14]
        if phon_clean and len(phon_matchable) == len(phon_clean):
            phon_and = " AND ".join(f'"{t}"*' for t in phon_clean)
            for row in self._conn.execute(
                """
                SELECT track_id,
                       bm25(
                           karaoke_tracks_fts,
                           0.0, 4.0, 5.0, 3.5, 1.5, 4.5, 3.0, 1.8
                       ) AS r
                FROM karaoke_tracks_fts
                WHERE karaoke_tracks_fts MATCH ?
                ORDER BY r
                LIMIT ?
                """,
                (
                    "{phonetic_title phonetic_artist phonetic_lyrics} : "
                    f"({phon_and})",
                    limit * 4,
                ),
            ):
                tid = str(row["track_id"])
                if tid in self._compact:
                    bm = max(0.1, -float(row["r"]))
                    _boost(tid, 45.0 + min(25.0, bm * 3.5), "fts_phonetic")

        # Stage 2b: Partial-token OR recall for multi-word queries with 1 typo
        if len(scores) < limit and len(q_fold.phonetic_tokens) >= 2 and phon_matchable:
            phon_or = " OR ".join(f'"{t}"*' for t in phon_matchable)
            for row in self._conn.execute(
                """
                SELECT track_id,
                       bm25(
                           karaoke_tracks_fts,
                           0.0, 4.0, 5.0, 3.5, 1.5, 4.0, 2.5, 1.5
                       ) AS r
                FROM karaoke_tracks_fts
                WHERE karaoke_tracks_fts MATCH ?
                ORDER BY r
                LIMIT ?
                """,
                (
                    f"{{phonetic_title phonetic_artist phonetic_lyrics}} : ({phon_or})",
                    limit * 5,
                ),
            ):
                tid = str(row["track_id"])
                if tid in self._compact:
                    bm = max(0.1, -float(row["r"]))
                    _boost(tid, 16.0 + min(12.0, bm * 2.0), "fts_phonetic")

        # Stage 3 + Stage 4: Spaceless compact phonetic match, title/artist boosts,
        # and bounded Damerau-Levenshtein fuzzy typo fallback (edit dist <= 2).
        q_comp = q_fold.phonetic_compact
        q_toks = q_fold.tokens
        q_ptoks = q_fold.phonetic_tokens
        use_q_comp = bool(q_comp and len(q_comp) >= 3)
        n_qpt = len(q_ptoks)
        inv_qpt = (1.0 / n_qpt) if n_qpt else 0.0

        s3_done = False
        s4_done = False
        all_q_ascii = (
            bool(q_ptoks)
            and not has_non_ascii
            and all(qt.isascii() and len(qt) < 126 for qt in q_ptoks)
            and (not q_comp or (q_comp.isascii() and len(q_comp) < 126))
        )
        if fast.has_c_ext():
            s4_pack = (
                tok_buf,
                tok_offs,
                tok_lens,
                tok_masks,
                track_tok_start,
                title_buf,
                title_offs,
                title_lens,
                title_masks,
                artist_buf,
                artist_offs,
                artist_lens,
                artist_masks,
            )
            sparse = fast.karaoke_stage34_scan_sparse(
                raw_norm.encode("utf-8") if raw_norm else b"",
                q_comp.encode("utf-8") if use_q_comp else b"",
                q_ptoks,
                s3_pack,
                run_s4=all_q_ascii,
                q_comp_s4=q_comp.encode("ascii") if (all_q_ascii and q_comp) else b"",
                s4_pack=s4_pack,
                n_tracks=len(cat_tids),
            )
            if sparse is not None:
                s3_sparse, s4_sparse = sparse
                for idx_t, ex_v, cb_v, ta_v in s3_sparse:
                    tid = cat_tids[idx_t]
                    if ex_v > 0.0:
                        _boost(tid, ex_v, "exact")
                    if cb_v > 0.0:
                        _boost(tid, cb_v, "compact")
                    if ta_v > 0.0:
                        _boost(tid, ta_v, "fts_phonetic")
                s3_done = True
                if s4_sparse is not None:
                    extra_hits: dict[int, float] | None = None
                    if extra_raw_tok_tracks:
                        for qt in q_ptoks:
                            if len(qt) >= 3:
                                trks = extra_raw_tok_tracks.get(qt)
                                if trks is not None:
                                    if extra_hits is None:
                                        extra_hits = {}
                                    for ti in trks:
                                        extra_hits[ti] = extra_hits.get(ti, 0.0) + 1.0
                    seen_s4: set[int] | None = set() if extra_hits else None
                    for idx_t, fh, cb in s4_sparse:
                        if extra_hits is not None:
                            fh += extra_hits.get(idx_t, 0.0)
                            if seen_s4 is not None:
                                seen_s4.add(idx_t)
                        tid = cat_tids[idx_t]
                        if fh > 0.0:
                            ratio = fh * inv_qpt
                            if ratio >= 0.5:
                                _boost(tid, 28.0 * ratio, "fuzzy")
                        if cb > 0.0:
                            _boost(tid, cb, "fuzzy")
                    if extra_hits is not None and seen_s4 is not None:
                        for idx_t, add_fh in extra_hits.items():
                            if idx_t not in seen_s4:
                                ratio = add_fh * inv_qpt
                                if ratio >= 0.5:
                                    _boost(cat_tids[idx_t], 28.0 * ratio, "fuzzy")
                    s4_done = True

        if not s3_done and fast.is_available():
            q_s3_parts: list[bytes] = []
            q_s3_offs: array[int] = array("i")
            q_s3_lens: array[int] = array("i")
            qp_pos = 0
            for qt in q_ptoks:
                qb = qt.encode("utf-8")
                q_s3_parts.append(qb)
                q_s3_offs.append(qp_pos)
                q_s3_lens.append(len(qb))
                qp_pos += len(qb)
            s3_res = fast.karaoke_stage3_catalog_scan(
                raw_norm.encode("utf-8") if raw_norm else b"",
                q_comp.encode("utf-8") if use_q_comp else b"",
                b"".join(q_s3_parts),
                q_s3_offs,
                q_s3_lens,
                s3_pack[0],
                s3_pack[1],
                s3_pack[2],
                s3_pack[3],
                s3_pack[4],
                s3_pack[5],
                s3_pack[6],
                s3_pack[7],
                s3_pack[8],
                s3_pack[9],
                s3_pack[10],
                s3_pack[11],
                s3_pack[12],
                s3_pack[13],
                s3_pack[14],
                s3_pack[15],
                s3_pack[16],
                s3_pack[17],
                s3_pack[18],
                s3_pack[19],
                len(cat_tids),
            )
            if s3_res is not None:
                s3_ex, s3_cb, s3_ta = s3_res
                for idx_t, tid in enumerate(cat_tids):
                    ex_v = s3_ex[idx_t]
                    if ex_v > 0.0:
                        _boost(tid, float(ex_v), "exact")
                    cb_v = s3_cb[idx_t]
                    if cb_v > 0.0:
                        _boost(tid, float(cb_v), "compact")
                    ta_v = s3_ta[idx_t]
                    if ta_v > 0.0:
                        _boost(tid, float(ta_v), "fts_phonetic")
                s3_done = True

        if not s3_done:
            for tid, rec in self._compact.items():
                # Exact raw substring match (native script or exact title)
                if raw_norm and raw_norm in rec.raw_folded:
                    _boost(tid, 32.0, "exact")

                # Compact spaceless match (e.g. "yorunikakeru", "sarangheyo")
                if use_q_comp:
                    if q_comp == rec.title_compact or q_comp == rec.meta_compact:
                        _boost(tid, 75.0, "compact")
                    elif q_comp in rec.title_compact:
                        _boost(tid, 52.0, "compact")
                    elif q_comp in rec.meta_compact:
                        _boost(tid, 44.0, "compact")
                    elif q_comp in rec.lyrics_compact:
                        _boost(tid, 34.0, "compact")

                # Title & artist overlap bonus (no per-track generator allocations)
                if n_qpt:
                    t_hits = 0
                    t_set = rec.title_phon_tokens
                    if t_set:
                        for qt in q_ptoks:
                            if qt in t_set:
                                t_hits += 1
                            else:
                                for tt in t_set:
                                    if tt.startswith(qt):
                                        t_hits += 1
                                        break
                        if t_hits:
                            _boost(tid, 18.0 * (t_hits * inv_qpt), "fts_phonetic")
                    a_hits = 0
                    a_set = rec.artist_phon_tokens
                    if a_set:
                        for qt in q_ptoks:
                            if qt in a_set:
                                a_hits += 1
                            else:
                                for at in a_set:
                                    if at.startswith(qt):
                                        a_hits += 1
                                        break
                        if a_hits:
                            _boost(tid, 14.0 * (a_hits * inv_qpt), "fts_phonetic")

        # Stage 4: Bounded Damerau-Levenshtein fuzzy typo fallback (edit dist <= 2)
        if q_ptoks and not s4_done:
            all_q_ascii = (
                not has_non_ascii
                and all(qt.isascii() and len(qt) < 126 for qt in q_ptoks)
                and (not q_comp or (q_comp.isascii() and len(q_comp) < 126))
            )
            cat_scan = None
            if all_q_ascii and fast.is_available():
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
                    tok_buf,
                    tok_offs,
                    tok_lens,
                    tok_masks,
                    track_tok_start,
                    title_buf,
                    title_offs,
                    title_lens,
                    title_masks,
                    artist_buf,
                    artist_offs,
                    artist_lens,
                    artist_masks,
                    len(cat_tids),
                )
            if cat_scan is not None:
                c_hits, c_cbonus = cat_scan
                q_ptoks_set = frozenset(q_ptoks)
                for idx_t, tid in enumerate(cat_tids):
                    fh = float(c_hits[idx_t])
                    rec = cat_recs[idx_t]
                    if fh < n_qpt and not q_ptoks_set.isdisjoint(rec.all_tokens):
                        # Reconcile exact hit in raw tokens not in phonetic tokens
                        for qt in q_ptoks:
                            if (
                                len(qt) >= 3
                                and qt in rec.all_tokens
                                and qt not in rec.all_phon_tokens
                            ):
                                fh += 1.0
                    if fh > 0.0:
                        ratio = fh * inv_qpt
                        if ratio >= 0.5:
                            _boost(tid, 28.0 * ratio, "fuzzy")
                    cb = float(c_cbonus[idx_t])
                    if cb > 0.0:
                        _boost(tid, cb, "fuzzy")
            else:
                for tid, rec in self._compact.items():
                    if not rec.all_phon_tokens:
                        continue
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
                    if fuzzy_hits > 0.0:
                        ratio = fuzzy_hits * inv_qpt
                        if ratio >= 0.5:
                            _boost(tid, 28.0 * ratio, "fuzzy")
                # Compact spaceless typo fallback (e.g. "yorunikakeu", "saranghyeo")
                if q_comp and 5 <= len(q_comp) <= 28:
                    for tid, rec in self._compact.items():
                        for target_c, bonus in (
                            (rec.title_compact, 38.0),
                            (rec.artist_compact, 24.0),
                        ):
                            if not target_c or abs(len(target_c) - len(q_comp)) > 2:
                                continue
                            d = damerau_levenshtein_bounded(q_comp, target_c, 2)
                            if d <= 2:
                                _boost(tid, bonus - 8.0 * d, "fuzzy")

        if not scores:
            return []

        ranked: list[SearchHit] = []
        for tid, (sc, kind) in scores.items():
            rec = self._compact[tid]
            if rec.track.has_synced:
                sc += 3.0
            ranked.append(
                SearchHit(
                    track=rec.track,
                    score=round(sc, 3),
                    match_kind=kind,
                    snippet=rec.track.title,
                )
            )
        ranked.sort(key=lambda h: (-h.score, h.track.title.casefold()))
        _ = q_toks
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
        resource: str | None = ...,  # type: ignore[assignment]
        ttl_s: float | None = None,
    ) -> None:
        sc = scope or self._default_scope
        self._scopes[sc] = None
        self._scopes.move_to_end(sc)
        while len(self._scopes) > MAX_TRACKED_SCOPES:
            old_sc, _ = self._scopes.popitem(last=False)
            self._gov().cancel_scope(old_sc)
        res = self._resource if resource is ... else resource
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
        self._inflight: dict[str, asyncio.Task[None]] = {}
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

            # Guard against out-of-order late arrival after a newer query superseded seq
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
        self._inflight[scope] = task  # type: ignore[assignment]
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
