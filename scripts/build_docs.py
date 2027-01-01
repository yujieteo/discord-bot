#!/usr/bin/env python3
"""Compile a zero-drift, self-contained interactive documentation site from live code.

Every view in the generated site is a deterministic projection of AST introspection,
``scripts/check_architecture.py``, live offline ``FriendBot`` command registration,
and exhaustive BFS over ``friendbot/vc_arbiter.py``.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import inspect
import json
import logging
import re
import sys
import tempfile
from collections import deque
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from discord import app_commands  # noqa: E402
from discord.ext import commands  # noqa: E402

from friendbot import vc_arbiter  # noqa: E402
from friendbot.app import FriendBot  # noqa: E402
from friendbot.storage import Store  # noqa: E402
from scripts import check_architecture as arch  # noqa: E402

DEFAULT_REPO_URL = "https://github.com/yujieteo/discord-bot"
DEFAULT_REF = "main"
EMBEDDED_DATA_SCRIPT_ID = "capyslop-data"

SUBSYSTEMS: tuple[str, ...] = (
    "Core",
    "Storage",
    "Voice",
    "Music",
    "Karaoke",
    "Games",
    "Search",
    "Math",
    "Capy",
    "UI",
)

LAYER_META: tuple[dict[str, Any], ...] = (
    {
        "layer": 5,
        "code": "L5",
        "name": "Entrypoints & Composition Root",
        "summary": (
            "Process startup, FriendBot cog wiring, Hub, Help, "
            "and Slash command routers."
        ),
    },
    {
        "layer": 4,
        "code": "L4",
        "name": "Discord Cogs",
        "summary": (
            "User-facing feature cogs. Zero cross-cog imports enforced by DAG gate."
        ),
    },
    {
        "layer": 3,
        "code": "L3",
        "name": "UI Views & Feature Coordinators",
        "summary": (
            "Discord Views, Modals, ChannelGovernor, and UI orchestration modules."
        ),
    },
    {
        "layer": 2,
        "code": "L2",
        "name": "Engines, Workers & Typestate Kernels",
        "summary": (
            "Audio mixer, VC arbiter, LLM/Gemini clients, "
            "and Wordle/Math/Karaoke engines."
        ),
    },
    {
        "layer": 1,
        "code": "L1",
        "name": "Persistence & Search Indices",
        "summary": "SQLite schema, FTS5 search store, and typed storage repositories.",
    },
    {
        "layer": 0,
        "code": "L0",
        "name": "Pure Foundations & Config",
        "summary": (
            "Zero-dependency config, limits, speculate governor, "
            "SIMD kernels, and text rules."
        ),
    },
)

EXTRA_RATCHET_LABELS: dict[str, str] = {
    "reexport_shims": "Re-Export Shims (from friendbot.X import Y as Y)",
    "excess_nesting": "Excessive Nesting Functions (> depth 5)",
    "too_many_params": "Functions with >= 6 Parameters",
    "positional_bool_args": "Positional Boolean-Trap Parameters",
    "bloated_classes": "Classes with > 15 Mutable self.* Attrs",
    "discarded_arbiter_effects": "Discarded arbiter.apply() Effects",
    "dynamic_hook_probes": "Dynamic getattr() Cross-Cog Hook Probes",
}


@dataclass(frozen=True, slots=True)
class FlowStepSpec:
    title: str
    file: str
    symbol: str
    role: str
    detail: str


@dataclass(frozen=True, slots=True)
class FlowSpec:
    id: str
    command: str
    title: str
    tagline: str
    duration: str
    subsystem: str
    steps: tuple[FlowStepSpec, ...]


READING_FLOWS: tuple[FlowSpec, ...] = (
    FlowSpec(
        id="play",
        command="?play",
        title="Music Playback, Queue & Audio Mixer",
        tagline=(
            "From a Discord message through ChannelGovernor, yt-dlp resolution, "
            "VC arbitration, and 48 kHz Opus/PCM mixing."
        ),
        duration="2 min",
        subsystem="Music",
        steps=(
            FlowStepSpec(
                title="Message Ingress & Admission",
                file="friendbot/app.py",
                symbol="FriendBot.process_commands",
                role="L5 Composition Root",
                detail=(
                    "Checks channel allowlist, asks ChannelGovernor to "
                    "admit/deduplicate the call, tracks bot cards, and logs usage."
                ),
            ),
            FlowStepSpec(
                title="Command Dispatch (?play)",
                file="friendbot/capy.py",
                symbol="Capy.play",
                role="L4 Cog Entry",
                detail=(
                    "Handles ?play with no args as Capy's play menu or delegates "
                    "queries directly to the wired music.play_track callback."
                ),
            ),
            FlowStepSpec(
                title="Guild Lock & Music Entry",
                file="friendbot/music.py",
                symbol="Music.play_track",
                role="L4 Music Cog",
                detail=(
                    "Parses subcommands (seek, loop, shuffle, chapters, playlists), "
                    "claims VC ownership via VoiceControlBus, and starts resolution."
                ),
            ),
            FlowStepSpec(
                title="Stream Extraction & Disambiguation",
                file="friendbot/music_extract.py",
                symbol="extract_track",
                role="L2 Extraction Engine",
                detail=(
                    "Runs yt-dlp search/extract with candidate scoring, "
                    "disambiguation detection, and stream expiry tracking."
                ),
            ),
            FlowStepSpec(
                title="Queue Loop & Drop Recovery",
                file="friendbot/music_playback_ui.py",
                symbol="run_play_loop",
                role="L3 Playback Coordinator",
                detail=(
                    "Drives sequential track playback, schedules speculative "
                    "next-track prefetch, and resumes premature stream drops."
                ),
            ),
            FlowStepSpec(
                title="Guild Audio Hub & Stereo Bus",
                file="friendbot/voice_hub.py",
                symbol="GuildAudioHub.play_music",
                role="L2 Audio Hub",
                detail=(
                    "Routes music frames into the per-guild VoiceMixer "
                    "(friendbot/voice_bus.py) with TTS ducking and master limiting."
                ),
            ),
        ),
    ),
    FlowSpec(
        id="ask",
        command="?ask",
        title="Capybara LLM Chat & Gemini Fallback",
        tagline=(
            "Persona selection, foreground-first speculation gating, "
            "local llama-server inference, and automatic cloud failover."
        ),
        duration="2 min",
        subsystem="Core",
        steps=(
            FlowStepSpec(
                title="Command Entry & Super Mode Check",
                file="friendbot/ask.py",
                symbol="Ask.ask",
                role="L4 Ask Cog",
                detail=(
                    "Resolves whether the user opted into Super Mode for the guild "
                    "and enters Ask.run_ask."
                ),
            ),
            FlowStepSpec(
                title="Persona, Skills & Context Assembly",
                file="friendbot/ask.py",
                symbol="Ask.run_ask",
                role="L4 Ask Cog",
                detail=(
                    "Routes drawing/dream triggers, extracts reply images in Super "
                    "Mode, builds reply-chain context, and selects a persona."
                ),
            ),
            FlowStepSpec(
                title="Local LLM vs. Gemini Failover",
                file="friendbot/ask_client.py",
                symbol="AskClient.request_with_fallback",
                role="L2 LLM Client",
                detail=(
                    "Calls local LLM_URL first when configured, transparently "
                    "failing over to Gemini when LLM_FALLBACK_GEMINI=1."
                ),
            ),
            FlowStepSpec(
                title="Governor Gate Acquisition",
                file="friendbot/ask_client.py",
                symbol="AskClient.request",
                role="L2 LLM Client",
                detail=(
                    "Acquires the shared llama_cpp resource gate under current task "
                    "priority and records span timings."
                ),
            ),
            FlowStepSpec(
                title="Foreground-First Preemption",
                file="friendbot/speculate.py",
                symbol="PriorityResourceGate.acquire",
                role="L0 Speculation Kernel",
                detail=(
                    "Guarantees interactive user requests immediately preempt "
                    "background speculative jobs without starving foreground traffic."
                ),
            ),
            FlowStepSpec(
                title="Gemini Model Ladder & Cooldowns",
                file="friendbot/gemini_api.py",
                symbol="GeminiApi.generate_text",
                role="L2 Cloud Adapter",
                detail=(
                    "Iterates configured Gemini text models with per-model quota "
                    "cooldowns and structured retry-after parsing."
                ),
            ),
        ),
    ),
    FlowSpec(
        id="karaoke",
        command="?karaoke",
        title="Synced Live VC Karaoke & VC Arbiter",
        tagline=(
            "Version-locked lyric search, exclusive typestate VC ownership, "
            "subprocess stem analysis, and synced teleprompter playback."
        ),
        duration="2 min",
        subsystem="Karaoke",
        steps=(
            FlowStepSpec(
                title="Command Router (?karaoke)",
                file="friendbot/karaoke.py",
                symbol="Karaoke.karaoke_cmd",
                role="L4 Karaoke Cog",
                detail=(
                    "Parses queue/skip/pause/replay/stop controls or kicks off a new "
                    "live VC or text-mode karaoke session."
                ),
            ),
            FlowStepSpec(
                title="Lyric Matching & Launch Mode",
                file="friendbot/karaoke_launch_ui.py",
                symbol="start_karaoke",
                role="L3 Launch Coordinator",
                detail=(
                    "Resolves target VC, loads attached or LRCLIB synced lyrics, "
                    "offers version picker when ambiguous, and branches VC vs. text."
                ),
            ),
            FlowStepSpec(
                title="Asset Prep & VC Session Commit",
                file="friendbot/karaoke_vc_ui.py",
                symbol="prepare_and_start_vc_session",
                role="L3 VC Coordinator",
                detail=(
                    "Downloads stream to 48 kHz WAV, runs pitch/stem pipeline, "
                    "and commits the live karaoke session under the guild lock."
                ),
            ),
            FlowStepSpec(
                title="VC Ownership Claim & Mixer Prep",
                file="friendbot/karaoke_session_ui.py",
                symbol="claim_vc_for_karaoke",
                role="L3 Session Coordinator",
                detail=(
                    "Calls VoiceControlBus.claim_owner(ClaimKaraoke) and switches "
                    "the guild VoiceMixer into karaoke backing/mute mode."
                ),
            ),
            FlowStepSpec(
                title="Typed Bus & Exhaustive Effect Dispatch",
                file="friendbot/vc_arbiter.py",
                symbol="VoiceControlBus.claim_owner",
                role="L2 Typestate Bus",
                detail=(
                    "Runs step_guild_voice(ClaimKaraoke) and executes every emitted "
                    "ArbiterEffect (e.g. StopMusicEffect) via dispatch_effects."
                ),
            ),
            FlowStepSpec(
                title="Exhaustive Arbiter Effect Router",
                file="friendbot/vc_arbiter.py",
                symbol="dispatch_effects",
                role="L2 Typestate Kernel",
                detail=(
                    "Matches every ArbiterEffect with typing.assert_never and "
                    "invokes typed guild_id handlers registered by each voice cog."
                ),
            ),
            FlowStepSpec(
                title="Subprocess Stem & Beat Analysis",
                file="friendbot/karaoke_worker.py",
                symbol="analyze_track",
                role="L2 Media Worker",
                detail=(
                    "Runs external karaoke analysis worker to separate/align vocal "
                    "cues and timing offsets off the Discord event loop."
                ),
            ),
            FlowStepSpec(
                title="Mixed 48 kHz Backing & Vocal Bus",
                file="friendbot/voice_bus.py",
                symbol="VoiceMixer",
                role="L2 Audio Bus",
                detail=(
                    "Blends karaoke backing tracks, vocal pockets, and live TTS "
                    "overlays through a glitch-free stereo limiter."
                ),
            ),
        ),
    ),
    FlowSpec(
        id="wordle",
        command="?wordle",
        title="Optimal Wordle & Absurdle Solver",
        tagline=(
            "Precomputed decision trees, Bayesian opponent tracking, "
            "and native C++ SIMD exact game-tree solving."
        ),
        duration="2 min",
        subsystem="Games",
        steps=(
            FlowStepSpec(
                title="Command & Subcommand Router",
                file="friendbot/wordle.py",
                symbol="Wordle.wordle",
                role="L4 Wordle Cog",
                detail=(
                    "Parses strategy presets (avg, minimax, hard, absurdle, bayes), "
                    "applies guess/pattern steps, or delegates play/analyse."
                ),
            ),
            FlowStepSpec(
                title="Session & Decision Tree Binding",
                file="friendbot/wordle.py",
                symbol="Wordle.new_session",
                role="L4 Wordle Cog",
                detail=(
                    "Selects the matching precomputed optimal tree from WordleBank "
                    "and initializes the Bayesian opponent prior."
                ),
            ),
            FlowStepSpec(
                title="Feedback Candidate Filtering",
                file="friendbot/wordle_engine.py",
                symbol="filter_candidates",
                role="L2 Solver Engine",
                detail=(
                    "Eliminates inconsistent dictionary candidates against "
                    "green/yellow/grey feedback patterns."
                ),
            ),
            FlowStepSpec(
                title="Bayesian Opponent Posterior Update",
                file="friendbot/wordle_engine.py",
                symbol="update_bayes_belief",
                role="L2 Solver Engine",
                detail=(
                    "Reweights candidate opponent policies (honest NYT vs. "
                    "adversarial Absurdle) from observed feedback likelihoods."
                ),
            ),
            FlowStepSpec(
                title="Native C++ SIMD Exact Solver",
                file="friendbot/wordle_exact.py",
                symbol="ExactWordleCache.solve_starter",
                role="L2 Native Accelerator",
                detail=(
                    "Calls libcapywordle via ctypes for exact minimax/average "
                    "starter proofs with two-tier RAM and disk caching."
                ),
            ),
        ),
    ),
    FlowSpec(
        id="tex",
        command="?tex",
        title="Sandboxed Dual-Engine LaTeX & Typst Renderer",
        tagline=(
            "Per-user themes/macros, content-addressed PNG caching, "
            "fast MiTeX+Typst compilation, and full XeLaTeX fallback."
        ),
        duration="2 min",
        subsystem="Math",
        steps=(
            FlowStepSpec(
                title="Command Entry (?tex / ?latex)",
                file="friendbot/search.py",
                symbol="Search.render_latex_cmd",
                role="L4 Search & Math Cog",
                detail=(
                    "Extracts inline math, attached .tex files, or replied messages "
                    "and parses inline theme/font overrides."
                ),
            ),
            FlowStepSpec(
                title="User Style, Macros & Preamble Lookup",
                file="friendbot/search.py",
                symbol="Search.run_math_render",
                role="L4 Search & Math Cog",
                detail=(
                    "Loads the caller's saved MathStyle, custom macros, and "
                    "validated preamble from SQLite before compiling."
                ),
            ),
            FlowStepSpec(
                title="Dual-Engine Pipeline & Cache",
                file="friendbot/math_engine.py",
                symbol="render_math_pipeline",
                role="L2 Math Compiler",
                detail=(
                    "Validates inputs, checks the SHA-256 PNG render cache, and "
                    "picks MiTeX+Typst fast path or XeLaTeX fallback."
                ),
            ),
            FlowStepSpec(
                title="Fast Path: MiTeX + Typst Wrapper",
                file="friendbot/math_typst.py",
                symbol="_build_typst_wrapper_traced",
                role="L2 Typst Backend",
                detail=(
                    "Wraps LaTeX fragments inside MiTeX/Typst templates with "
                    "source-line mapping for ?debug diagnostics."
                ),
            ),
            FlowStepSpec(
                title="Fallback Path: Full XeLaTeX Document",
                file="friendbot/math_xelatex.py",
                symbol="_build_xelatex_doc_traced",
                role="L2 XeLaTeX Backend",
                detail=(
                    "Generates sandboxed XeLaTeX documents for TikZ, commutative "
                    "diagrams, and advanced LaTeX environments."
                ),
            ),
            FlowStepSpec(
                title="Live Toolchain Discovery",
                file="friendbot/math_engine.py",
                symbol="resolve_render_toolchain",
                role="L2 Toolchain Probe",
                detail=(
                    "Locates live typst, xelatex, pdftoppm, pdfinfo, and Nix font "
                    "directories with automatic staleness recovery."
                ),
            ),
        ),
    ),
)

CONFIG_PROFILES: tuple[dict[str, Any], ...] = (
    {
        "id": "nixos_desktop",
        "name": "NixOS Desktop",
        "badge": "Local GPU / Workstation",
        "description": (
            "Local llama-server on 127.0.0.1:8080, Kokoro CPU TTS, "
            "auto-detected local SD-Turbo, and optional Gemini keys."
        ),
        "values": {
            "BOT_PREFIX": "?",
            "BOT_OWNER_NAME": "capyblud",
            "DISCORD_BOT_DB": "~/.local/share/discord-bot/bot.db",
            "ALLOWED_CHANNELS": "none",
            "SUPER_GUILD_IDS": "*",
            "PURGE_TESTER_USER_ID": "0",
            "LLM_URL": "http://127.0.0.1:8080",
            "LLM_FALLBACK_GEMINI": "0",
            "KOKORO_ENABLED": "1",
            "KOKORO_ASSETS": "~/.local/share/kokoro",
            "KOKORO_THREADS": "2",
            "KOKORO_FFMPEG": "ffmpeg",
            "VOICE_FALLBACK_GEMINI": "0",
            "IMAGE_BACKEND": "auto",
            "IMAGE_MODELS": "~/.local/share/discord-bot/models",
            "IMAGE_PORT": "18234",
            "IMAGE_THREADS": "4",
            "IMAGE_SIZE": "256",
            "IMAGE_STEPS": "1",
            "IMAGE_SUPER_SIZE": "384",
            "IMAGE_SUPER_STEPS": "2",
        },
    },
    {
        "id": "oracle_a1",
        "name": "Oracle Ampere A1",
        "badge": "4 OCPU · 24 GB RAM",
        "description": (
            "Always-free ARM64 cloud host: Gemini LLM fallback, "
            "local Kokoro CPU TTS, and local SD-Turbo image worker."
        ),
        "values": {
            "BOT_PREFIX": "?",
            "BOT_OWNER_NAME": "your-name",
            "DISCORD_BOT_DB": "~/.local/share/discord-bot/bot.db",
            "ALLOWED_CHANNELS": "none",
            "SUPER_GUILD_IDS": "*",
            "PURGE_TESTER_USER_ID": "0",
            "LLM_URL": "",
            "LLM_FALLBACK_GEMINI": "1",
            "KOKORO_ENABLED": "1",
            "KOKORO_ASSETS": "~/.local/share/kokoro",
            "KOKORO_THREADS": "2",
            "KOKORO_FFMPEG": "ffmpeg",
            "VOICE_FALLBACK_GEMINI": "1",
            "IMAGE_BACKEND": "local",
            "IMAGE_MODELS": "~/.local/share/discord-bot/models",
            "IMAGE_PORT": "18234",
            "IMAGE_THREADS": "3",
            "IMAGE_SIZE": "256",
            "IMAGE_STEPS": "1",
            "IMAGE_SUPER_SIZE": "384",
            "IMAGE_SUPER_STEPS": "2",
        },
    },
    {
        "id": "oracle_e2_micro",
        "name": "Oracle E2.1.Micro",
        "badge": "1 OCPU · 1 GB RAM",
        "description": (
            "Ultra-lightweight 1 GB RAM cloud host: routes LLM, voice fallback, "
            "and images through Gemini with Kokoro disabled."
        ),
        "values": {
            "BOT_PREFIX": "?",
            "BOT_OWNER_NAME": "your-name",
            "DISCORD_BOT_DB": "~/.local/share/discord-bot/bot.db",
            "ALLOWED_CHANNELS": "none",
            "SUPER_GUILD_IDS": "*",
            "PURGE_TESTER_USER_ID": "0",
            "LLM_URL": "",
            "LLM_FALLBACK_GEMINI": "1",
            "KOKORO_ENABLED": "0",
            "KOKORO_ASSETS": "~/.local/share/kokoro",
            "KOKORO_THREADS": "1",
            "KOKORO_FFMPEG": "ffmpeg",
            "VOICE_FALLBACK_GEMINI": "1",
            "IMAGE_BACKEND": "gemini",
            "IMAGE_MODELS": "~/.local/share/discord-bot/models",
            "IMAGE_PORT": "18234",
            "IMAGE_THREADS": "1",
            "IMAGE_SIZE": "256",
            "IMAGE_STEPS": "1",
            "IMAGE_SUPER_SIZE": "384",
            "IMAGE_SUPER_STEPS": "2",
        },
    },
)


class BrokenSymbolError(ValueError):
    """Raised when a documentation reference points to a missing file or AST symbol."""


@dataclass(frozen=True, slots=True)
class SymbolLocation:
    path: str
    symbol: str
    kind: str
    lineno: int
    end_lineno: int
    signature: str
    docstring: str


class AstIndex:
    """Cached AST parser and symbol resolver rooted at a repository directory."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._trees: dict[str, ast.Module] = {}

    def parse(self, file_rel: str) -> ast.Module:
        if file_rel not in self._trees:
            full = self.root / file_rel
            if not full.is_file():
                raise BrokenSymbolError(f"Missing source file: {file_rel}")
            source = full.read_text(encoding="utf-8")
            self._trees[file_rel] = ast.parse(source, filename=str(full))
        return self._trees[file_rel]

    def resolve(self, file_rel: str, qualname: str) -> SymbolLocation:
        tree = self.parse(file_rel)
        parts = [p for p in qualname.split(".") if p and p != "<locals>"]
        if not parts:
            raise BrokenSymbolError(f"Empty symbol name for {file_rel}")
        node = _find_symbol_in_body(tree.body, parts)
        if node is None:
            raise BrokenSymbolError(f"Symbol not found: {file_rel}::{qualname}")
        lineno = getattr(node, "lineno", 1)
        end_lineno = getattr(node, "end_lineno", lineno) or lineno
        kind, signature, doc = _describe_ast_node(node)
        return SymbolLocation(
            path=file_rel,
            symbol=qualname,
            kind=kind,
            lineno=lineno,
            end_lineno=end_lineno,
            signature=signature,
            docstring=doc,
        )


def _find_symbol_in_body(body: list[ast.stmt], parts: list[str]) -> ast.AST | None:
    target = parts[0]
    rest = parts[1:]
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if stmt.name == target:
                if not rest:
                    return stmt
                return _find_symbol_in_body(stmt.body, rest)
        elif not rest:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == target:
                        return stmt
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == target
            ):
                return stmt
    return None


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args_text = ast.unparse(node.args)
    ret_text = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    sig = f"{prefix}{node.name}({args_text}){ret_text}"
    return sig if len(sig) <= 140 else f"{prefix}{node.name}(...){ret_text}"


def _describe_ast_node(node: ast.AST) -> tuple[str, str, str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        doc = _first_paragraph(ast.get_docstring(node))
        kind = (
            "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
        )
        return kind, _format_func_signature(node), doc
    if isinstance(node, ast.ClassDef):
        doc = _first_paragraph(ast.get_docstring(node))
        bases = ", ".join(ast.unparse(b) for b in node.bases)
        sig = f"class {node.name}({bases})" if bases else f"class {node.name}"
        return "class", sig, doc
    return "constant", ast.unparse(node)[:120], ""


def _first_paragraph(docstring: str | None) -> str:
    if not docstring:
        return ""
    cleaned = docstring.strip()
    parts = re.split(r"\n\s*\n", cleaned, maxsplit=1)
    return " ".join(parts[0].split())


def resolve_symbol(root: Path, file_rel: str, qualname: str) -> SymbolLocation:
    """Resolve ``file_rel::qualname`` via AST; raises BrokenSymbolError on miss."""
    return AstIndex(root).resolve(file_rel, qualname)


def github_file_url(
    repo_url: str,
    ref: str,
    file_rel: str,
    lineno: int | None = None,
    end_lineno: int | None = None,
) -> str:
    base = f"{repo_url.rstrip('/')}/blob/{ref}/{file_rel}"
    if lineno is None:
        return base
    if end_lineno is not None and end_lineno > lineno:
        return f"{base}#L{lineno}-L{end_lineno}"
    return f"{base}#L{lineno}"


def classify_subsystem(module_name: str) -> str:
    if module_name.startswith(("storage", "search_store", "search_ref")):
        return "Storage"
    if module_name.startswith("karaoke"):
        return "Karaoke"
    if module_name.startswith("music"):
        return "Music"
    if module_name.startswith("math_"):
        return "Math"
    if module_name.startswith("search"):
        return "Search"
    if module_name.startswith(
        (
            "capywordle",
            "wordle",
            "cryptic",
            "gameshow",
            "priorities",
            "quip_",
            "minigames",
            "bot_players",
            "capgames",
            "game_text",
            "party_text",
        )
    ):
        return "Games"
    if module_name.startswith(
        (
            "capy",
            "caprules",
            "personas",
            "scenes",
            "engagement",
            "continuity",
            "social_messages",
        )
    ):
        return "Capy"
    if module_name.startswith(
        (
            "tts",
            "voice",
            "vc_",
            "kokoro",
            "speech",
            "autotune",
            "parody",
            "sfx",
            "skit",
            "gemini_live",
        )
    ):
        return "Voice"
    if module_name in {
        "ui",
        "ui_parts",
        "menus",
        "discord_md",
        "hub",
        "help",
    } or module_name.endswith(("_views", "_ui", "_cards")):
        return "UI"
    return "Core"


def _scan_test_suite(root: Path, known_modules: set[str]) -> dict[str, Any]:
    tests_dir = root / "tests"
    by_module: dict[str, set[str]] = {mod: set() for mod in known_modules}
    test_files: list[dict[str, Any]] = []
    total_classes = 0
    total_tests = 0

    if not tests_dir.is_dir():
        return {
            "files": [],
            "by_module": {},
            "total_files": 0,
            "total_classes": 0,
            "total_tests": 0,
        }

    for path in sorted(tests_dir.glob("test_*.py")):
        rel = str(path.relative_to(root))
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        _, imported = arch.extract_imports(path, known_modules)
        stem_mod = path.stem.removeprefix("test_")
        if stem_mod in known_modules:
            imported.add(stem_mod)
        for mod in imported:
            by_module.setdefault(mod, set()).add(rel)

        class_count = 0
        test_count = 0
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    m
                    for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and m.name.startswith("test_")
                ]
                if methods:
                    class_count += 1
                    test_count += len(methods)
            elif isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name.startswith("test_"):
                test_count += 1

        total_classes += class_count
        total_tests += test_count
        test_files.append(
            {
                "name": path.stem,
                "path": rel,
                "loc": len(source.splitlines()),
                "classes": class_count,
                "tests": test_count,
                "covered_modules": sorted(imported),
            }
        )

    return {
        "files": test_files,
        "by_module": {k: sorted(v) for k, v in sorted(by_module.items())},
        "total_files": len(test_files),
        "total_classes": total_classes,
        "total_tests": total_tests,
    }


def _extract_public_symbols(
    tree: ast.Module, file_rel: str, repo_url: str, ref: str
) -> tuple[list[dict[str, Any]], int, int]:
    symbols: list[dict[str, Any]] = []
    public_total = 0
    public_documented = 0
    for node in tree.body:
        if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name.startswith("_"):
            continue
        public_total += 1
        kind, sig, doc = _describe_ast_node(node)
        if doc:
            public_documented += 1
        end_lineno = node.end_lineno or node.lineno
        symbols.append(
            {
                "name": node.name,
                "kind": kind,
                "lineno": node.lineno,
                "end_lineno": end_lineno,
                "signature": sig,
                "docstring": doc,
                "url": github_file_url(
                    repo_url, ref, file_rel, node.lineno, end_lineno
                ),
            }
        )
    return symbols, public_total, public_documented


def build_architecture_section(
    root: Path,
    ast_index: AstIndex,
    snap: arch.Snapshot,
    test_info: dict[str, Any],
    repo_url: str,
    ref: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    discovered = arch.discover_modules(root)
    known = set(discovered)
    outgoing: dict[str, list[str]] = {}
    incoming: dict[str, list[str]] = {m: [] for m in known}

    for mod, path in sorted(discovered.items()):
        _, all_imps = arch.extract_imports(path, known)
        all_imps.discard(mod)
        outs = sorted(all_imps)
        outgoing[mod] = outs
        for dst in outs:
            incoming[dst].append(mod)

    modules_list: list[dict[str, Any]] = []
    layer_doc_stats: dict[int, dict[str, int]] = {
        i: {
            "modules": 0,
            "documented_modules": 0,
            "public_symbols": 0,
            "documented_symbols": 0,
        }
        for i in range(6)
    }

    for mod, path in sorted(discovered.items()):
        rel = str(path.relative_to(root))
        tree = ast_index.parse(rel)
        mod_doc = _first_paragraph(ast.get_docstring(tree))
        layer = arch.layer_of(mod)
        layer_num = -1 if layer is None else layer
        metrics_dict = asdict(snap.files[rel])
        symbols, pub_total, pub_doc = _extract_public_symbols(tree, rel, repo_url, ref)

        if layer_num in layer_doc_stats:
            st = layer_doc_stats[layer_num]
            st["modules"] += 1
            if mod_doc:
                st["documented_modules"] += 1
            st["public_symbols"] += pub_total
            st["documented_symbols"] += pub_doc

        test_paths = test_info["by_module"].get(mod, [])
        modules_list.append(
            {
                "name": mod,
                "path": rel,
                "layer": layer_num,
                "subsystem": classify_subsystem(mod),
                "loc": snap.raw_loc.get(rel, 0),
                "docstring": mod_doc,
                "public_symbols": symbols,
                "imports": outgoing[mod],
                "dependents": sorted(incoming[mod]),
                "test_modules": [
                    {
                        "name": Path(tp).stem,
                        "path": tp,
                        "url": github_file_url(repo_url, ref, tp),
                    }
                    for tp in test_paths
                ],
                "metrics": metrics_dict,
                "url": github_file_url(repo_url, ref, rel),
            }
        )

    architecture_payload = {
        "layers": list(LAYER_META),
        "subsystems": list(SUBSYSTEMS),
        "modules": modules_list,
        "edges": [
            {"from": src, "to": dst}
            for src, dsts in sorted(outgoing.items())
            for dst in dsts
        ],
    }

    doc_coverage = {
        "total_modules": sum(v["modules"] for v in layer_doc_stats.values()),
        "documented_modules": sum(
            v["documented_modules"] for v in layer_doc_stats.values()
        ),
        "total_public_symbols": sum(
            v["public_symbols"] for v in layer_doc_stats.values()
        ),
        "documented_public_symbols": sum(
            v["documented_symbols"] for v in layer_doc_stats.values()
        ),
        "by_layer": [
            {"layer": idx, "code": f"L{idx}", **layer_doc_stats[idx]}
            for idx in range(5, -1, -1)
        ],
    }
    return architecture_payload, doc_coverage


def build_reading_guide(
    ast_index: AstIndex, repo_url: str, ref: str
) -> list[dict[str, Any]]:
    flows_out: list[dict[str, Any]] = []
    for flow in READING_FLOWS:
        steps_out: list[dict[str, Any]] = []
        for idx, step in enumerate(flow.steps, start=1):
            loc = ast_index.resolve(step.file, step.symbol)
            steps_out.append(
                {
                    "index": idx,
                    "title": step.title,
                    "role": step.role,
                    "detail": step.detail,
                    "file": loc.path,
                    "symbol": loc.symbol,
                    "kind": loc.kind,
                    "lineno": loc.lineno,
                    "end_lineno": loc.end_lineno,
                    "signature": loc.signature,
                    "docstring": loc.docstring,
                    "url": github_file_url(
                        repo_url, ref, loc.path, loc.lineno, loc.end_lineno
                    ),
                }
            )
        flows_out.append(
            {
                "id": flow.id,
                "command": flow.command,
                "title": flow.title,
                "tagline": flow.tagline,
                "duration": flow.duration,
                "subsystem": flow.subsystem,
                "steps": steps_out,
            }
        )
    return flows_out


def _module_to_rel_path(root: Path, mod_name: str) -> str | None:
    if mod_name == "bot":
        return "bot.py" if (root / "bot.py").is_file() else None
    if mod_name.startswith("friendbot."):
        stem = mod_name.split(".", 1)[1].replace(".", "/")
        rel = f"friendbot/{stem}.py"
        return rel if (root / rel).is_file() else None
    return None


def _resolve_callback_location(
    root: Path,
    ast_index: AstIndex,
    callback: Any,
    repo_url: str,
    ref: str,
    *,
    fallback_file: str | None = None,
    fallback_symbol: str | None = None,
) -> dict[str, Any]:
    unwrapped = inspect.unwrap(callback)
    mod_name = getattr(unwrapped, "__module__", "")
    qualname = getattr(unwrapped, "__qualname__", "")
    file_rel = _module_to_rel_path(root, mod_name)
    if file_rel is None and fallback_file is not None and fallback_symbol is not None:
        loc = ast_index.resolve(fallback_file, fallback_symbol)
        return {
            "module": fallback_file.removesuffix(".py").replace("/", "."),
            "file": loc.path,
            "symbol": loc.symbol,
            "lineno": loc.lineno,
            "end_lineno": loc.end_lineno,
            "url": github_file_url(repo_url, ref, loc.path, loc.lineno, loc.end_lineno),
        }
    if file_rel is not None and qualname:
        loc = ast_index.resolve(file_rel, qualname)
        return {
            "module": mod_name,
            "file": loc.path,
            "symbol": loc.symbol,
            "lineno": loc.lineno,
            "end_lineno": loc.end_lineno,
            "url": github_file_url(repo_url, ref, loc.path, loc.lineno, loc.end_lineno),
        }
    raise BrokenSymbolError(
        f"Could not resolve command callback {mod_name}::{qualname}"
    )


def _extract_prefix_params(
    cmd: commands.Command[Any, ..., Any],
) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for name, param in cmd.clean_params.items():
        has_default = param.default is not inspect.Parameter.empty
        default_repr = repr(param.default) if has_default else None
        params.append(
            {
                "name": name,
                "required": not has_default,
                "default": default_repr,
                "description": "",
                "choices": [],
            }
        )
    return params


def _extract_slash_params(
    cmd: app_commands.Command[Any, ..., Any],
) -> list[dict[str, Any]]:
    params: list[dict[str, Any]] = []
    for param in cmd.parameters:
        default_val = None
        if not param.required and param.default is not inspect.Parameter.empty:
            default_val = repr(param.default)
        params.append(
            {
                "name": param.display_name,
                "required": bool(param.required),
                "default": default_val,
                "description": param.description or "",
                "choices": [ch.name for ch in param.choices],
            }
        )
    return params


async def _collect_live_commands(
    root: Path, ast_index: AstIndex, repo_url: str, ref: str
) -> dict[str, Any]:
    prev_level = logging.root.level
    logging.disable(logging.CRITICAL)
    bot = FriendBot(Store(":memory:"))
    try:
        await bot.setup_hook()
        cogs = sorted(bot.cogs.keys())
        prefix_entries: list[dict[str, Any]] = []
        for cmd in sorted(bot.commands, key=lambda c: c.qualified_name):
            is_help = cmd.qualified_name == "help"
            src = _resolve_callback_location(
                root,
                ast_index,
                cmd.callback,
                repo_url,
                ref,
                fallback_file="friendbot/help.py" if is_help else None,
                fallback_symbol="Help" if is_help else None,
            )
            subcommands: list[dict[str, Any]] = []
            if isinstance(cmd, commands.Group):
                for sub in sorted(cmd.commands, key=lambda s: s.qualified_name):
                    sub_src = _resolve_callback_location(
                        root, ast_index, sub.callback, repo_url, ref
                    )
                    sub_usage = f"?{sub.qualified_name} {sub.signature}".strip()
                    subcommands.append(
                        {
                            "name": sub.qualified_name,
                            "aliases": sorted(sub.aliases),
                            "usage": sub_usage,
                            "help": (sub.help or sub.brief or "").strip(),
                            "source": sub_src,
                        }
                    )
            usage = f"?{cmd.qualified_name} {cmd.signature}".strip()
            mod_stem = Path(src["file"]).stem
            prefix_entries.append(
                {
                    "name": cmd.name,
                    "qualified_name": cmd.qualified_name,
                    "kind": "prefix",
                    "cog": cmd.cog_name or "Help",
                    "subsystem": classify_subsystem(mod_stem),
                    "aliases": sorted(cmd.aliases),
                    "signature": cmd.signature,
                    "usage": usage,
                    "brief": (cmd.brief or "").strip(),
                    "help": (cmd.help or cmd.brief or "").strip(),
                    "parameters": _extract_prefix_params(cmd),
                    "subcommands": subcommands,
                    "source": src,
                }
            )

        slash_entries: list[dict[str, Any]] = []
        for sc in sorted(bot.tree.get_commands(), key=lambda c: c.qualified_name):
            if isinstance(sc, app_commands.Group):
                for sub in sorted(sc.commands, key=lambda s: s.qualified_name):
                    if isinstance(sub, app_commands.Command):
                        src = _resolve_callback_location(
                            root, ast_index, sub.callback, repo_url, ref
                        )
                        slash_entries.append(
                            {
                                "name": sub.name,
                                "qualified_name": sub.qualified_name,
                                "kind": "slash_subcommand",
                                "group": sc.name,
                                "description": (sub.description or "").strip(),
                                "parameters": _extract_slash_params(sub),
                                "source": src,
                            }
                        )
            elif isinstance(sc, app_commands.Command):
                src = _resolve_callback_location(
                    root, ast_index, sc.callback, repo_url, ref
                )
                slash_entries.append(
                    {
                        "name": sc.name,
                        "qualified_name": sc.qualified_name,
                        "kind": "slash",
                        "group": "",
                        "description": (sc.description or "").strip(),
                        "parameters": _extract_slash_params(sc),
                        "source": src,
                    }
                )
            elif isinstance(sc, app_commands.ContextMenu):
                src = _resolve_callback_location(
                    root, ast_index, sc.callback, repo_url, ref
                )
                slash_entries.append(
                    {
                        "name": sc.name,
                        "qualified_name": sc.qualified_name,
                        "kind": "context_menu",
                        "group": "",
                        "description": f"Message/User context menu ({sc.type.name}).",
                        "parameters": [],
                        "source": src,
                    }
                )
    finally:
        await bot.close()
        logging.disable(logging.NOTSET)
        logging.root.setLevel(prev_level)

    return {
        "cogs": cogs,
        "prefix": prefix_entries,
        "slash": slash_entries,
    }


def build_commands_section(
    root: Path, ast_index: AstIndex, repo_url: str, ref: str
) -> dict[str, Any]:
    return asyncio.run(_collect_live_commands(root, ast_index, repo_url, ref))


def _guild_voice_state_id(state: vc_arbiter.GuildVoiceState) -> str:
    match state:
        case vc_arbiter.Disconnected():
            return "Disconnected"
        case vc_arbiter.IdleInVC():
            return "IdleInVC"
        case vc_arbiter.MusicOwned(paused=False):
            return "MusicOwned(playing)"
        case vc_arbiter.MusicOwned(paused=True):
            return "MusicOwned(paused)"
        case vc_arbiter.KaraokeOwned(paused=False):
            return "KaraokeOwned(playing)"
        case vc_arbiter.KaraokeOwned(paused=True):
            return "KaraokeOwned(paused)"
        case vc_arbiter.GameShowOwned():
            return "GameShowOwned"


def _guild_voice_state_meta(state: vc_arbiter.GuildVoiceState) -> dict[str, Any]:
    sid = _guild_voice_state_id(state)
    owner = vc_arbiter.owner_of(state) or "none"
    cls_name = type(state).__name__
    return {
        "id": sid,
        "class_name": cls_name,
        "owner": owner,
        "paused": bool(getattr(state, "paused", False)),
        "repr": repr(state),
        "doc": _first_paragraph(type(state).__doc__),
    }


def _worker_state_id(state: vc_arbiter.WorkerState) -> str:
    match state:
        case vc_arbiter.WorkerStopped():
            return "WorkerStopped"
        case vc_arbiter.WorkerStarting(generation=g):
            return f"WorkerStarting(gen={g})"
        case vc_arbiter.WorkerReady(generation=g):
            return f"WorkerReady(gen={g})"


def _format_effect(effect: vc_arbiter.ArbiterEffect | vc_arbiter.WorkerEffect) -> str:
    name = type(effect).__name__
    gen = getattr(effect, "generation", None)
    return f"{name}(gen={gen})" if gen is not None else name


def build_state_machines_section(
    ast_index: AstIndex, repo_url: str, ref: str
) -> dict[str, Any]:
    channel_id = 1001
    gv_events: tuple[tuple[str, str, vc_arbiter.GuildVoiceEvent], ...] = (
        ("ConnectVC", "Connect or move VC channel", vc_arbiter.ConnectVC(channel_id)),
        (
            "ClaimMusic",
            "Claim exclusive Music ownership",
            vc_arbiter.ClaimMusic(channel_id),
        ),
        (
            "ClaimKaraoke",
            "Claim exclusive Karaoke ownership",
            vc_arbiter.ClaimKaraoke(channel_id),
        ),
        (
            "ClaimGameShow",
            "Claim exclusive GameShow ownership",
            vc_arbiter.ClaimGameShow(channel_id, mode="trivia"),
        ),
        (
            "ReleaseOwner(music)",
            "Release Music ownership",
            vc_arbiter.ReleaseOwner("music"),
        ),
        (
            "ReleaseOwner(karaoke)",
            "Release Karaoke ownership",
            vc_arbiter.ReleaseOwner("karaoke"),
        ),
        (
            "ReleaseOwner(gameshow)",
            "Release GameShow ownership",
            vc_arbiter.ReleaseOwner("gameshow"),
        ),
        (
            "SetOwnerPaused(music, True)",
            "Pause active Music session",
            vc_arbiter.SetOwnerPaused("music", True),
        ),
        (
            "SetOwnerPaused(music, False)",
            "Resume paused Music session",
            vc_arbiter.SetOwnerPaused("music", False),
        ),
        (
            "SetOwnerPaused(karaoke, True)",
            "Pause active Karaoke session",
            vc_arbiter.SetOwnerPaused("karaoke", True),
        ),
        (
            "SetOwnerPaused(karaoke, False)",
            "Resume paused Karaoke session",
            vc_arbiter.SetOwnerPaused("karaoke", False),
        ),
        (
            "TtsIdleTimeout",
            "TTS idle disconnect timer fires",
            vc_arbiter.TtsIdleTimeout(),
        ),
        (
            "VoiceChannelEmpty",
            "All humans left the voice channel",
            vc_arbiter.VoiceChannelEmpty(),
        ),
        (
            "BotDisconnected",
            "Discord forcibly disconnected the bot",
            vc_arbiter.BotDisconnected(),
        ),
        (
            "BotMovedToEmpty",
            "Bot moved into an empty voice channel",
            vc_arbiter.BotMovedToEmpty(channel_id),
        ),
    )

    gv_init: vc_arbiter.GuildVoiceState = vc_arbiter.Disconnected()
    gv_seen: dict[str, vc_arbiter.GuildVoiceState] = {
        _guild_voice_state_id(gv_init): gv_init
    }
    gv_queue: deque[vc_arbiter.GuildVoiceState] = deque([gv_init])
    gv_transitions: list[dict[str, Any]] = []

    while gv_queue:
        cur = gv_queue.popleft()
        cur_id = _guild_voice_state_id(cur)
        for ev_id, ev_desc, ev_obj in gv_events:
            nxt, effects = vc_arbiter.step_guild_voice(cur, ev_obj)
            nxt_id = _guild_voice_state_id(nxt)
            if nxt_id not in gv_seen:
                gv_seen[nxt_id] = nxt
                gv_queue.append(nxt)
            gv_transitions.append(
                {
                    "from": cur_id,
                    "event": ev_id,
                    "event_description": ev_desc,
                    "to": nxt_id,
                    "effects": [_format_effect(eff) for eff in effects],
                    "changed": cur_id != nxt_id or bool(effects),
                }
            )

    gv_state_order = [
        "Disconnected",
        "IdleInVC",
        "MusicOwned(playing)",
        "MusicOwned(paused)",
        "KaraokeOwned(playing)",
        "KaraokeOwned(paused)",
        "GameShowOwned",
    ]
    gv_ordered_ids = [s for s in gv_state_order if s in gv_seen] + sorted(
        s for s in gv_seen if s not in gv_state_order
    )
    gv_transitions.sort(key=lambda t: (gv_ordered_ids.index(t["from"]), t["event"]))

    w_init: vc_arbiter.WorkerState = vc_arbiter.WorkerStopped()
    w_seen: dict[str, vc_arbiter.WorkerState] = {_worker_state_id(w_init): w_init}
    w_queue: deque[vc_arbiter.WorkerState] = deque([w_init])
    w_transitions: list[dict[str, Any]] = []
    w_event_specs: tuple[tuple[str, str], ...] = (
        ("WorkerStartRequested", "Request subprocess spawn when stopped"),
        ("WorkerBecameReady(cur)", "Worker signalled readiness for current generation"),
        ("WorkerBecameReady(stale)", "Late readiness from stale generation (gen=0)"),
        (
            "WorkerStartCancelledOrTimedOut(cur)",
            "Startup cancelled or timed out for current generation",
        ),
        ("WorkerProcessExited(cur)", "Current subprocess exited unexpectedly"),
        ("WorkerProcessExited(stale)", "Stale subprocess exit notice (gen=0)"),
        ("WorkerStopRequested", "Explicit shutdown requested"),
    )

    while w_queue:
        cur = w_queue.popleft()
        cur_id = _worker_state_id(cur)
        cur_gen = getattr(cur, "generation", 1)
        concrete_events: tuple[tuple[str, str, vc_arbiter.WorkerEvent], ...] = (
            (
                "WorkerStartRequested",
                w_event_specs[0][1],
                vc_arbiter.WorkerStartRequested(),
            ),
            (
                "WorkerBecameReady(cur)",
                w_event_specs[1][1],
                vc_arbiter.WorkerBecameReady(cur_gen),
            ),
            (
                "WorkerBecameReady(stale)",
                w_event_specs[2][1],
                vc_arbiter.WorkerBecameReady(0),
            ),
            (
                "WorkerStartCancelledOrTimedOut(cur)",
                w_event_specs[3][1],
                vc_arbiter.WorkerStartCancelledOrTimedOut(cur_gen),
            ),
            (
                "WorkerProcessExited(cur)",
                w_event_specs[4][1],
                vc_arbiter.WorkerProcessExited(cur_gen),
            ),
            (
                "WorkerProcessExited(stale)",
                w_event_specs[5][1],
                vc_arbiter.WorkerProcessExited(0),
            ),
            (
                "WorkerStopRequested",
                w_event_specs[6][1],
                vc_arbiter.WorkerStopRequested(),
            ),
        )
        for ev_id, ev_desc, ev_obj in concrete_events:
            nxt, effects = vc_arbiter.step_worker(cur, ev_obj, next_generation=1)
            nxt_id = _worker_state_id(nxt)
            if nxt_id not in w_seen:
                w_seen[nxt_id] = nxt
                w_queue.append(nxt)
            w_transitions.append(
                {
                    "from": cur_id,
                    "event": ev_id,
                    "event_description": ev_desc,
                    "to": nxt_id,
                    "effects": [_format_effect(eff) for eff in effects],
                    "changed": cur_id != nxt_id or bool(effects),
                }
            )

    w_state_order = ["WorkerStopped", "WorkerStarting(gen=1)", "WorkerReady(gen=1)"]
    w_ordered_ids = [s for s in w_state_order if s in w_seen] + sorted(
        s for s in w_seen if s not in w_state_order
    )
    w_transitions.sort(key=lambda t: (w_ordered_ids.index(t["from"]), t["event"]))

    gv_loc = ast_index.resolve("friendbot/vc_arbiter.py", "step_guild_voice")
    w_loc = ast_index.resolve("friendbot/vc_arbiter.py", "step_worker")

    return {
        "guild_voice": {
            "id": "guild_voice",
            "name": "Guild Voice Arbiter",
            "function": "step_guild_voice",
            "initial_state": "Disconnected",
            "source_url": github_file_url(
                repo_url, ref, gv_loc.path, gv_loc.lineno, gv_loc.end_lineno
            ),
            "source_label": f"{gv_loc.path}#L{gv_loc.lineno}-L{gv_loc.end_lineno}",
            "states": [_guild_voice_state_meta(gv_seen[sid]) for sid in gv_ordered_ids],
            "events": [{"id": eid, "description": desc} for eid, desc, _ in gv_events],
            "transitions": gv_transitions,
        },
        "worker": {
            "id": "worker",
            "name": "Managed Subprocess Worker",
            "function": "step_worker",
            "initial_state": "WorkerStopped",
            "source_url": github_file_url(
                repo_url, ref, w_loc.path, w_loc.lineno, w_loc.end_lineno
            ),
            "source_label": f"{w_loc.path}#L{w_loc.lineno}-L{w_loc.end_lineno}",
            "states": [
                {
                    "id": sid,
                    "class_name": type(w_seen[sid]).__name__,
                    "owner": "worker",
                    "paused": False,
                    "repr": repr(w_seen[sid]),
                    "doc": _first_paragraph(type(w_seen[sid]).__doc__),
                }
                for sid in w_ordered_ids
            ],
            "events": [{"id": eid, "description": desc} for eid, desc in w_event_specs],
            "transitions": w_transitions,
        },
    }


def _eval_config_expr(node: ast.AST, constants: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id]
    return None


def _parse_config_ast(
    ast_index: AstIndex, repo_url: str, ref: str
) -> dict[str, dict[str, Any]]:
    file_rel = "friendbot/config.py"
    tree = ast_index.parse(file_rel)
    constants: dict[str, Any] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name) and isinstance(stmt.value, ast.Constant):
                constants[tgt.id] = stmt.value.value

    vars_info: dict[str, dict[str, Any]] = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.FunctionDef) or stmt.name.startswith("_"):
            continue
        if stmt.name in {"env_flag", "env_int", "default_worker_threads"}:
            continue
        end_lineno = stmt.end_lineno or stmt.lineno
        fn_url = github_file_url(repo_url, ref, file_rel, stmt.lineno, end_lineno)
        found_vars: list[tuple[str, str, Any, int | None, int | None, list[str]]] = []

        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call):
                fn_name = (
                    sub.func.id
                    if isinstance(sub.func, ast.Name)
                    else sub.func.attr
                    if isinstance(sub.func, ast.Attribute)
                    else ""
                )
                if fn_name == "env_flag" and sub.args:
                    vname = _eval_config_expr(sub.args[0], constants)
                    if isinstance(vname, str):
                        default = False
                        for kw in sub.keywords:
                            if kw.arg == "default":
                                val = _eval_config_expr(kw.value, constants)
                                if isinstance(val, bool):
                                    default = val
                        found_vars.append(
                            (
                                vname,
                                "bool",
                                "1" if default else "0",
                                None,
                                None,
                                ["0", "1"],
                            )
                        )
                elif fn_name == "env_int" and len(sub.args) >= 2:
                    vname = _eval_config_expr(sub.args[0], constants)
                    vdef = _eval_config_expr(sub.args[1], constants)
                    if isinstance(vname, str):
                        vmin = None
                        vmax = None
                        for kw in sub.keywords:
                            if kw.arg == "minimum":
                                vmin = _eval_config_expr(kw.value, constants)
                            elif kw.arg == "maximum":
                                vmax = _eval_config_expr(kw.value, constants)
                        found_vars.append(
                            (
                                vname,
                                "int",
                                str(vdef) if vdef is not None else "",
                                vmin if isinstance(vmin, int) else None,
                                vmax if isinstance(vmax, int) else None,
                                [],
                            )
                        )
                elif fn_name == "default_worker_threads" and sub.args:
                    vname = _eval_config_expr(sub.args[0], constants)
                    if isinstance(vname, str):
                        found_vars.append((vname, "int", "2", 1, 8, []))
                elif (
                    isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Attribute)
                    and sub.func.value.attr == "environ"
                    and sub.args
                ):
                    vname = _eval_config_expr(sub.args[0], constants)
                    if isinstance(vname, str):
                        vtype = "string"
                        default_val = ""
                        choices: list[str] = []
                        if stmt.name == "image_backend":
                            vtype = "enum"
                            default_val = "auto"
                            choices = ["auto", "local", "gemini", "off"]
                        elif stmt.name == "image_threads":
                            vtype = "int"
                        elif stmt.name.endswith(("_path", "_assets", "_dir")):
                            vtype = "path"
                        found_vars.append(
                            (vname, vtype, default_val, None, None, choices)
                        )
            elif (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Attribute)
                and sub.value.attr == "environ"
            ):
                vname = _eval_config_expr(sub.slice, constants)
                if isinstance(vname, str):
                    found_vars.append((vname, "string", "", None, None, []))

        fallback_const = None
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Name)
                and sub.id.startswith("DEFAULT_")
                and sub.id in constants
            ):
                fallback_const = str(constants[sub.id])
                break

        for vname, vtype, vdef, vmin, vmax, choices in found_vars:
            if vname in vars_info:
                continue
            resolved_default = vdef if vdef != "" else (fallback_const or "")
            if vname == "YTDLP_BIN" and not resolved_default:
                resolved_default = "yt-dlp"
            elif vname in {"KOKORO_FFMPEG", "FFMPEG_BIN"} and not resolved_default:
                resolved_default = "ffmpeg"
            vars_info[vname] = {
                "name": vname,
                "type": vtype,
                "default": resolved_default,
                "minimum": vmin,
                "maximum": vmax,
                "choices": choices,
                "config_function": stmt.name,
                "source_label": f"{file_rel}#L{stmt.lineno}-L{end_lineno}",
                "source_url": fn_url,
            }
    return vars_info


def _parse_env_example(root: Path, repo_url: str, ref: str) -> list[dict[str, Any]]:
    file_rel = "deploy/oracle/.env.example"
    path = root / file_rel
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    section = "General"
    pending_comments: list[str] = []
    entries: list[dict[str, Any]] = []
    section_re = re.compile(r"^#\s*[─-]+\s*(.+?)\s*[─-]+\s*$")
    active_kv_re = re.compile(r"^([A-Z][A-Z0-9_]+)=(.*)$")
    comment_kv_re = re.compile(r"^#\s*([A-Z][A-Z0-9_]+)=(.*)$")

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if not stripped:
            pending_comments.clear()
            continue
        sec_m = section_re.match(stripped)
        if sec_m:
            section = sec_m.group(1).strip()
            pending_comments.clear()
            continue
        act_m = active_kv_re.match(stripped)
        if act_m:
            key, val = act_m.group(1), act_m.group(2).strip()
            entries.append(
                {
                    "name": key,
                    "example_value": val,
                    "enabled_in_example": True,
                    "section": section,
                    "description": " ".join(pending_comments).strip(),
                    "example_line": idx,
                    "example_url": github_file_url(repo_url, ref, file_rel, idx),
                }
            )
            pending_comments.clear()
            continue
        com_m = comment_kv_re.match(stripped)
        if com_m:
            key, val = com_m.group(1), com_m.group(2).strip()
            entries.append(
                {
                    "name": key,
                    "example_value": val,
                    "enabled_in_example": False,
                    "section": section,
                    "description": " ".join(pending_comments).strip(),
                    "example_line": idx,
                    "example_url": github_file_url(repo_url, ref, file_rel, idx),
                }
            )
            continue
        if stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            if text and not text.startswith("Copy to "):
                pending_comments.append(text)
    return entries


def build_config_section(
    root: Path, ast_index: AstIndex, repo_url: str, ref: str
) -> dict[str, Any]:
    ast_vars = _parse_config_ast(ast_index, repo_url, ref)
    example_entries = _parse_env_example(root, repo_url, ref)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    for ex in example_entries:
        name = ex["name"]
        if name in seen:
            continue
        seen.add(name)
        meta = ast_vars.get(name)
        is_secret = any(
            tok in name for tok in ("TOKEN", "API_KEY", "ACCESS_KEY", "SECRET_KEY")
        )
        vtype = meta["type"] if meta else ("secret" if is_secret else "string")
        if is_secret:
            vtype = "secret"
        merged.append(
            {
                "name": name,
                "section": ex["section"],
                "type": vtype,
                "default": meta["default"] if meta else ex["example_value"],
                "example_value": ex["example_value"],
                "enabled_by_default": ex["enabled_in_example"],
                "minimum": meta["minimum"] if meta else None,
                "maximum": meta["maximum"] if meta else None,
                "choices": meta["choices"] if meta else [],
                "description": ex["description"]
                or (
                    f"Parsed by friendbot.config.{meta['config_function']}()."
                    if meta
                    else "Optional deployment environment variable."
                ),
                "config_function": meta["config_function"] if meta else None,
                "source_label": meta["source_label"]
                if meta
                else f"deploy/oracle/.env.example#L{ex['example_line']}",
                "source_url": meta["source_url"] if meta else ex["example_url"],
            }
        )

    for name, meta in sorted(ast_vars.items()):
        if name in seen:
            continue
        seen.add(name)
        merged.append(
            {
                "name": name,
                "section": "Additional Config (friendbot/config.py)",
                "type": meta["type"],
                "default": meta["default"],
                "example_value": meta["default"],
                "enabled_by_default": False,
                "minimum": meta["minimum"],
                "maximum": meta["maximum"],
                "choices": meta["choices"],
                "description": f"Read by friendbot.config.{meta['config_function']}().",
                "config_function": meta["config_function"],
                "source_label": meta["source_label"],
                "source_url": meta["source_url"],
            }
        )

    sections = list(dict.fromkeys(v["section"] for v in merged))
    return {
        "profiles": list(CONFIG_PROFILES),
        "sections": sections,
        "variables": merged,
    }


def _parse_ci_gates(root: Path, repo_url: str, ref: str) -> list[dict[str, Any]]:
    wf_rel = ".github/workflows/checks.yml"
    wf_path = root / wf_rel
    if not wf_path.is_file():
        return []
    text = wf_path.read_text(encoding="utf-8")
    gates: list[dict[str, Any]] = []
    candidates = (
        ("ruff check", "Ruff Lint", "Zero lint warnings across Python files."),
        (
            "ruff format --check",
            "Ruff Format",
            "Deterministic formatting verified in CI.",
        ),
        (
            "basedpyright --pythonpath",
            "Basedpyright Typecheck",
            "Standard mode with failOnWarnings=true and import cycle ban.",
        ),
        (
            "bench_linguistics.py --check",
            "Linguistic & Conlang Gate",
            "Deterministic linguistic and conlang quality benchmark check.",
        ),
        (
            "check_architecture.py --check",
            "Architecture & Slop Gate",
            "6-layer DAG, reachability, zero-tolerance invariants, and ratchets.",
        ),
        (
            "doctest friendbot/vc_arbiter.py",
            "VC Arbiter Doctests",
            "Executable doctests verifying typestate transitions and bus dispatch.",
        ),
        (
            "build_docs.py --check",
            "Zero-Drift Docs Gate",
            "Deterministic dual-build SHA-256 and AST symbol link verification.",
        ),
        (
            "libcapyfast",
            "Native SIMD Kernels",
            "Verifies compiled libcapyfast and libcapywordle ISA availability.",
        ),
        (
            "run_tests_parallel.py",
            "Parallel Unit Test Suite",
            "Full offline unit test execution across all feature modules.",
        ),
    )
    lines = text.splitlines()
    for needle, title, summary in candidates:
        for idx, line in enumerate(lines, start=1):
            if needle in line:
                gates.append(
                    {
                        "name": title,
                        "command": line.strip().rstrip("&").strip(),
                        "summary": summary,
                        "url": github_file_url(repo_url, ref, wf_rel, idx),
                        "source_label": f"{wf_rel}#L{idx}",
                    }
                )
                break
    return gates


def build_verification_section(
    root: Path,
    snap: arch.Snapshot,
    doc_coverage: dict[str, Any],
    test_info: dict[str, Any],
    repo_url: str,
    ref: str,
) -> dict[str, Any]:
    baseline_path = root / ".arch-baseline.json"
    base_files: dict[str, arch.FileMetrics] = {}
    base_dag: list[str] = []
    if baseline_path.is_file():
        base_files, base_dag = arch.load_baseline(baseline_path)

    total_comments = sum(m.comments for m in snap.files.values())
    total_ignores = sum(m.type_ignores for m in snap.files.values())
    total_long_funcs = sum(m.long_functions for m in snap.files.values())
    total_discarded_effects = sum(
        int(getattr(m, "discarded_arbiter_effects", 0)) for m in snap.files.values()
    )
    total_dynamic_probes = sum(
        int(getattr(m, "dynamic_hook_probes", 0)) for m in snap.files.values()
    )
    total_any = sum(m.any_refs for m in snap.files.values())
    files_over_700 = sum(1 for m in snap.files.values() if m.over_700_loc > 0)
    total_complexity = sum(m.ruff_complexity for m in snap.files.values())

    base_any = sum(m.any_refs for m in base_files.values())
    base_over_700 = sum(1 for m in base_files.values() if m.over_700_loc > 0)
    base_complexity = sum(m.ruff_complexity for m in base_files.values())
    regressions = (
        arch.evaluate_regressions(snap, base_files, base_dag)
        if baseline_path.is_file()
        else arch.evaluate_hard_invariants(snap)
    )

    zero_tolerance = [
        {
            "name": "Unreachable Modules",
            "value": len(snap.unreachable),
            "limit": 0,
            "ok": len(snap.unreachable) == 0,
        },
        {
            "name": "Import Cycles",
            "value": len(snap.cycles),
            "limit": 0,
            "ok": len(snap.cycles) == 0,
        },
        {
            "name": "Unmapped Modules",
            "value": len(snap.unmapped),
            "limit": 0,
            "ok": len(snap.unmapped) == 0,
        },
        {
            "name": "DAG Layer Violations",
            "value": len(snap.dag_violations),
            "limit": 0,
            "ok": len(snap.dag_violations) == 0,
        },
        {
            "name": "Non-Directive Comments",
            "value": total_comments,
            "limit": 0,
            "ok": total_comments == 0,
        },
        {
            "name": "# type: ignore Directives",
            "value": total_ignores,
            "limit": 0,
            "ok": total_ignores == 0,
        },
        {
            "name": f"Functions > {arch.MAX_FUNC_LOC} LOC",
            "value": total_long_funcs,
            "limit": 0,
            "ok": total_long_funcs == 0,
        },
        {
            "name": EXTRA_RATCHET_LABELS["discarded_arbiter_effects"],
            "value": total_discarded_effects,
            "limit": 0,
            "ok": total_discarded_effects == 0,
        },
        {
            "name": EXTRA_RATCHET_LABELS["dynamic_hook_probes"],
            "value": total_dynamic_probes,
            "limit": 0,
            "ok": total_dynamic_probes == 0,
        },
    ]

    ratchets: list[dict[str, Any]] = [
        {
            "name": "Any / cast(Any) References",
            "current": total_any,
            "ceiling": base_any,
            "ok": total_any <= base_any,
        },
        {
            "name": f"Files > {arch.MAX_FILE_LOC} LOC",
            "current": files_over_700,
            "ceiling": base_over_700,
            "ok": files_over_700 <= base_over_700,
        },
        {
            "name": f"Ruff Complexity ({arch.COMPLEXITY_RULES})",
            "current": total_complexity,
            "ceiling": base_complexity,
            "ok": total_complexity <= base_complexity,
        },
    ]

    sample_metrics = next(iter(snap.files.values()), None)
    if sample_metrics is not None:
        core_fields = {
            "comments",
            "type_ignores",
            "any_refs",
            "over_700_loc",
            "long_functions",
            "ruff_complexity",
            "discarded_arbiter_effects",
            "dynamic_hook_probes",
        }
        untracked_map: dict[str, frozenset[str]] = getattr(base_files, "untracked", {})
        for field_name in sorted(asdict(sample_metrics)):
            if field_name in core_fields:
                continue
            cur_total = sum(int(getattr(m, field_name, 0)) for m in snap.files.values())
            is_untracked = any(
                field_name in fields for fields in untracked_map.values()
            )
            base_total = sum(
                int(getattr(m, field_name, 0)) for m in base_files.values()
            )
            label = EXTRA_RATCHET_LABELS.get(
                field_name, field_name.replace("_", " ").title()
            )
            ceiling = cur_total if (not base_files or is_untracked) else base_total
            ratchets.append(
                {
                    "name": label,
                    "current": cur_total,
                    "ceiling": ceiling,
                    "ok": cur_total <= ceiling,
                }
            )

    return {
        "gate_passed": len(regressions) == 0,
        "regressions": regressions,
        "live_modules": len(snap.files),
        "total_loc": sum(snap.raw_loc.values()),
        "zero_tolerance": zero_tolerance,
        "ratchets": ratchets,
        "docstring_coverage": doc_coverage,
        "tests": {
            "total_files": test_info["total_files"],
            "total_classes": test_info["total_classes"],
            "total_tests": test_info["total_tests"],
            "files": [
                {
                    "name": tf["name"],
                    "path": tf["path"],
                    "loc": tf["loc"],
                    "classes": tf["classes"],
                    "tests": tf["tests"],
                    "url": github_file_url(repo_url, ref, tf["path"]),
                }
                for tf in test_info["files"]
            ],
        },
        "gates": _parse_ci_gates(root, repo_url, ref),
    }


def compile_docs_data(
    root: Path = REPO_ROOT,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
) -> dict[str, Any]:
    """Compile the complete deterministic documentation dataset from live sources."""
    resolved_root = root.resolve()
    ast_index = AstIndex(resolved_root)
    snap = arch.scan_repository(resolved_root)
    known_modules = set(arch.discover_modules(resolved_root))
    test_info = _scan_test_suite(resolved_root, known_modules)
    architecture, doc_coverage = build_architecture_section(
        resolved_root, ast_index, snap, test_info, repo_url, ref
    )
    reading_guide = build_reading_guide(ast_index, repo_url, ref)
    commands_data = build_commands_section(resolved_root, ast_index, repo_url, ref)
    state_machines = build_state_machines_section(ast_index, repo_url, ref)
    config_data = build_config_section(resolved_root, ast_index, repo_url, ref)
    verification = build_verification_section(
        resolved_root, snap, doc_coverage, test_info, repo_url, ref
    )

    return {
        "meta": {
            "project": "Capyslop",
            "subtitle": "Compiled, Zero-Drift Architecture & Operations Atlas",
            "repo_url": repo_url.rstrip("/"),
            "ref": ref,
            "stats": {
                "modules": len(architecture["modules"]),
                "total_loc": verification["total_loc"],
                "prefix_commands": len(commands_data["prefix"]),
                "slash_commands": len(commands_data["slash"]),
                "state_transitions": (
                    len(state_machines["guild_voice"]["transitions"])
                    + len(state_machines["worker"]["transitions"])
                ),
                "config_vars": len(config_data["variables"]),
                "test_cases": verification["tests"]["total_tests"],
            },
        },
        "reading_guide": reading_guide,
        "architecture": architecture,
        "commands": commands_data,
        "state_machines": state_machines,
        "config": config_data,
        "verification": verification,
    }


def _safe_embedded_json(data: dict[str, Any]) -> str:
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return raw.replace("</", "<\\/")


def render_html(data: dict[str, Any]) -> str:
    embedded = _safe_embedded_json(data)
    return HTML_TEMPLATE.replace("__CAPYSLOP_DATA__", embedded)


def build_site(
    out_dir: Path,
    *,
    root: Path = REPO_ROOT,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
) -> dict[str, Any]:
    """Build ``index.html``, ``data.json``, and ``.nojekyll`` into ``out_dir``."""
    data = compile_docs_data(root, repo_url=repo_url, ref=ref)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    html_text = render_html(data)
    (out_dir / "data.json").write_text(json_text, encoding="utf-8")
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    return data


def _dir_hashes(folder: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            rel = str(path.relative_to(folder))
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


class _EmbeddedJsonExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._capture = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "script" and attr_map.get("id") == EMBEDDED_DATA_SCRIPT_ID:
            self._capture = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._capture:
            self._capture = False

    def handle_data(self, data: str) -> None:
        if self._capture:
            self.chunks.append(data)


def extract_embedded_json(html_text: str) -> dict[str, Any]:
    parser = _EmbeddedJsonExtractor()
    parser.feed(html_text)
    if not parser.chunks:
        raise ValueError(f"Missing embedded <script id={EMBEDDED_DATA_SCRIPT_ID!r}>")
    raw = "".join(parser.chunks).replace("<\\/", "</")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Embedded JSON payload must be an object")
    return parsed


def _verify_repo_urls(
    data: dict[str, Any], root: Path, repo_url: str, ref: str
) -> list[str]:
    prefix = f"{repo_url.rstrip('/')}/blob/{ref}/"
    errors: list[str] = []
    urls: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in {"url", "source_url"} and isinstance(v, str):
                    urls.append(v)
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)

    walk(data)
    if not urls:
        return ["No source URLs found in compiled dataset"]
    for url in sorted(set(urls)):
        if not url.startswith(prefix):
            errors.append(f"Unexpected URL prefix: {url}")
            continue
        rest = url[len(prefix) :]
        rel, _, frag = rest.partition("#")
        full = root / rel
        if not full.is_file():
            errors.append(f"Broken source link target: {rel}")
            continue
        if frag.startswith("L"):
            line_count = len(full.read_text(encoding="utf-8").splitlines())
            nums = [int(n) for n in re.findall(r"\d+", frag)]
            if not nums or any(n < 1 or n > line_count for n in nums):
                errors.append(
                    f"Out-of-range line anchor {frag} in {rel} ({line_count} LOC)"
                )
    return errors


def verify_site(
    *,
    root: Path = REPO_ROOT,
    repo_url: str = DEFAULT_REPO_URL,
    ref: str = DEFAULT_REF,
) -> list[str]:
    """Run deterministic dual-build verification and validate compiled invariants."""
    errors: list[str] = []
    with (
        tempfile.TemporaryDirectory(prefix="capyslop-docs-a-") as dir_a,
        tempfile.TemporaryDirectory(prefix="capyslop-docs-b-") as dir_b,
    ):
        path_a = Path(dir_a)
        path_b = Path(dir_b)
        build_site(path_a, root=root, repo_url=repo_url, ref=ref)
        build_site(path_b, root=root, repo_url=repo_url, ref=ref)

        hashes_a = _dir_hashes(path_a)
        hashes_b = _dir_hashes(path_b)
        if hashes_a != hashes_b:
            errors.append(f"Non-deterministic build output: {hashes_a} != {hashes_b}")
        expected_files = {".nojekyll", "data.json", "index.html"}
        if set(hashes_a) != expected_files:
            got = sorted(hashes_a)
            want = sorted(expected_files)
            errors.append(f"Unexpected output file set: {got} != {want}")

        data_file = json.loads((path_a / "data.json").read_text(encoding="utf-8"))
        embedded = extract_embedded_json(
            (path_a / "index.html").read_text(encoding="utf-8")
        )
        if data_file != embedded:
            errors.append("Embedded HTML JSON differs from data.json")

        if not data_file.get("reading_guide"):
            errors.append("reading_guide dataset is empty")
        if not data_file.get("architecture", {}).get("modules"):
            errors.append("architecture.modules dataset is empty")
        if not data_file.get("commands", {}).get("prefix"):
            errors.append("commands.prefix dataset is empty")
        if not data_file.get("commands", {}).get("slash"):
            errors.append("commands.slash dataset is empty")
        if (
            not data_file.get("state_machines", {})
            .get("guild_voice", {})
            .get("transitions")
        ):
            errors.append("state_machines.guild_voice.transitions is empty")
        if not data_file.get("state_machines", {}).get("worker", {}).get("transitions"):
            errors.append("state_machines.worker.transitions is empty")
        if not data_file.get("config", {}).get("variables"):
            errors.append("config.variables dataset is empty")
        if not data_file.get("verification", {}).get("zero_tolerance"):
            errors.append("verification.zero_tolerance dataset is empty")

        errors.extend(_verify_repo_urls(data_file, root.resolve(), repo_url, ref))
    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile Capyslop's zero-drift interactive documentation site."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs_site"),
        help="Output directory for index.html, data.json, and .nojekyll",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify deterministic dual build, JSON integrity, and symbol links",
    )
    parser.add_argument(
        "--repo-url",
        default=DEFAULT_REPO_URL,
        help="GitHub repository base URL for source links",
    )
    parser.add_argument(
        "--ref",
        default=DEFAULT_REF,
        help="Git ref used in GitHub blob links (default: main)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.check:
        try:
            errors = verify_site(root=args.root, repo_url=args.repo_url, ref=args.ref)
        except (BrokenSymbolError, ValueError, OSError) as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        if errors:
            for err in errors:
                print(f"FAIL: {err}", file=sys.stderr)
            return 1
        print(
            "OK: deterministic dual-build SHA-256 matched; "
            "zero broken links or symbols."
        )
        return 0

    data = build_site(args.out, root=args.root, repo_url=args.repo_url, ref=args.ref)
    stats = data["meta"]["stats"]
    print(
        f"Built Capyslop docs in {args.out} "
        f"({stats['modules']} modules, {stats['prefix_commands']} prefix cmds, "
        f"{stats['slash_commands']} slash cmds, "
        f"{stats['state_transitions']} transitions, "
        f"{stats['config_vars']} config vars)."
    )
    return 0


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capyslop — Zero-Drift Architecture &amp; Operations Atlas</title>
<style>
:root {
  --bg: #faf8f5;
  --surface: #ffffff;
  --surface-alt: #f3efe8;
  --surface-hover: #ece6dc;
  --border: #dfd8cc;
  --border-strong: #c8bfb0;
  --ink: #1c1917;
  --ink-muted: #57534e;
  --ink-faint: #78716c;
  --accent: #b45309;
  --accent-soft: #fef3c7;
  --accent-ink: #78350f;
  --teal: #0f766e;
  --teal-soft: #ccfbf1;
  --teal-ink: #115e59;
  --ok: #15803d;
  --ok-soft: #dcfce7;
  --bad: #b91c1c;
  --bad-soft: #fee2e2;
  --code-bg: #f5f2eb;
  --shadow: 0 1px 2px rgba(28, 25, 23, 0.05), 0 4px 16px rgba(28, 25, 23, 0.04);
  --font-serif: "Newsreader", "Iowan Old Style", Georgia, serif;
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
[data-theme="dark"] {
  --bg: #111214;
  --surface: #181a1e;
  --surface-alt: #202328;
  --surface-hover: #282c33;
  --border: #2e333b;
  --border-strong: #434a56;
  --ink: #eceae4;
  --ink-muted: #a8a29e;
  --ink-faint: #78716c;
  --accent: #f59e0b;
  --accent-soft: rgba(245, 158, 11, 0.16);
  --accent-ink: #fcd34d;
  --teal: #2dd4bf;
  --teal-soft: rgba(45, 212, 191, 0.14);
  --teal-ink: #5eead4;
  --ok: #4ade80;
  --ok-soft: rgba(74, 222, 128, 0.14);
  --bad: #f87171;
  --bad-soft: rgba(248, 113, 113, 0.16);
  --code-bg: #131519;
  --shadow: 0 1px 2px rgba(0, 0, 0, 0.35), 0 6px 20px rgba(0, 0, 0, 0.25);
}
*, *::before, *::after { box-sizing: border-box; }
html { font-size: 15px; scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-sans);
  line-height: 1.55;
  -webkit-font-smoothing: antialiased;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre, .mono { font-family: var(--font-mono); font-size: 0.88em; }
button, input, select { font-family: inherit; font-size: inherit; color: inherit; }

.topbar {
  position: sticky;
  top: 0;
  z-index: 40;
  background: color-mix(in srgb, var(--bg) 92%, transparent);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--border);
}
.topbar-inner {
  max-width: 1360px;
  margin: 0 auto;
  padding: 0.75rem 1.25rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.75rem 1.25rem;
}
.brand { display: flex; align-items: baseline; gap: 0.6rem; margin-right: auto; }
.brand-title {
  font-family: var(--font-serif);
  font-size: 1.45rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
}
.brand-tag {
  font-size: 0.76rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--teal);
  background: var(--teal-soft);
  padding: 0.14rem 0.5rem;
  border-radius: 999px;
}
.nav-tabs { display: flex; flex-wrap: wrap; gap: 0.25rem; }
.nav-tab {
  border: 1px solid transparent;
  background: transparent;
  color: var(--ink-muted);
  padding: 0.42rem 0.78rem;
  border-radius: 8px;
  cursor: pointer;
  font-weight: 500;
  font-size: 0.9rem;
  transition: background 0.12s, color 0.12s, border-color 0.12s;
}
.nav-tab:hover { background: var(--surface-alt); color: var(--ink); }
.nav-tab.active {
  background: var(--surface);
  color: var(--ink);
  border-color: var(--border-strong);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
}
.top-actions { display: flex; align-items: center; gap: 0.5rem; }
.kbd-hint {
  font-family: var(--font-mono);
  font-size: 0.75rem;
  color: var(--ink-faint);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 0.1rem 0.4rem;
  background: var(--surface);
}
.icon-btn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink);
  border-radius: 8px;
  padding: 0.38rem 0.68rem;
  cursor: pointer;
  font-size: 0.85rem;
  font-weight: 500;
}
.icon-btn:hover { background: var(--surface-hover); }

.container { max-width: 1360px; margin: 0 auto; padding: 1.5rem 1.25rem 4rem; }
.hero {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1rem 2rem;
  padding-bottom: 1.25rem;
  margin-bottom: 1.5rem;
  border-bottom: 1px solid var(--border);
}
.hero h1 {
  margin: 0;
  font-family: var(--font-serif);
  font-size: clamp(1.7rem, 2.8vw, 2.35rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.15;
}
.hero p { margin: 0.45rem 0 0; color: var(--ink-muted); max-width: 66ch; }
.stat-strip { display: flex; flex-wrap: wrap; gap: 0.6rem; }
.stat-pill {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.45rem 0.78rem;
  min-width: 96px;
}
.stat-pill .num {
  display: block;
  font-family: var(--font-mono);
  font-size: 1.08rem;
  font-weight: 700;
  color: var(--ink);
}
.stat-pill .lbl {
  display: block;
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-faint);
}

.section-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.5rem 1rem;
  margin-bottom: 1rem;
}
.section-head h2 {
  margin: 0;
  font-family: var(--font-serif);
  font-size: 1.5rem;
  letter-spacing: -0.015em;
}
.section-head .sub { color: var(--ink-muted); font-size: 0.92rem; }
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.1rem 1.2rem;
  box-shadow: var(--shadow);
}
.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
  align-items: center;
  margin-bottom: 1rem;
}
.search-input {
  flex: 1 1 240px;
  min-width: 200px;
  background: var(--surface);
  border: 1px solid var(--border-strong);
  border-radius: 9px;
  padding: 0.5rem 0.85rem;
  color: var(--ink);
  outline: none;
}
.search-input:focus {
  border-color: var(--accent);
  box-shadow: 0 0 0 3px var(--accent-soft);
}
.chip-row { display: flex; flex-wrap: wrap; gap: 0.35rem; }
.chip {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--ink-muted);
  border-radius: 999px;
  padding: 0.28rem 0.72rem;
  font-size: 0.82rem;
  font-weight: 500;
  cursor: pointer;
}
.chip:hover { background: var(--surface-alt); color: var(--ink); }
.chip.active {
  background: var(--accent-soft);
  border-color: var(--accent);
  color: var(--accent-ink);
}
.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  padding: 0.12rem 0.5rem;
  border-radius: 6px;
  font-size: 0.75rem;
  font-weight: 600;
  font-family: var(--font-mono);
  background: var(--surface-alt);
  color: var(--ink-muted);
  border: 1px solid var(--border);
}
.badge.ok { background: var(--ok-soft); color: var(--ok); border-color: transparent; }
.badge.bad {
  background: var(--bad-soft);
  color: var(--bad);
  border-color: transparent;
}
.badge.accent {
  background: var(--accent-soft);
  color: var(--accent-ink);
  border-color: transparent;
}
.badge.teal {
  background: var(--teal-soft);
  color: var(--teal-ink);
  border-color: transparent;
}
.view-panel { display: none; }
.view-panel.active { display: block; }

.flow-tabs {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.65rem;
  margin-bottom: 1.25rem;
}
.flow-tab {
  text-align: left;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 0.85rem 1rem;
  cursor: pointer;
  transition: border-color 0.12s, transform 0.12s;
}
.flow-tab:hover { border-color: var(--border-strong); transform: translateY(-1px); }
.flow-tab.active {
  border-color: var(--accent);
  background: color-mix(in srgb, var(--surface) 92%, var(--accent-soft));
}
.flow-tab .cmd {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 1rem;
  color: var(--accent);
}
.flow-tab .ftitle {
  display: block;
  margin-top: 0.2rem;
  font-weight: 600;
  font-size: 0.92rem;
  color: var(--ink);
}
.flow-timeline { display: grid; gap: 0.8rem; }
.step-card {
  display: grid;
  grid-template-columns: 40px 1fr;
  gap: 0.9rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1rem 1.15rem;
}
.step-num {
  width: 34px;
  height: 34px;
  border-radius: 999px;
  display: grid;
  place-items: center;
  font-family: var(--font-mono);
  font-weight: 700;
  background: var(--accent-soft);
  color: var(--accent-ink);
  font-size: 0.9rem;
}
.step-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.4rem 0.75rem;
}
.step-title { font-weight: 700; font-size: 1.02rem; }
.step-sig {
  margin: 0.5rem 0 0;
  padding: 0.48rem 0.72rem;
  border-radius: 8px;
  background: var(--code-bg);
  border: 1px solid var(--border);
  overflow-x: auto;
  font-size: 0.83rem;
}

.arch-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.45fr) minmax(300px, 0.95fr);
  gap: 1rem;
  align-items: start;
}
@media (max-width: 980px) { .arch-layout { grid-template-columns: 1fr; } }
.svg-wrap {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.75rem;
  overflow-x: auto;
  margin-bottom: 1rem;
}
.arch-svg { width: 100%; min-width: 620px; display: block; }
.mod-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(185px, 1fr));
  gap: 0.5rem;
}
.mod-card {
  text-align: left;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 0.62rem 0.75rem;
  cursor: pointer;
}
.mod-card:hover { border-color: var(--border-strong); background: var(--surface-alt); }
.mod-card.selected {
  border-color: var(--accent);
  box-shadow: 0 0 0 2px var(--accent-soft);
}
.mod-card .mname {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.86rem;
}
.mod-card .mmeta {
  display: flex;
  justify-content: space-between;
  margin-top: 0.25rem;
  font-size: 0.74rem;
  color: var(--ink-faint);
}
.inspector { position: sticky; top: 4.8rem; }
.inspector h3 {
  margin: 0 0 0.35rem;
  font-family: var(--font-mono);
  font-size: 1.08rem;
}
.inspector-section {
  margin-top: 0.9rem;
  padding-top: 0.8rem;
  border-top: 1px solid var(--border);
}
.inspector-section h4 {
  margin: 0 0 0.45rem;
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--ink-faint);
}
.link-pill {
  display: inline-block;
  margin: 0.16rem 0.22rem 0.16rem 0;
  padding: 0.18rem 0.5rem;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface-alt);
  font-family: var(--font-mono);
  font-size: 0.78rem;
  cursor: pointer;
  color: var(--ink);
}
.link-pill:hover {
  border-color: var(--accent);
  color: var(--accent);
  text-decoration: none;
}
.metric-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.45rem; }
.metric-box {
  background: var(--surface-alt);
  border-radius: 8px;
  padding: 0.45rem 0.55rem;
}
.metric-box .k { font-size: 0.7rem; color: var(--ink-faint); display: block; }
.metric-box .v {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.95rem;
}

.cmd-list { display: grid; gap: 0.65rem; }
.cmd-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 0.9rem 1.05rem;
}
.cmd-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: baseline;
  gap: 0.4rem 0.8rem;
}
.cmd-usage {
  font-family: var(--font-mono);
  font-weight: 700;
  font-size: 0.98rem;
  color: var(--ink);
}
.cmd-help {
  margin: 0.42rem 0 0;
  color: var(--ink-muted);
  white-space: pre-line;
  font-size: 0.92rem;
}
.param-list { margin-top: 0.6rem; display: flex; flex-wrap: wrap; gap: 0.4rem; }
.param-item {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 0.25rem 0.55rem;
  font-size: 0.8rem;
}

.sim-grid {
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(300px, 0.95fr);
  gap: 1rem;
  align-items: start;
}
@media (max-width: 980px) { .sim-grid { grid-template-columns: 1fr; } }
.event-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 0.45rem;
  margin-top: 0.75rem;
}
.event-btn {
  text-align: left;
  border: 1px solid var(--border);
  background: var(--surface);
  border-radius: 8px;
  padding: 0.52rem 0.68rem;
  cursor: pointer;
}
.event-btn:hover { border-color: var(--accent); background: var(--surface-alt); }
.event-btn.mutates { border-left: 3px solid var(--teal); }
.event-btn .ename {
  font-family: var(--font-mono);
  font-size: 0.8rem;
  font-weight: 700;
  display: block;
}
.event-btn .edesc {
  font-size: 0.75rem;
  color: var(--ink-faint);
  display: block;
  margin-top: 0.15rem;
}
.history-list {
  max-height: 290px;
  overflow-y: auto;
  display: grid;
  gap: 0.4rem;
  margin-top: 0.6rem;
}
.history-row {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.48rem 0.65rem;
  font-size: 0.82rem;
}
.data-table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
.data-table th, .data-table td {
  text-align: left;
  padding: 0.5rem 0.65rem;
  border-bottom: 1px solid var(--border);
  vertical-align: top;
}
.data-table th {
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-faint);
  background: var(--surface-alt);
}

.config-layout {
  display: grid;
  grid-template-columns: minmax(0, 1.25fr) minmax(320px, 0.95fr);
  gap: 1rem;
  align-items: start;
}
@media (max-width: 980px) { .config-layout { grid-template-columns: 1fr; } }
.profile-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 0.65rem;
  margin-bottom: 1rem;
}
.profile-card {
  text-align: left;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 0.85rem 1rem;
  cursor: pointer;
}
.profile-card.active {
  border-color: var(--teal);
  box-shadow: 0 0 0 2px var(--teal-soft);
}
.env-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(170px, 230px);
  gap: 0.75rem;
  padding: 0.7rem 0;
  border-bottom: 1px solid var(--border);
  align-items: center;
}
@media (max-width: 640px) { .env-row { grid-template-columns: 1fr; } }
.env-input {
  width: 100%;
  background: var(--code-bg);
  border: 1px solid var(--border-strong);
  border-radius: 7px;
  padding: 0.4rem 0.6rem;
  font-family: var(--font-mono);
  font-size: 0.84rem;
}
.env-preview {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.9rem;
  font-family: var(--font-mono);
  font-size: 0.8rem;
  line-height: 1.5;
  overflow-x: auto;
  max-height: 62vh;
  white-space: pre;
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 0.75rem;
  margin-bottom: 1.25rem;
}
.bar-track {
  height: 8px;
  background: var(--surface-alt);
  border-radius: 999px;
  overflow: hidden;
  margin-top: 0.4rem;
}
.bar-fill { height: 100%; background: var(--teal); border-radius: 999px; }
.footer-note {
  margin-top: 3rem;
  padding-top: 1rem;
  border-top: 1px solid var(--border);
  color: var(--ink-faint);
  font-size: 0.82rem;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 0.5rem;
}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <span class="brand-title">Capyslop Atlas</span>
      <span class="brand-tag">Zero-Drift Compiled</span>
    </div>
    <nav class="nav-tabs" role="tablist" aria-label="Documentation Views">
      <button class="nav-tab active" data-view="reading" role="tab">
        Reading Guide
      </button>
      <button class="nav-tab" data-view="architecture" role="tab">
        Architecture
      </button>
      <button class="nav-tab" data-view="commands" role="tab">Commands</button>
      <button class="nav-tab" data-view="states" role="tab">State Machines</button>
      <button class="nav-tab" data-view="config" role="tab">Config Builder</button>
      <button class="nav-tab" data-view="verification" role="tab">
        Verification
      </button>
    </nav>
    <div class="top-actions">
      <span class="kbd-hint" title="Press / to focus search">/ search</span>
      <button id="theme-toggle" class="icon-btn" type="button">Dark mode</button>
    </div>
  </div>
</header>

<main class="container">
  <section class="hero">
    <div>
      <h1>Capyslop Live Codebase Atlas</h1>
      <p>
        Compiled directly from Python ASTs, live offline <code>FriendBot</code>
        command registration, exhaustive <code>vc_arbiter</code> BFS, and
        deterministic architecture gates &mdash; zero hand-maintained copies
        that can drift.
      </p>
    </div>
    <div id="hero-stats" class="stat-strip"></div>
  </section>

  <section id="view-reading" class="view-panel active">
    <div class="section-head">
      <h2>Read Capyslop in 10 Minutes</h2>
      <span class="sub">
        Five guided vertical flows with AST-verified GitHub source links
        (never hardcoded line numbers).
      </span>
    </div>
    <div id="flow-tabs" class="flow-tabs"></div>
    <div id="flow-detail"></div>
  </section>

  <section id="view-architecture" class="view-panel">
    <div class="section-head">
      <h2>L0&ndash;L5 Architecture &amp; Dependency Explorer</h2>
      <span class="sub">
        Click any layer, subsystem, or module to trace dependents, imports,
        metrics, and test coverage.
      </span>
    </div>
    <div class="toolbar">
      <input id="arch-search" class="search-input" type="search"
        placeholder="Filter modules, docstrings, or public symbols...">
      <select id="arch-layer-filter" class="icon-btn" aria-label="Filter layer">
        <option value="all">All Layers (L0&ndash;L5)</option>
        <option value="5">L5 · Entrypoints</option>
        <option value="4">L4 · Cogs</option>
        <option value="3">L3 · UI &amp; Coordinators</option>
        <option value="2">L2 · Engines &amp; Workers</option>
        <option value="1">L1 · Storage</option>
        <option value="0">L0 · Foundations</option>
      </select>
    </div>
    <div id="arch-subsystems" class="chip-row" style="margin-bottom:1rem;"></div>
    <div class="arch-layout">
      <div>
        <div class="svg-wrap">
          <svg id="arch-svg" class="arch-svg" viewBox="0 0 820 420"
            role="img" aria-label="Layered dependency diagram"></svg>
        </div>
        <div id="arch-count" class="sub"
          style="margin-bottom:0.55rem;font-size:0.85rem;color:var(--ink-faint);">
        </div>
        <div id="arch-grid" class="mod-grid"></div>
      </div>
      <aside id="arch-inspector" class="card inspector"></aside>
    </div>
  </section>

  <section id="view-commands" class="view-panel">
    <div class="section-head">
      <h2>Searchable Command &amp; Slash Catalogue</h2>
      <span class="sub">
        Introspected offline from <code>FriendBot(Store(":memory:"))</code>
        + <code>setup_hook()</code>.
      </span>
    </div>
    <div class="toolbar">
      <input id="cmd-search" class="search-input" type="search"
        placeholder="Search commands, aliases, parameters, choices, or help...">
      <div id="cmd-kind-chips" class="chip-row">
        <button class="chip active" data-kind="all">All</button>
        <button class="chip" data-kind="prefix">?prefix</button>
        <button class="chip" data-kind="slash">/slash</button>
        <button class="chip" data-kind="context_menu">Context Menus</button>
      </div>
      <select id="cmd-cog-filter" class="icon-btn" aria-label="Filter cog"></select>
    </div>
    <div id="cmd-count"
      style="margin-bottom:0.6rem;font-size:0.85rem;color:var(--ink-faint);"></div>
    <div id="cmd-list" class="cmd-list"></div>
  </section>

  <section id="view-states" class="view-panel">
    <div class="section-head">
      <h2>Interactive State-Machine Simulator</h2>
      <span class="sub">
        Exhaustive BFS compiled directly from <code>friendbot/vc_arbiter.py</code>
        pure transition functions.
      </span>
    </div>
    <div class="toolbar">
      <div class="chip-row" id="sm-switcher">
        <button class="chip active" data-machine="guild_voice">
          Guild Voice Arbiter (step_guild_voice)
        </button>
        <button class="chip" data-machine="worker">
          Subprocess Worker (step_worker)
        </button>
      </div>
      <a id="sm-source-link" class="badge accent" target="_blank" rel="noopener">
        source
      </a>
    </div>
    <div class="sim-grid">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;
          gap:0.5rem;flex-wrap:wrap;">
          <div>
            <span style="font-size:0.78rem;text-transform:uppercase;
              letter-spacing:0.06em;color:var(--ink-faint);">Current State</span>
            <div id="sm-current-state" class="mono"
              style="font-size:1.15rem;font-weight:700;color:var(--accent);"></div>
          </div>
          <div style="display:flex;gap:0.4rem;">
            <button id="sm-undo" class="icon-btn" type="button">Undo</button>
            <button id="sm-reset" class="icon-btn" type="button">Reset</button>
          </div>
        </div>
        <div class="svg-wrap"
          style="margin-top:0.75rem;margin-bottom:0.75rem;padding:0.4rem;">
          <svg id="sm-svg" viewBox="0 0 680 300" style="width:100%;display:block;"
            role="img" aria-label="State machine graph"></svg>
        </div>
        <div style="font-size:0.8rem;color:var(--ink-faint);">
          Click any state node above to jump, or fire an event below
          (teal border = state change or effect emitted):
        </div>
        <div id="sm-events" class="event-grid"></div>
      </div>
      <div class="card">
        <h3 style="margin:0 0 0.45rem;font-size:1rem;">Last Emitted Effects</h3>
        <div id="sm-last-effects" style="min-height:2rem;"></div>
        <h3 style="margin:1.1rem 0 0.35rem;font-size:1rem;">Transition History</h3>
        <div id="sm-history" class="history-list"></div>
      </div>
    </div>
    <div class="card" style="margin-top:1rem;">
      <div class="toolbar" style="margin-bottom:0.7rem;">
        <strong style="margin-right:auto;">Complete Exhaustive Transition Table</strong>
        <input id="sm-table-search" class="search-input" style="max-width:320px;"
          type="search" placeholder="Filter by state, event, or effect...">
        <label style="font-size:0.84rem;display:flex;align-items:center;
          gap:0.35rem;cursor:pointer;">
          <input id="sm-only-changes" type="checkbox"> Only changes / effects
        </label>
      </div>
      <div style="overflow-x:auto;">
        <table class="data-table">
          <thead>
            <tr>
              <th>From State</th>
              <th>Event</th>
              <th>Next State</th>
              <th>Emitted Effects</th>
            </tr>
          </thead>
          <tbody id="sm-table-body"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section id="view-config" class="view-panel">
    <div class="section-head">
      <h2>Interactive Config &amp; <code>.env</code> Builder</h2>
      <span class="sub">
        Parsed from <code>friendbot/config.py</code> AST and
        <code>deploy/oracle/.env.example</code>.
      </span>
    </div>
    <div id="cfg-profiles" class="profile-cards"></div>
    <div class="config-layout">
      <div class="card">
        <div class="toolbar">
          <input id="cfg-search" class="search-input" type="search"
            placeholder="Filter environment variables...">
        </div>
        <div id="cfg-form"></div>
      </div>
      <div class="card" style="position:sticky;top:4.8rem;">
        <div style="display:flex;justify-content:space-between;align-items:center;
          gap:0.5rem;margin-bottom:0.65rem;">
          <strong class="mono">capyslop.env</strong>
          <div style="display:flex;gap:0.4rem;">
            <button id="cfg-copy" class="icon-btn" type="button">Copy</button>
            <button id="cfg-download" class="icon-btn" type="button">
              Download
            </button>
          </div>
        </div>
        <pre id="cfg-preview" class="env-preview"></pre>
      </div>
    </div>
  </section>

  <section id="view-verification" class="view-panel">
    <div class="section-head">
      <h2>Verification &amp; Inverted Trust Pyramid</h2>
      <span class="sub">
        Live deterministic invariants, ratchet ceilings, docstring coverage,
        and CI enforcement gates.
      </span>
    </div>
    <div id="ver-summary" class="kpi-grid"></div>
    <div class="arch-layout">
      <div class="card">
        <h3 style="margin-top:0;">Zero-Tolerance Invariants &amp; Ratchets</h3>
        <table class="data-table">
          <thead>
            <tr>
              <th>Invariant / Ratchet</th>
              <th>Current</th>
              <th>Limit</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody id="ver-invariants"></tbody>
        </table>
        <h3 style="margin-top:1.3rem;">CI Deterministic Gates</h3>
        <table class="data-table">
          <thead>
            <tr><th>Gate</th><th>Command</th><th>Source</th></tr>
          </thead>
          <tbody id="ver-gates"></tbody>
        </table>
      </div>
      <div class="card">
        <h3 style="margin-top:0;">Docstring Coverage by Layer</h3>
        <div id="ver-docs"></div>
        <h3 style="margin-top:1.3rem;">Test Suite Targets</h3>
        <input id="ver-test-search" class="search-input"
          style="width:100%;margin-bottom:0.6rem;"
          type="search" placeholder="Filter test modules...">
        <div style="max-height:360px;overflow-y:auto;">
          <table class="data-table">
            <thead>
              <tr><th>Test File</th><th>Tests</th><th>LOC</th></tr>
            </thead>
            <tbody id="ver-tests"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>

  <footer class="footer-note">
    <span>
      Built by <code>scripts/build_docs.py</code> &mdash; deterministic static
      projection, zero runtime CDN dependencies.
    </span>
    <span id="footer-repo"></span>
  </footer>
</main>

<script id="capyslop-data" type="application/json">__CAPYSLOP_DATA__</script>
<script>
(() => {
  const DATA = JSON.parse(
    document.getElementById("capyslop-data").textContent
  );

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const esc = (s) => String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

  const themeBtn = $("#theme-toggle");
  const applyTheme = (theme) => {
    document.documentElement.dataset.theme = theme;
    themeBtn.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    try { localStorage.setItem("capyslop_docs_theme", theme); } catch (_) {}
  };
  const savedTheme = (() => {
    try { return localStorage.getItem("capyslop_docs_theme"); }
    catch (_) { return null; }
  })();
  const prefersDark = window.matchMedia
    && window.matchMedia("(prefers-color-scheme: dark)").matches;
  applyTheme(savedTheme || (prefersDark ? "dark" : "light"));
  themeBtn.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark"
      ? "light" : "dark";
    applyTheme(next);
  });

  const stats = DATA.meta.stats;
  const heroStats = [
    [stats.modules, "Live Modules"],
    [stats.total_loc.toLocaleString(), "Python LOC"],
    [stats.prefix_commands + " / " + stats.slash_commands, "Prefix / Slash"],
    [stats.state_transitions, "Arbiter Transitions"],
    [stats.test_cases.toLocaleString(), "Unit Tests"],
  ];
  $("#hero-stats").innerHTML = heroStats.map(([n, l]) =>
    `<div class="stat-pill"><span class="num">${esc(n)}</span>` +
    `<span class="lbl">${esc(l)}</span></div>`
  ).join("");
  $("#footer-repo").innerHTML =
    `<a href="${esc(DATA.meta.repo_url)}" target="_blank" rel="noopener">` +
    `${esc(DATA.meta.repo_url)}</a> · ` +
    `<a href="data.json" target="_blank" rel="noopener">data.json</a>`;

  const VIEWS = [
    "reading", "architecture", "commands", "states", "config", "verification"
  ];
  let currentView = "reading";
  const setView = (view, pushHash = true) => {
    if (!VIEWS.includes(view)) view = "reading";
    currentView = view;
    $$(".nav-tab").forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.view === view)
    );
    $$(".view-panel").forEach((p) =>
      p.classList.toggle("active", p.id === "view-" + view)
    );
    if (pushHash && location.hash !== "#" + view) {
      history.replaceState(null, "", "#" + view);
    }
  };
  $$(".nav-tab").forEach((btn) =>
    btn.addEventListener("click", () => setView(btn.dataset.view))
  );
  window.addEventListener("hashchange", () =>
    setView(location.hash.slice(1), false)
  );
  setView(location.hash.slice(1) || "reading", false);

  const SEARCH_BY_VIEW = {
    architecture: "#arch-search",
    commands: "#cmd-search",
    states: "#sm-table-search",
    config: "#cfg-search",
    verification: "#ver-test-search",
  };
  document.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(tag)) {
      e.preventDefault();
      let targetSel = SEARCH_BY_VIEW[currentView];
      if (!targetSel) {
        setView("commands");
        targetSel = SEARCH_BY_VIEW.commands;
      }
      const el = $(targetSel);
      if (el) { el.focus(); el.select(); }
    } else if (e.key === "Escape" && /INPUT|TEXTAREA/.test(tag)) {
      document.activeElement.blur();
    }
  });

  let activeFlowId = DATA.reading_guide[0]?.id || "";
  const renderReadingGuide = () => {
    $("#flow-tabs").innerHTML = DATA.reading_guide.map((f) => {
      const cls = f.id === activeFlowId ? "active" : "";
      return `<button class="flow-tab ${cls}" data-flow="${esc(f.id)}">` +
        `<div style="display:flex;justify-content:space-between;` +
        `align-items:center;"><span class="cmd">${esc(f.command)}</span>` +
        `<span class="badge">${esc(f.duration)}</span></div>` +
        `<span class="ftitle">${esc(f.title)}</span></button>`;
    }).join("");
    $$(".flow-tab", $("#flow-tabs")).forEach((btn) => {
      btn.addEventListener("click", () => {
        activeFlowId = btn.dataset.flow;
        renderReadingGuide();
      });
    });

    const flow = DATA.reading_guide.find((f) => f.id === activeFlowId)
      || DATA.reading_guide[0];
    if (!flow) return;
    const stepsHtml = flow.steps.map((s) => {
      const docHtml = s.docstring
        ? `<p style="margin:0.3rem 0 0;font-size:0.86rem;color:var(--ink-faint);` +
          `font-style:italic;">"${esc(s.docstring)}"</p>`
        : "";
      return `<article class="step-card"><div class="step-num">${s.index}</div>` +
        `<div><div class="step-header"><div>` +
        `<span class="step-title">${esc(s.title)}</span>` +
        `<span class="badge" style="margin-left:0.45rem;">${esc(s.role)}</span>` +
        `</div><a class="badge accent" href="${esc(s.url)}" target="_blank" ` +
        `rel="noopener">${esc(s.file)}:${s.lineno}&ndash;${s.end_lineno} ↗</a>` +
        `</div><p style="margin:0.35rem 0 0;color:var(--ink-muted);">` +
        `${esc(s.detail)}</p>${docHtml}` +
        `<pre class="step-sig"><code>${esc(s.signature)}</code></pre>` +
        `</div></article>`;
    }).join("");
    $("#flow-detail").innerHTML =
      `<div class="card" style="margin-bottom:0.9rem;">` +
      `<div style="display:flex;justify-content:space-between;flex-wrap:wrap;` +
      `gap:0.5rem;align-items:center;"><div>` +
      `<span class="badge accent">${esc(flow.command)}</span> ` +
      `<span class="badge teal">${esc(flow.subsystem)}</span>` +
      `<strong style="margin-left:0.4rem;font-size:1.1rem;">` +
      `${esc(flow.title)}</strong></div>` +
      `<span style="color:var(--ink-faint);font-size:0.85rem;">` +
      `${flow.steps.length} verified AST hops</span></div>` +
      `<p style="margin:0.5rem 0 0;color:var(--ink-muted);">` +
      `${esc(flow.tagline)}</p></div>` +
      `<div class="flow-timeline">${stepsHtml}</div>`;
  };
  renderReadingGuide();

  const modByName = Object.fromEntries(
    DATA.architecture.modules.map((m) => [m.name, m])
  );
  let archSubsystem = "All";
  let archLayer = "all";
  let archQuery = "";
  let selectedMod = modByName["app"]
    ? "app" : (DATA.architecture.modules[0]?.name || "");

  const renderArchSubsystems = () => {
    const subs = ["All", ...DATA.architecture.subsystems];
    $("#arch-subsystems").innerHTML = subs.map((s) =>
      `<button class="chip ${s === archSubsystem ? "active" : ""}" ` +
      `data-sub="${esc(s)}">${esc(s)}</button>`
    ).join("");
    $$(".chip", $("#arch-subsystems")).forEach((btn) => {
      btn.addEventListener("click", () => {
        archSubsystem = btn.dataset.sub;
        renderArchitecture();
      });
    });
  };

  const getFilteredModules = () => {
    const q = archQuery.trim().toLowerCase();
    return DATA.architecture.modules.filter((m) => {
      if (archSubsystem !== "All" && m.subsystem !== archSubsystem) return false;
      if (archLayer !== "all" && String(m.layer) !== archLayer) return false;
      if (!q) return true;
      if (m.name.toLowerCase().includes(q)) return true;
      if (m.docstring.toLowerCase().includes(q)) return true;
      return m.public_symbols.some((s) => s.name.toLowerCase().includes(q));
    });
  };

  const renderArchSvg = (filtered) => {
    const svg = $("#arch-svg");
    const sel = modByName[selectedMod];
    const outgoingSet = new Set(sel ? sel.imports : []);
    const incomingSet = new Set(sel ? sel.dependents : []);
    const filteredSet = new Set(filtered.map((m) => m.name));
    const layers = DATA.architecture.layers;
    const bandH = 62;
    const padX = 115;
    const width = 820;
    const height = layers.length * bandH + 26;
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);

    const positions = {};
    let bandsHtml = "";
    layers.forEach((L, idx) => {
      const y = 12 + idx * bandH;
      const inLayer = filtered.filter((m) => m.layer === L.layer);
      const showNodes = inLayer.slice(0, 14);
      const extra = inLayer.length - showNodes.length;
      if (sel && sel.layer === L.layer
        && !showNodes.some((m) => m.name === sel.name)) {
        showNodes[showNodes.length - 1] = sel;
      }
      bandsHtml += `<g><rect x="8" y="${y}" width="${width - 16}" ` +
        `height="${bandH - 8}" rx="8" fill="var(--surface-alt)" ` +
        `stroke="var(--border)" />` +
        `<text x="20" y="${y + 23}" fill="var(--ink)" ` +
        `font-family="var(--font-mono)" font-size="12" font-weight="700">` +
        `${esc(L.code)}</text><text x="20" y="${y + 40}" ` +
        `fill="var(--ink-faint)" font-family="var(--font-sans)" font-size="10">` +
        `${inLayer.length} mods</text></g>`;
      const availW = width - padX - 42;
      const step = showNodes.length ? availW / showNodes.length : availW;
      showNodes.forEach((m, i) => {
        positions[m.name] = {
          x: padX + step * (i + 0.5),
          y: y + (bandH - 8) / 2,
        };
      });
      if (extra > 0) {
        bandsHtml += `<text x="${width - 16}" y="${y + 32}" text-anchor="end" ` +
          `fill="var(--ink-faint)" font-family="var(--font-mono)" ` +
          `font-size="10">+${extra}</text>`;
      }
    });

    let edgesHtml = "";
    if (sel && positions[sel.name]) {
      const p0 = positions[sel.name];
      sel.imports.forEach((dst) => {
        const p1 = positions[dst];
        if (!p1) return;
        const midY = (p0.y + p1.y) / 2;
        edgesHtml += `<path d="M ${p0.x} ${p0.y} C ${p0.x} ${midY}, ` +
          `${p1.x} ${midY}, ${p1.x} ${p1.y}" fill="none" ` +
          `stroke="var(--accent)" stroke-width="1.8" stroke-opacity="0.75" />`;
      });
      sel.dependents.forEach((src) => {
        const p1 = positions[src];
        if (!p1) return;
        const midY = (p0.y + p1.y) / 2;
        edgesHtml += `<path d="M ${p1.x} ${p1.y} C ${p1.x} ${midY}, ` +
          `${p0.x} ${midY}, ${p0.x} ${p0.y}" fill="none" stroke="var(--teal)" ` +
          `stroke-width="1.6" stroke-dasharray="4 3" stroke-opacity="0.8" />`;
      });
    }

    let nodesHtml = "";
    Object.entries(positions).forEach(([name, pos]) => {
      const isSel = name === selectedMod;
      const isOut = outgoingSet.has(name);
      const isIn = incomingSet.has(name);
      const fill = isSel ? "var(--accent)"
        : isOut ? "var(--accent-soft)"
        : isIn ? "var(--teal-soft)" : "var(--surface)";
      const stroke = isSel ? "var(--accent)"
        : isOut ? "var(--accent)"
        : isIn ? "var(--teal)" : "var(--border-strong)";
      const txtFill = isSel ? "#fff" : "var(--ink)";
      const label = name.length > 10 ? name.slice(0, 9) + "…" : name;
      const opacity = filteredSet.has(name) ? 1 : 0.45;
      nodesHtml += `<g class="svg-mod" data-mod="${esc(name)}" ` +
        `style="cursor:pointer;opacity:${opacity}">` +
        `<rect x="${pos.x - 36}" y="${pos.y - 13}" width="72" height="26" ` +
        `rx="6" fill="${fill}" stroke="${stroke}" ` +
        `stroke-width="${isSel ? 2 : 1}" />` +
        `<text x="${pos.x}" y="${pos.y + 4}" text-anchor="middle" ` +
        `fill="${txtFill}" font-family="var(--font-mono)" font-size="9.5" ` +
        `font-weight="${isSel ? 700 : 500}">${esc(label)}</text>` +
        `<title>${esc(name)}</title></g>`;
    });

    svg.innerHTML = bandsHtml + edgesHtml + nodesHtml;
    $$(".svg-mod", svg).forEach((g) => {
      g.addEventListener("click", () => {
        selectedMod = g.dataset.mod;
        renderArchitecture();
      });
    });
  };

  const renderInspector = () => {
    const m = modByName[selectedMod];
    if (!m) {
      $("#arch-inspector").innerHTML = "<p>Select a module to inspect.</p>";
      return;
    }
    const emptyMsg = (t) =>
      `<span style="color:var(--ink-faint);font-size:0.84rem;">${t}</span>`;
    const importsHtml = m.imports.length
      ? m.imports.map((d) =>
          `<button class="link-pill jump-mod" data-mod="${esc(d)}">` +
          `→ ${esc(d)}</button>`
        ).join("")
      : emptyMsg("None (pure leaf)");
    const depsHtml = m.dependents.length
      ? m.dependents.map((d) =>
          `<button class="link-pill jump-mod" data-mod="${esc(d)}">` +
          `← ${esc(d)}</button>`
        ).join("")
      : emptyMsg("Root entrypoint");
    const symsHtml = m.public_symbols.length
      ? m.public_symbols.map((s) =>
          `<a class="link-pill" href="${esc(s.url)}" target="_blank" ` +
          `rel="noopener">${esc(s.name)}:${s.lineno}</a>`
        ).join("")
      : emptyMsg("No public top-level symbols");
    const testsHtml = m.test_modules.length
      ? m.test_modules.map((t) =>
          `<a class="link-pill" href="${esc(t.url)}" target="_blank" ` +
          `rel="noopener">${esc(t.name)} ↗</a>`
        ).join("")
      : emptyMsg("Indirectly tested");

    $("#arch-inspector").innerHTML =
      `<div style="display:flex;justify-content:space-between;` +
      `align-items:flex-start;gap:0.5rem;"><div><h3>${esc(m.name)}</h3>` +
      `<div style="display:flex;gap:0.35rem;flex-wrap:wrap;">` +
      `<span class="badge accent">L${m.layer}</span>` +
      `<span class="badge teal">${esc(m.subsystem)}</span>` +
      `<span class="badge">${m.loc} LOC</span></div></div>` +
      `<a class="badge" href="${esc(m.url)}" target="_blank" ` +
      `rel="noopener">GitHub ↗</a></div>` +
      `<p style="margin:0.7rem 0 0;color:var(--ink-muted);font-size:0.9rem;">` +
      `${m.docstring ? esc(m.docstring) : "<em>No module docstring.</em>"}</p>` +
      `<div class="inspector-section"><h4>Static Metrics</h4>` +
      `<div class="metric-grid">` +
      `<div class="metric-box"><span class="k">Complexity</span>` +
      `<span class="v">${m.metrics.ruff_complexity}</span></div>` +
      `<div class="metric-box"><span class="k">Any Refs</span>` +
      `<span class="v">${m.metrics.any_refs}</span></div>` +
      `<div class="metric-box"><span class="k">Long Funcs</span>` +
      `<span class="v">${m.metrics.long_functions}</span></div>` +
      `</div></div>` +
      `<div class="inspector-section"><h4>Outgoing Imports ` +
      `(${m.imports.length})</h4><div>${importsHtml}</div></div>` +
      `<div class="inspector-section"><h4>Incoming Dependents ` +
      `(${m.dependents.length})</h4><div>${depsHtml}</div></div>` +
      `<div class="inspector-section"><h4>Public Symbols ` +
      `(${m.public_symbols.length})</h4>` +
      `<div style="max-height:170px;overflow-y:auto;">${symsHtml}</div></div>` +
      `<div class="inspector-section"><h4>Matching Tests ` +
      `(${m.test_modules.length})</h4><div>${testsHtml}</div></div>`;
    $$(".jump-mod", $("#arch-inspector")).forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedMod = btn.dataset.mod;
        renderArchitecture();
      });
    });
  };

  const renderArchitecture = () => {
    renderArchSubsystems();
    const filtered = getFilteredModules();
    renderArchSvg(filtered);
    $("#arch-count").textContent =
      `Showing ${filtered.length} of ${DATA.architecture.modules.length} ` +
      `live modules (orange = outgoing imports, teal = incoming dependents).`;
    $("#arch-grid").innerHTML = filtered.map((m) =>
      `<button class="mod-card ${m.name === selectedMod ? "selected" : ""}" ` +
      `data-mod="${esc(m.name)}"><div class="mname">${esc(m.name)}</div>` +
      `<div class="mmeta"><span>L${m.layer} · ${esc(m.subsystem)}</span>` +
      `<span>${m.loc} LOC</span></div></button>`
    ).join("");
    $$(".mod-card", $("#arch-grid")).forEach((btn) => {
      btn.addEventListener("click", () => {
        selectedMod = btn.dataset.mod;
        renderArchitecture();
      });
    });
    renderInspector();
  };
  $("#arch-search").addEventListener("input", (e) => {
    archQuery = e.target.value;
    renderArchitecture();
  });
  $("#arch-layer-filter").addEventListener("change", (e) => {
    archLayer = e.target.value;
    renderArchitecture();
  });
  renderArchitecture();

  const allCommands = [
    ...DATA.commands.prefix.map((c) => ({
      id: "prefix:" + c.qualified_name,
      kind: "prefix",
      label: c.usage,
      name: c.qualified_name,
      cog: c.cog,
      aliases: c.aliases,
      help: c.help,
      parameters: c.parameters,
      subcommands: c.subcommands || [],
      source: c.source,
    })),
    ...DATA.commands.slash.map((c) => ({
      id: c.kind + ":" + c.qualified_name,
      kind: c.kind === "context_menu" ? "context_menu" : "slash",
      label: (c.kind === "context_menu" ? "Context: " : "/") + c.qualified_name,
      name: c.qualified_name,
      cog: "Slash",
      aliases: [],
      help: c.description,
      parameters: c.parameters,
      subcommands: [],
      source: c.source,
    })),
  ];
  let cmdKind = "all";
  let cmdCog = "all";
  let cmdQuery = "";

  const cogSelect = $("#cmd-cog-filter");
  cogSelect.innerHTML = `<option value="all">All Cogs</option>` +
    DATA.commands.cogs.map((c) =>
      `<option value="${esc(c)}">${esc(c)}</option>`
    ).join("");
  cogSelect.addEventListener("change", (e) => {
    cmdCog = e.target.value;
    renderCommands();
  });
  $("#cmd-search").addEventListener("input", (e) => {
    cmdQuery = e.target.value;
    renderCommands();
  });
  $$("#cmd-kind-chips .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      cmdKind = btn.dataset.kind;
      $$("#cmd-kind-chips .chip").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      renderCommands();
    });
  });

  const renderCommands = () => {
    const q = cmdQuery.trim().toLowerCase();
    const list = allCommands.filter((c) => {
      if (cmdKind !== "all" && c.kind !== cmdKind) return false;
      if (cmdCog !== "all" && c.cog !== cmdCog) return false;
      if (!q) return true;
      const hay = [
        c.name, c.label, c.cog, c.help, ...c.aliases,
        ...c.parameters.flatMap((p) => [
          p.name, p.description, ...(p.choices || []),
        ]),
        ...c.subcommands.map((s) => s.name + " " + s.help),
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });
    $("#cmd-count").textContent =
      `Showing ${list.length} of ${allCommands.length} registered commands.`;
    $("#cmd-list").innerHTML = list.map((c) => {
      const kCls = c.kind === "prefix" ? "accent"
        : c.kind === "slash" ? "teal" : "";
      const aliasHtml = c.aliases.length
        ? `<div style="margin-top:0.4rem;font-size:0.8rem;` +
          `color:var(--ink-faint);">Aliases: ` +
          c.aliases.map((a) => `<code>?${esc(a)}</code>`).join(", ") + `</div>`
        : "";
      const helpHtml = c.help ? `<p class="cmd-help">${esc(c.help)}</p>` : "";
      const paramsHtml = c.parameters.length
        ? `<div class="param-list">` + c.parameters.map((p) => {
            const req = p.required ? " <strong>*</strong>"
              : p.default !== null ? ` <code>=${esc(p.default)}</code>` : "";
            const desc = p.description
              ? `<span style="color:var(--ink-muted);"> — ` +
                `${esc(p.description)}</span>`
              : "";
            const ch = p.choices && p.choices.length
              ? `<div style="margin-top:0.2rem;font-size:0.74rem;` +
                `color:var(--ink-faint);">Choices (${p.choices.length}): ` +
                `${esc(p.choices.slice(0, 8).join(" · "))}` +
                `${p.choices.length > 8 ? " …" : ""}</div>`
              : "";
            return `<div class="param-item"><code>${esc(p.name)}</code>` +
              `${req}${desc}${ch}</div>`;
          }).join("") + `</div>`
        : "";
      const subsHtml = c.subcommands.length
        ? `<div style="margin-top:0.55rem;font-size:0.82rem;` +
          `color:var(--ink-muted);">Subcommands: ` +
          c.subcommands.map((s) =>
            `<a class="link-pill" href="${esc(s.source.url)}" target="_blank" ` +
            `rel="noopener">?${esc(s.name)}</a>`
          ).join("") + `</div>`
        : "";
      return `<article class="cmd-card"><div class="cmd-top"><div>` +
        `<span class="badge ${kCls}">${esc(c.kind)}</span>` +
        `<span class="cmd-usage" style="margin-left:0.4rem;">` +
        `${esc(c.label)}</span></div>` +
        `<div style="display:flex;gap:0.35rem;align-items:center;` +
        `flex-wrap:wrap;"><span class="badge">${esc(c.cog)}</span>` +
        `<a class="badge" href="${esc(c.source.url)}" target="_blank" ` +
        `rel="noopener">${esc(c.source.file)}:${c.source.lineno} ↗</a>` +
        `</div></div>${aliasHtml}${helpHtml}${paramsHtml}${subsHtml}</article>`;
    }).join("");
  };
  renderCommands();

  let activeMachineKey = "guild_voice";
  let smState = DATA.state_machines.guild_voice.initial_state;
  let smHistory = [];
  let smLastEdge = null;

  const currentMachine = () => DATA.state_machines[activeMachineKey];
  const findTransition = (from, event) =>
    currentMachine().transitions.find(
      (t) => t.from === from && t.event === event
    );

  const renderStateSvg = () => {
    const m = currentMachine();
    const svg = $("#sm-svg");
    const coords = activeMachineKey === "guild_voice"
      ? {
          "Disconnected": [95, 150],
          "IdleInVC": [250, 150],
          "MusicOwned(playing)": [430, 58],
          "MusicOwned(paused)": [595, 58],
          "KaraokeOwned(playing)": [430, 150],
          "KaraokeOwned(paused)": [595, 150],
          "GameShowOwned": [430, 245],
        }
      : {
          "WorkerStopped": [125, 150],
          "WorkerStarting(gen=1)": [340, 150],
          "WorkerReady(gen=1)": [555, 150],
        };

    const uniqueEdges = new Map();
    m.transitions.forEach((t) => {
      if (t.from === t.to) return;
      const key = t.from + "->" + t.to;
      if (!uniqueEdges.has(key)) uniqueEdges.set(key, t);
    });

    let edgeSvg = `<defs>` +
      `<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" ` +
      `markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
      `<path d="M 0 1 L 10 5 L 0 9 z" fill="var(--border-strong)"/></marker>` +
      `<marker id="arr-hi" viewBox="0 0 10 10" refX="9" refY="5" ` +
      `markerWidth="6" markerHeight="6" orient="auto-start-reverse">` +
      `<path d="M 0 1 L 10 5 L 0 9 z" fill="var(--accent)"/></marker></defs>`;

    uniqueEdges.forEach((t) => {
      const a = coords[t.from];
      const b = coords[t.to];
      if (!a || !b) return;
      const isLast = smLastEdge && smLastEdge.from === t.from
        && smLastEdge.to === t.to;
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const cx = (a[0] + b[0]) / 2 - dy * 0.12;
      const cy = (a[1] + b[1]) / 2 + dx * 0.12;
      const color = isLast ? "var(--accent)" : "var(--border-strong)";
      const marker = isLast ? "arr-hi" : "arr";
      edgeSvg += `<path d="M ${a[0]} ${a[1]} Q ${cx} ${cy} ${b[0]} ${b[1]}" ` +
        `fill="none" stroke="${color}" stroke-width="${isLast ? 2.6 : 1.1}" ` +
        `stroke-opacity="${isLast ? 1 : 0.48}" marker-end="url(#${marker})" />`;
    });

    let nodeSvg = "";
    m.states.forEach((s) => {
      const pt = coords[s.id] || [340, 150];
      const active = s.id === smState;
      const w = s.id.length > 18 ? 142 : 126;
      const fill = active ? "var(--accent)" : "var(--surface)";
      const stroke = active ? "var(--accent)" : "var(--border-strong)";
      const txtFill = active ? "#fff" : "var(--ink)";
      nodeSvg += `<g class="sm-node" data-state="${esc(s.id)}" ` +
        `style="cursor:pointer;">` +
        `<rect x="${pt[0] - w / 2}" y="${pt[1] - 20}" width="${w}" height="40" ` +
        `rx="10" fill="${fill}" stroke="${stroke}" ` +
        `stroke-width="${active ? 2.5 : 1.3}" />` +
        `<text x="${pt[0]}" y="${pt[1] + 4}" text-anchor="middle" ` +
        `fill="${txtFill}" font-family="var(--font-mono)" font-size="10.5" ` +
        `font-weight="${active ? 700 : 500}">${esc(s.id)}</text></g>`;
    });
    svg.innerHTML = edgeSvg + nodeSvg;
    $$(".sm-node", svg).forEach((g) => {
      g.addEventListener("click", () => {
        smState = g.dataset.state;
        smLastEdge = null;
        renderStateMachine();
      });
    });
  };

  const renderStateTable = () => {
    const m = currentMachine();
    const q = ($("#sm-table-search").value || "").trim().toLowerCase();
    const onlyChanges = $("#sm-only-changes").checked;
    const rows = m.transitions.filter((t) => {
      if (onlyChanges && !t.changed) return false;
      if (!q) return true;
      return [t.from, t.event, t.to, ...t.effects]
        .join(" ").toLowerCase().includes(q);
    });
    $("#sm-table-body").innerHTML = rows.map((t) => {
      const hi = t.from === smState ? "background:var(--accent-soft);" : "";
      const effs = t.effects.length
        ? t.effects.map((e) => `<span class="badge teal">${esc(e)}</span>`).join(" ")
        : "<span style='color:var(--ink-faint);'>—</span>";
      return `<tr style="${hi}"><td class="mono">${esc(t.from)}</td>` +
        `<td class="mono">${esc(t.event)}</td>` +
        `<td class="mono">${esc(t.to)}</td><td>${effs}</td></tr>`;
    }).join("");
  };

  const renderStateMachine = () => {
    const m = currentMachine();
    $("#sm-source-link").href = m.source_url;
    $("#sm-source-link").textContent = m.source_label + " ↗";
    $("#sm-current-state").textContent = smState;
    renderStateSvg();

    $("#sm-events").innerHTML = m.events.map((ev) => {
      const tr = findTransition(smState, ev.id);
      const mutates = tr && tr.changed;
      return `<button class="event-btn ${mutates ? "mutates" : ""}" ` +
        `data-event="${esc(ev.id)}">` +
        `<span class="ename">${esc(ev.id)}</span>` +
        `<span class="edesc">${esc(ev.description)}</span></button>`;
    }).join("");
    $$(".event-btn", $("#sm-events")).forEach((btn) => {
      btn.addEventListener("click", () => {
        const tr = findTransition(smState, btn.dataset.event);
        if (!tr) return;
        smHistory.unshift({ ...tr, step: smHistory.length + 1 });
        smLastEdge = tr;
        smState = tr.to;
        renderStateMachine();
      });
    });

    const last = smHistory[0];
    $("#sm-last-effects").innerHTML = last
      ? (last.effects.length
          ? last.effects.map((e) =>
              `<span class="badge teal" style="margin:0.15rem;">${esc(e)}</span>`
            ).join("")
          : `<span class="badge">No side effects ` +
            `(${esc(last.from)} → ${esc(last.to)})</span>`)
      : `<span style="color:var(--ink-faint);font-size:0.86rem;">` +
        `Fire any event to inspect emitted effects.</span>`;

    $("#sm-history").innerHTML = smHistory.length
      ? smHistory.map((h) => {
          const eff = h.effects.length
            ? `<div style="margin-top:0.25rem;">` +
              h.effects.map((e) => `<span class="badge teal">${esc(e)}</span>`)
                .join(" ") + `</div>`
            : "";
          return `<div class="history-row">` +
            `<div><strong class="mono">#${h.step} ${esc(h.event)}</strong></div>` +
            `<div class="mono" style="font-size:0.78rem;color:var(--ink-muted);">` +
            `${esc(h.from)} → ${esc(h.to)}</div>${eff}</div>`;
        }).join("")
      : `<div style="color:var(--ink-faint);font-size:0.85rem;">` +
        `No transitions fired yet.</div>`;

    renderStateTable();
  };

  $$("#sm-switcher .chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMachineKey = btn.dataset.machine;
      $$("#sm-switcher .chip").forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      smState = currentMachine().initial_state;
      smHistory = [];
      smLastEdge = null;
      renderStateMachine();
    });
  });
  $("#sm-reset").addEventListener("click", () => {
    smState = currentMachine().initial_state;
    smHistory = [];
    smLastEdge = null;
    renderStateMachine();
  });
  $("#sm-undo").addEventListener("click", () => {
    const prev = smHistory.shift();
    if (prev) {
      smState = prev.from;
      smLastEdge = smHistory[0] || null;
      renderStateMachine();
    }
  });
  $("#sm-table-search").addEventListener("input", renderStateTable);
  $("#sm-only-changes").addEventListener("change", renderStateTable);
  renderStateMachine();

  let activeProfileId = DATA.config.profiles[0].id;
  const cfgValues = {};
  const cfgEnabled = {};

  const applyProfile = (profileId) => {
    activeProfileId = profileId;
    const prof = DATA.config.profiles.find((p) => p.id === profileId)
      || DATA.config.profiles[0];
    DATA.config.variables.forEach((v) => {
      if (Object.prototype.hasOwnProperty.call(prof.values, v.name)) {
        cfgValues[v.name] = prof.values[v.name];
        cfgEnabled[v.name] = true;
      } else {
        cfgValues[v.name] = v.example_value || v.default || "";
        cfgEnabled[v.name] = v.enabled_by_default;
      }
    });
    renderConfig();
  };

  const buildEnvText = () => {
    const prof = DATA.config.profiles.find((p) => p.id === activeProfileId);
    const out = [
      `# Capyslop configuration — Profile: ${prof ? prof.name : "Custom"}`,
      "# Save to ~/.config/discord-bot/capyslop.env and chmod 600",
      "",
    ];
    DATA.config.sections.forEach((sec) => {
      const vars = DATA.config.variables.filter(
        (v) => v.section === sec && cfgEnabled[v.name]
      );
      if (!vars.length) return;
      out.push(`# ── ${sec} ──`);
      vars.forEach((v) => { out.push(`${v.name}=${cfgValues[v.name] ?? ""}`); });
      out.push("");
    });
    return out.join("\n").trimEnd() + "\n";
  };

  const renderConfig = () => {
    $("#cfg-profiles").innerHTML = DATA.config.profiles.map((p) =>
      `<button class="profile-card ${p.id === activeProfileId ? "active" : ""}" ` +
      `data-profile="${esc(p.id)}">` +
      `<div style="display:flex;justify-content:space-between;` +
      `align-items:center;gap:0.4rem;"><strong>${esc(p.name)}</strong>` +
      `<span class="badge teal">${esc(p.badge)}</span></div>` +
      `<p style="margin:0.35rem 0 0;font-size:0.84rem;color:var(--ink-muted);">` +
      `${esc(p.description)}</p></button>`
    ).join("");
    $$(".profile-card", $("#cfg-profiles")).forEach((btn) => {
      btn.addEventListener("click", () => applyProfile(btn.dataset.profile));
    });

    const q = ($("#cfg-search").value || "").trim().toLowerCase();
    let html = "";
    DATA.config.sections.forEach((sec) => {
      const vars = DATA.config.variables.filter((v) =>
        v.section === sec && (
          !q || (v.name + " " + v.description + " " + sec)
            .toLowerCase().includes(q)
        )
      );
      if (!vars.length) return;
      html += `<h3 style="margin:1.1rem 0 0.25rem;font-size:0.95rem;` +
        `color:var(--accent);">${esc(sec)}</h3>`;
      vars.forEach((v) => {
        const val = cfgValues[v.name] ?? "";
        const enabled = !!cfgEnabled[v.name];
        let control = "";
        if (v.type === "bool") {
          control = `<select class="env-input cfg-val" data-var="${esc(v.name)}">` +
            `<option value="1" ${val === "1" ? "selected" : ""}>` +
            `1 (enabled)</option>` +
            `<option value="0" ${val !== "1" ? "selected" : ""}>` +
            `0 (disabled)</option></select>`;
        } else if (v.choices && v.choices.length) {
          control = `<select class="env-input cfg-val" data-var="${esc(v.name)}">` +
            v.choices.map((ch) =>
              `<option value="${esc(ch)}" ${val === ch ? "selected" : ""}>` +
              `${esc(ch)}</option>`
            ).join("") + `</select>`;
        } else if (v.type === "int") {
          const minA = v.minimum !== null ? `min="${v.minimum}"` : "";
          const maxA = v.maximum !== null ? `max="${v.maximum}"` : "";
          control = `<input class="env-input cfg-val" type="number" ` +
            `data-var="${esc(v.name)}" value="${esc(val)}" ${minA} ${maxA}>`;
        } else {
          control = `<input class="env-input cfg-val" type="text" ` +
            `data-var="${esc(v.name)}" value="${esc(val)}">`;
        }
        html += `<div class="env-row"><div>` +
          `<label style="display:inline-flex;align-items:center;gap:0.4rem;` +
          `cursor:pointer;"><input class="cfg-toggle" type="checkbox" ` +
          `data-var="${esc(v.name)}" ${enabled ? "checked" : ""}>` +
          `<strong class="mono">${esc(v.name)}</strong></label>` +
          `<a class="badge" style="margin-left:0.35rem;" ` +
          `href="${esc(v.source_url)}" target="_blank" rel="noopener">` +
          `${esc(v.source_label)}</a>` +
          `<div style="font-size:0.82rem;color:var(--ink-muted);` +
          `margin-top:0.2rem;">${esc(v.description)}</div></div>` +
          `<div>${control}</div></div>`;
      });
    });
    $("#cfg-form").innerHTML = html;
    $$(".cfg-toggle", $("#cfg-form")).forEach((el) => {
      el.addEventListener("change", () => {
        cfgEnabled[el.dataset.var] = el.checked;
        $("#cfg-preview").textContent = buildEnvText();
      });
    });
    $$(".cfg-val", $("#cfg-form")).forEach((el) => {
      el.addEventListener("input", () => {
        cfgValues[el.dataset.var] = el.value;
        cfgEnabled[el.dataset.var] = true;
        const sel = `.cfg-toggle[data-var="${CSS.escape(el.dataset.var)}"]`;
        const cb = $(sel, $("#cfg-form"));
        if (cb) cb.checked = true;
        $("#cfg-preview").textContent = buildEnvText();
      });
    });
    $("#cfg-preview").textContent = buildEnvText();
  };
  $("#cfg-search").addEventListener("input", renderConfig);
  $("#cfg-copy").addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(buildEnvText());
      $("#cfg-copy").textContent = "Copied!";
      setTimeout(() => { $("#cfg-copy").textContent = "Copy"; }, 1400);
    } catch (_) {}
  });
  $("#cfg-download").addEventListener("click", () => {
    const blob = new Blob([buildEnvText()], { type: "text/plain;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "capyslop.env";
    a.click();
    URL.revokeObjectURL(a.href);
  });
  applyProfile(activeProfileId);

  const ver = DATA.verification;
  const docCov = ver.docstring_coverage;
  const modPct = docCov.total_modules
    ? Math.round((docCov.documented_modules / docCov.total_modules) * 100) : 0;
  const symPct = docCov.total_public_symbols
    ? Math.round(
        (docCov.documented_public_symbols / docCov.total_public_symbols) * 100
      )
    : 0;

  $("#ver-summary").innerHTML =
    `<div class="card"><div style="font-size:0.78rem;text-transform:uppercase;` +
    `color:var(--ink-faint);">Architecture Gate</div>` +
    `<div style="margin-top:0.35rem;"><span class="badge ` +
    `${ver.gate_passed ? "ok" : "bad"}" style="font-size:0.95rem;">` +
    `${ver.gate_passed ? "PASSING" : "FAILING"}</span></div>` +
    `<div style="margin-top:0.4rem;font-size:0.84rem;color:var(--ink-muted);">` +
    `${ver.live_modules} live modules · ${ver.total_loc.toLocaleString()} LOC` +
    `</div></div>` +
    `<div class="card"><div style="font-size:0.78rem;text-transform:uppercase;` +
    `color:var(--ink-faint);">Test Targets</div>` +
    `<div class="mono" style="font-size:1.45rem;font-weight:700;` +
    `margin-top:0.2rem;">${ver.tests.total_tests.toLocaleString()}</div>` +
    `<div style="font-size:0.84rem;color:var(--ink-muted);">` +
    `${ver.tests.total_files} test files · ${ver.tests.total_classes} classes` +
    `</div></div>` +
    `<div class="card"><div style="font-size:0.78rem;text-transform:uppercase;` +
    `color:var(--ink-faint);">Module Docstrings</div>` +
    `<div class="mono" style="font-size:1.45rem;font-weight:700;` +
    `margin-top:0.2rem;">${modPct}%</div>` +
    `<div style="font-size:0.84rem;color:var(--ink-muted);">` +
    `${docCov.documented_modules} / ${docCov.total_modules} modules</div></div>` +
    `<div class="card"><div style="font-size:0.78rem;text-transform:uppercase;` +
    `color:var(--ink-faint);">Public Symbol Docstrings</div>` +
    `<div class="mono" style="font-size:1.45rem;font-weight:700;` +
    `margin-top:0.2rem;">${symPct}%</div>` +
    `<div style="font-size:0.84rem;color:var(--ink-muted);">` +
    `${docCov.documented_public_symbols} / ${docCov.total_public_symbols} ` +
    `symbols</div></div>`;

  $("#ver-invariants").innerHTML = [
    ...ver.zero_tolerance.map((z) =>
      `<tr><td>${esc(z.name)}</td><td class="mono">${z.value}</td>` +
      `<td class="mono">0 (zero-tolerance)</td><td>` +
      `<span class="badge ${z.ok ? "ok" : "bad"}">` +
      `${z.ok ? "PASS" : "FAIL"}</span></td></tr>`
    ),
    ...ver.ratchets.map((r) =>
      `<tr><td>${esc(r.name)}</td><td class="mono">${r.current}</td>` +
      `<td class="mono">≤ ${r.ceiling} (ratchet)</td><td>` +
      `<span class="badge ${r.ok ? "ok" : "bad"}">` +
      `${r.ok ? "WITHIN" : "REGRESSED"}</span></td></tr>`
    ),
  ].join("");

  $("#ver-gates").innerHTML = ver.gates.map((g) =>
    `<tr><td><strong>${esc(g.name)}</strong>` +
    `<div style="font-size:0.8rem;color:var(--ink-faint);">` +
    `${esc(g.summary)}</div></td><td><code>${esc(g.command)}</code></td>` +
    `<td><a class="badge" href="${esc(g.url)}" target="_blank" rel="noopener">` +
    `${esc(g.source_label)} ↗</a></td></tr>`
  ).join("");

  $("#ver-docs").innerHTML = docCov.by_layer.map((row) => {
    const pct = row.modules
      ? Math.round((row.documented_modules / row.modules) * 100) : 0;
    return `<div style="margin-bottom:0.75rem;">` +
      `<div style="display:flex;justify-content:space-between;font-size:0.84rem;">` +
      `<span><strong class="mono">${esc(row.code)}</strong> · ` +
      `${row.documented_modules}/${row.modules} modules · ` +
      `${row.documented_symbols}/${row.public_symbols} symbols</span>` +
      `<span class="mono">${pct}%</span></div>` +
      `<div class="bar-track"><div class="bar-fill" style="width:${pct}%">` +
      `</div></div></div>`;
  }).join("");

  const renderVerTests = () => {
    const q = ($("#ver-test-search").value || "").trim().toLowerCase();
    const list = ver.tests.files.filter(
      (f) => !q || f.name.toLowerCase().includes(q)
    );
    $("#ver-tests").innerHTML = list.map((f) =>
      `<tr><td><a class="mono" href="${esc(f.url)}" target="_blank" ` +
      `rel="noopener">${esc(f.name)}</a></td>` +
      `<td class="mono">${f.tests}</td><td class="mono">${f.loc}</td></tr>`
    ).join("");
  };
  $("#ver-test-search").addEventListener("input", renderVerTests);
  renderVerTests();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
