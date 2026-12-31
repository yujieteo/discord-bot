from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_FILE_LOC = 700
MAX_FUNC_LOC = 80
COMPLEXITY_RULES = "C901,PLR0911,PLR0912,PLR0915"
DIRECTIVE_PREFIXES = (
    "#!",
    "# type: ignore",
    "# pyright:",
    "# noqa",
    "# ruff: noqa",
    "# pragma: no cover",
    "# fmt: off",
    "# fmt: on",
    "# fmt: skip",
    "# SAFETY:",
    "# INVARIANT:",
)
TYPE_IGNORE_RE = re.compile(r"^#\s*type:\s*ignore\b")

LAYER_MAP: dict[str, int] = {
    "ask_errors": 0,
    "ask_text": 0,
    "caprules": 0,
    "capy_messages": 0,
    "config": 0,
    "conlangs": 0,
    "continuity": 0,
    "discord_md": 0,
    "engagement": 0,
    "fast": 0,
    "frames": 0,
    "game_text": 0,
    "limits": 0,
    "math_debug": 0,
    "math_themes": 0,
    "message_text": 0,
    "messages": 0,
    "music_search": 0,
    "news": 0,
    "party_text": 0,
    "personas": 0,
    "phases": 0,
    "quip_text": 0,
    "retirement": 0,
    "scenes": 0,
    "social_messages": 0,
    "speculate": 0,
    "search_ref_seed": 1,
    "search_refs": 1,
    "search_store": 1,
    "storage": 1,
    "storage_activity": 1,
    "storage_capy": 1,
    "storage_clips": 1,
    "storage_cryptic": 1,
    "storage_database": 1,
    "storage_memory": 1,
    "storage_models": 1,
    "storage_projects": 1,
    "storage_scenes": 1,
    "storage_schema": 1,
    "storage_tidy": 1,
    "storage_usage": 1,
    "storage_voice": 1,
    "ask_client": 2,
    "autotune": 2,
    "bot_players": 2,
    "capgames": 2,
    "capywordle_engine": 2,
    "capywordle_text": 2,
    "clips_media": 2,
    "cryptic_engine": 2,
    "gemini_api": 2,
    "gemini_live": 2,
    "image_prompts": 2,
    "image_worker": 2,
    "karaoke_dsp": 2,
    "karaoke_ir": 2,
    "karaoke_phonetics": 2,
    "karaoke_search": 2,
    "karaoke_stage": 2,
    "karaoke_video": 2,
    "karaoke_worker": 2,
    "kokoro": 2,
    "kokoro_audio": 2,
    "math_engine": 2,
    "minigames": 2,
    "parody": 2,
    "priorities_engine": 2,
    "quip_engine": 2,
    "quip_judge": 2,
    "search_cas": 2,
    "search_math": 2,
    "search_sources": 2,
    "search_text": 2,
    "sfx": 2,
    "skit": 2,
    "speech": 2,
    "vc_arbiter": 2,
    "vc_stage": 2,
    "voice": 2,
    "voice_filters": 2,
    "voice_mixer": 2,
    "wordle_analyse_engine": 2,
    "wordle_engine": 2,
    "wordle_exact": 2,
    "ask_history": 3,
    "capy_awards": 3,
    "capy_commands": 3,
    "capy_context": 3,
    "capy_delivery": 3,
    "capy_dreams": 3,
    "capy_gifts": 3,
    "capy_judgement": 3,
    "capy_replies": 3,
    "capy_scenes": 3,
    "capy_text": 3,
    "capy_types": 3,
    "channel_governor": 3,
    "cog_protocols": 3,
    "math_debug_ui": 3,
    "menus": 3,
    "music_playlists": 3,
    "priorities_ui": 3,
    "ui": 3,
    "ui_parts": 3,
    "vc_helpers": 3,
    "about": 4,
    "ask": 4,
    "capy": 4,
    "capywordle": 4,
    "clips": 4,
    "cryptic": 4,
    "gameshow": 4,
    "imagegen": 4,
    "karaoke": 4,
    "music": 4,
    "priorities": 4,
    "purge": 4,
    "search": 4,
    "tidy": 4,
    "tts": 4,
    "wordle": 4,
    "wordle_analyse": 4,
    "app": 5,
    "bot": 5,
    "help": 5,
    "hub": 5,
    "slash": 5,
}

DYNAMIC_LAYER_PREFIXES: tuple[tuple[str, int], ...] = (
    ("storage_", 1),
    ("fast_", 0),
    ("slash_", 5),
    ("capy_", 3),
    ("clips_", 3),
    ("tts_", 3),
    ("voice_", 2),
    ("music_", 2),
    ("karaoke_", 2),
    ("gameshow_", 3),
    ("search_", 2),
    ("math_", 2),
    ("parody_", 2),
    ("wordle_", 2),
    ("quip_", 2),
)


@dataclass(frozen=True, slots=True)
class FileMetrics:
    comments: int
    type_ignores: int
    any_refs: int
    over_700_loc: int
    long_functions: int
    ruff_complexity: int


@dataclass(frozen=True, slots=True)
class Snapshot:
    files: dict[str, FileMetrics]
    unreachable: list[str]
    cycles: list[list[str]]
    unmapped: list[str]
    dag_violations: list[str]
    raw_loc: dict[str, int]


def layer_of(module_name: str) -> int | None:
    if module_name in LAYER_MAP:
        return LAYER_MAP[module_name]
    if module_name.endswith(("_views", "_ui", "_cards")):
        return 3
    for prefix, layer in DYNAMIC_LAYER_PREFIXES:
        if module_name.startswith(prefix):
            return layer
    return None


def discover_modules(root: Path) -> dict[str, Path]:
    modules: dict[str, Path] = {}
    bot_path = root / "bot.py"
    if bot_path.is_file():
        modules["bot"] = bot_path
    pkg_dir = root / "friendbot"
    if pkg_dir.is_dir():
        for path in sorted(pkg_dir.glob("*.py")):
            if path.stem != "__init__":
                modules[path.stem] = path
    return modules


def extract_imports(path: Path, known: set[str]) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tc_ids = _type_checking_node_ids(tree)
    runtime: set[str] = set()
    all_imports: set[str] = set()
    for node in ast.walk(tree):
        targets = _import_targets(node, known)
        if not targets:
            continue
        all_imports.update(targets)
        if id(node) not in tc_ids:
            runtime.update(targets)
    return runtime, all_imports


def _type_checking_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            expr = ast.unparse(node.test)
            if expr == "TYPE_CHECKING" or expr.endswith(".TYPE_CHECKING"):
                for sub in ast.walk(node):
                    ids.add(id(sub))
    return ids


def _import_targets(node: ast.AST, known: set[str]) -> list[str]:
    found: list[str] = []
    if isinstance(node, ast.ImportFrom) and node.module:
        parts = node.module.split(".")
        if parts[0] == "friendbot":
            if len(parts) >= 2 and parts[1] in known:
                found.append(parts[1])
            elif len(parts) == 1:
                found.extend(a.name for a in node.names if a.name in known)
    elif isinstance(node, ast.Import):
        for alias in node.names:
            parts = alias.name.split(".")
            if len(parts) >= 2 and parts[0] == "friendbot" and parts[1] in known:
                found.append(parts[1])
    return found


def find_unreachable(graph: dict[str, set[str]], modules: set[str]) -> list[str]:
    seeds = [m for m in ("bot", "app") if m in modules]
    visited: set[str] = set(seeds)
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        for nxt in graph.get(cur, ()):
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    return sorted(m for m in modules if m not in visited)


def find_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    cycles: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index_counter
        indices[node] = index_counter
        lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                member = stack.pop()
                on_stack.remove(member)
                comp.append(member)
                if member == node:
                    break
            if len(comp) > 1:
                cycles.append(sorted(comp))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return cycles


def _is_directive_comment(raw: str) -> bool:
    stripped = raw.strip()
    if TYPE_IGNORE_RE.match(stripped):
        return True
    return any(stripped.startswith(prefix) for prefix in DIRECTIVE_PREFIXES)


def count_comments(path: Path) -> tuple[int, int]:
    comments = 0
    type_ignores = 0
    with path.open("rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type != tokenize.COMMENT:
                continue
            text = tok.string.strip()
            if TYPE_IGNORE_RE.match(text):
                type_ignores += 1
            elif not _is_directive_comment(text):
                comments += 1
    return comments, type_ignores


def _is_any_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "Any":
        return True
    if isinstance(node, ast.Attribute) and node.attr == "Any":
        return True
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "cast"
        and bool(node.args)
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "Any"
    )


def analyze_ast_metrics(path: Path) -> tuple[int, int, int]:
    source = path.read_text(encoding="utf-8")
    loc = len(source.splitlines())
    tree = ast.parse(source, filename=str(path))
    any_refs = 0
    long_functions = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = node.end_lineno or node.lineno
            if end - node.lineno + 1 > MAX_FUNC_LOC:
                long_functions += 1
        elif _is_any_node(node):
            any_refs += 1
    return loc, any_refs, long_functions


def collect_ruff_complexity(root: Path, targets: list[Path]) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not targets:
        return counts
    ruff_bin = shutil.which("ruff")
    if ruff_bin is None:
        raise RuntimeError("ruff executable not found on PATH")
    rel_targets = [str(p.relative_to(root)) for p in targets]
    proc = subprocess.run(
        [
            ruff_bin,
            "check",
            "--no-cache",
            "--select",
            COMPLEXITY_RULES,
            "--output-format",
            "json",
            *rel_targets,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode not in (0, 1):
        raise RuntimeError(f"ruff failed ({proc.returncode}): {proc.stderr.strip()}")
    payload = json.loads(proc.stdout or "[]")
    for item in payload:
        fpath = Path(item["filename"]).resolve()
        try:
            rel = str(fpath.relative_to(root.resolve()))
        except ValueError:
            rel = item["filename"]
        counts[rel] = counts.get(rel, 0) + 1
    return counts


def scan_repository(root: Path) -> Snapshot:
    modules = discover_modules(root)
    known = set(modules)
    all_graph: dict[str, set[str]] = {}
    dag_violations: list[str] = []
    unmapped: list[str] = []
    for mod, path in sorted(modules.items()):
        _, all_imps = extract_imports(path, known)
        all_imps.discard(mod)
        all_graph[mod] = all_imps
        src_layer = layer_of(mod)
        if src_layer is None:
            unmapped.append(mod)
            continue
        for dst in sorted(all_imps):
            dst_layer = layer_of(dst)
            if dst_layer is None:
                continue
            if dst_layer > src_layer or (src_layer == 4 and dst_layer == 4):
                dag_violations.append(f"{mod}->{dst}")

    unreachable = find_unreachable(all_graph, known)
    cycles = find_cycles(all_graph)
    ordered_paths = [modules[m] for m in sorted(modules)]
    complexity_map = collect_ruff_complexity(root, ordered_paths)

    files: dict[str, FileMetrics] = {}
    raw_loc: dict[str, int] = {}
    for path in ordered_paths:
        rel = str(path.relative_to(root))
        comments, type_ignores = count_comments(path)
        loc, any_refs, long_funcs = analyze_ast_metrics(path)
        raw_loc[rel] = loc
        files[rel] = FileMetrics(
            comments=comments,
            type_ignores=type_ignores,
            any_refs=any_refs,
            over_700_loc=max(0, loc - MAX_FILE_LOC),
            long_functions=long_funcs,
            ruff_complexity=complexity_map.get(rel, 0),
        )
    return Snapshot(
        files=files,
        unreachable=unreachable,
        cycles=cycles,
        unmapped=sorted(unmapped),
        dag_violations=sorted(set(dag_violations)),
        raw_loc=raw_loc,
    )


def load_baseline(path: Path) -> tuple[dict[str, FileMetrics], list[str]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = {
        rel: FileMetrics(
            comments=int(vals["comments"]),
            type_ignores=int(vals["type_ignores"]),
            any_refs=int(vals["any_refs"]),
            over_700_loc=int(vals["over_700_loc"]),
            long_functions=int(vals["long_functions"]),
            ruff_complexity=int(vals["ruff_complexity"]),
        )
        for rel, vals in raw.get("files", {}).items()
    }
    dag_violations = [str(x) for x in raw.get("dag_violations", [])]
    return files, dag_violations


def serialize_baseline(snap: Snapshot) -> str:
    payload = {
        "schema_version": 1,
        "limits": {"max_file_loc": MAX_FILE_LOC, "max_func_loc": MAX_FUNC_LOC},
        "dag_violations": snap.dag_violations,
        "files": {rel: asdict(metrics) for rel, metrics in sorted(snap.files.items())},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def evaluate_regressions(
    snap: Snapshot,
    base_files: dict[str, FileMetrics],
    base_dag: list[str],
) -> list[str]:
    errors: list[str] = []
    if snap.unreachable:
        errors.append(f"Unreachable modules: {', '.join(snap.unreachable)}")
    for cycle in snap.cycles:
        errors.append(f"Import cycle detected: {' -> '.join(cycle)}")
    if snap.unmapped:
        errors.append(
            f"Unmapped modules (add to LAYER_MAP): {', '.join(snap.unmapped)}"
        )
    allowed_dag = set(base_dag)
    for edge in snap.dag_violations:
        if edge not in allowed_dag:
            errors.append(f"New DAG violation: {edge}")
    for rel, cur in sorted(snap.files.items()):
        prev = base_files.get(rel)
        if prev is None:
            errors.extend(_check_new_file(rel, cur))
            continue
        errors.extend(_check_existing_file(rel, cur, prev))
    return errors


def _check_new_file(rel: str, cur: FileMetrics) -> list[str]:
    errs: list[str] = []
    if cur.comments > 0:
        errs.append(f"New file {rel} has {cur.comments} non-directive comment(s)")
    if cur.type_ignores > 0:
        errs.append(f"New file {rel} has {cur.type_ignores} # type: ignore(s)")
    if cur.any_refs > 0:
        errs.append(f"New file {rel} has {cur.any_refs} Any/cast(Any) ref(s)")
    if cur.over_700_loc > 0:
        errs.append(f"New file {rel} exceeds {MAX_FILE_LOC} LOC (+{cur.over_700_loc})")
    if cur.long_functions > 0:
        errs.append(
            f"New file {rel} has {cur.long_functions} function(s) > {MAX_FUNC_LOC} LOC"
        )
    if cur.ruff_complexity > 0:
        errs.append(
            f"New file {rel} has {cur.ruff_complexity} ruff complexity finding(s)"
        )
    return errs


def _check_existing_file(rel: str, cur: FileMetrics, prev: FileMetrics) -> list[str]:
    checks = (
        ("comments", cur.comments, prev.comments),
        ("type_ignores", cur.type_ignores, prev.type_ignores),
        ("any_refs", cur.any_refs, prev.any_refs),
        ("over_700_loc", cur.over_700_loc, prev.over_700_loc),
        ("long_functions", cur.long_functions, prev.long_functions),
        ("ruff_complexity", cur.ruff_complexity, prev.ruff_complexity),
    )
    return [
        f"{rel}: {name} increased ({old} -> {new})"
        for name, new, old in checks
        if new > old
    ]


def print_report(snap: Snapshot) -> None:
    total_comments = sum(m.comments for m in snap.files.values())
    total_ignores = sum(m.type_ignores for m in snap.files.values())
    total_any = sum(m.any_refs for m in snap.files.values())
    files_over_700 = sum(1 for m in snap.files.values() if m.over_700_loc > 0)
    total_long_funcs = sum(m.long_functions for m in snap.files.values())
    total_complexity = sum(m.ruff_complexity for m in snap.files.values())
    print("=== Capyslop Architecture & Slop Guardrails Report ===")
    print(f"  live_modules          : {len(snap.files)}")
    print(f"  unreachable_modules   : {len(snap.unreachable)}")
    print(f"  import_cycles         : {len(snap.cycles)}")
    print(f"  unmapped_modules      : {len(snap.unmapped)}")
    print(f"  dag_violations        : {len(snap.dag_violations)}")
    print(f"  non_directive_comments: {total_comments}")
    print(f"  type_ignores          : {total_ignores}")
    print(f"  any_refs              : {total_any}")
    print(f"  files_over_700_loc    : {files_over_700}")
    print(f"  functions_over_80_loc : {total_long_funcs}")
    print(f"  ruff_complexity       : {total_complexity}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Enforce Capyslop reachability, 6-layer DAG, and zero-slop ratchets."
        )
    )
    parser.add_argument("--check", action="store_true", help="Check against baseline")
    parser.add_argument("--report", action="store_true", help="Print telemetry report")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write updated baseline (ratchet down only unless --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow baseline updates even when metrics increase",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Path to .arch-baseline.json",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    baseline_path = (
        args.baseline.resolve()
        if args.baseline is not None
        else root / ".arch-baseline.json"
    )
    snap = scan_repository(root)
    if args.report or (not args.check and not args.update_baseline):
        print_report(snap)
    if args.update_baseline:
        if baseline_path.is_file() and not args.force:
            base_files, base_dag = load_baseline(baseline_path)
            regressions = evaluate_regressions(snap, base_files, base_dag)
            if regressions:
                for msg in regressions:
                    print(f"ERROR: {msg}", file=sys.stderr)
                return 1
        elif not args.force:
            hard = evaluate_regressions(snap, snap.files, snap.dag_violations)
            if hard:
                for msg in hard:
                    print(f"ERROR: {msg}", file=sys.stderr)
                return 1
        baseline_path.write_text(serialize_baseline(snap), encoding="utf-8")
        print(f"Updated baseline at {baseline_path}")
    if args.check:
        if not baseline_path.is_file():
            print(f"ERROR: missing baseline file {baseline_path}", file=sys.stderr)
            return 1
        base_files, base_dag = load_baseline(baseline_path)
        errors = evaluate_regressions(snap, base_files, base_dag)
        if errors:
            for msg in errors:
                print(f"FAIL: {msg}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
