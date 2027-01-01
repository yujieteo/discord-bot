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

SCHEMA_VERSION = 2
MAX_FILE_LOC = 700
MAX_FUNC_LOC = 80
MAX_NESTING_DEPTH = 5
MAX_FUNC_PARAMS = 5
MAX_CLASS_SELF_ATTRS = 15
HOOK_PROBE_SUFFIXES = ("_stop", "_skip", "_pause")
HOOK_PROBE_PREFIXES = ("super_",)
V2_RATCHET_FIELDS: tuple[str, ...] = (
    "reexport_shims",
    "excess_nesting",
    "too_many_params",
    "positional_bool_args",
    "bloated_classes",
)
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
    "search_math": 0,
    "search_text": 0,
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
    "search_sources": 2,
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
    "math_debug_ui": 3,
    "menus": 3,
    "music_playlists": 3,
    "priorities_ui": 3,
    "ui": 3,
    "ui_parts": 3,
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
    reexport_shims: int = 0
    excess_nesting: int = 0
    too_many_params: int = 0
    positional_bool_args: int = 0
    bloated_classes: int = 0
    discarded_arbiter_effects: int = 0
    dynamic_hook_probes: int = 0


@dataclass(frozen=True, slots=True)
class AstFileMetrics:
    loc: int
    any_refs: int
    long_functions: int
    reexport_shims: int
    excess_nesting: int
    too_many_params: int
    positional_bool_args: int
    bloated_classes: int
    discarded_arbiter_effects: int
    dynamic_hook_probes: int


class BaselineFiles(dict[str, FileMetrics]):
    def __init__(
        self,
        items: dict[str, FileMetrics],
        *,
        untracked: dict[str, frozenset[str]] | None = None,
    ) -> None:
        super().__init__(items)
        self.untracked: dict[str, frozenset[str]] = untracked or {}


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


def _count_reexport_shims(node: ast.ImportFrom) -> int:
    is_internal = node.level > 0 or (
        node.module is not None
        and (node.module == "friendbot" or node.module.startswith("friendbot."))
    )
    if not is_internal:
        return 0
    return sum(1 for alias in node.names if alias.asname == alias.name)


def _walk_body_nesting(stmts: list[ast.stmt], depth: int) -> int:
    best = depth
    for stmt in stmts:
        best = max(best, _stmt_nesting(stmt, depth))
    return best


def _if_nesting(stmt: ast.If, depth: int) -> int:
    next_depth = depth + 1
    best = _walk_body_nesting(stmt.body, next_depth)
    orelse = stmt.orelse
    while (
        len(orelse) == 1
        and isinstance(orelse[0], ast.If)
        and orelse[0].col_offset == stmt.col_offset
    ):
        elif_node = orelse[0]
        best = max(best, _walk_body_nesting(elif_node.body, next_depth))
        orelse = elif_node.orelse
    if orelse:
        best = max(best, _walk_body_nesting(orelse, next_depth))
    return best


def _stmt_nesting(stmt: ast.stmt, depth: int) -> int:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return depth
    if isinstance(stmt, ast.If):
        return _if_nesting(stmt, depth)
    next_depth = depth + 1
    if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
        return max(
            _walk_body_nesting(stmt.body, next_depth),
            _walk_body_nesting(stmt.orelse, next_depth),
        )
    if isinstance(stmt, (ast.Try, ast.TryStar)):
        branches = [stmt.body, stmt.orelse, stmt.finalbody]
        branches.extend(handler.body for handler in stmt.handlers)
        return max(_walk_body_nesting(body, next_depth) for body in branches)
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return _walk_body_nesting(stmt.body, next_depth)
    if isinstance(stmt, ast.Match):
        return max(
            (_walk_body_nesting(case.body, next_depth) for case in stmt.cases),
            default=next_depth,
        )
    return depth


def _max_control_nesting(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    return _walk_body_nesting(fn.body, 0)


def _count_non_self_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    all_params = [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
    return sum(1 for arg in all_params if arg.arg not in ("self", "cls"))


def _is_none_expr(expr: ast.expr) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is None


def _is_bool_annotation(ann: ast.expr | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name) and ann.id == "bool":
        return True
    if isinstance(ann, ast.Constant) and ann.value == "bool":
        return True
    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        return (_is_bool_annotation(ann.left) and _is_none_expr(ann.right)) or (
            _is_none_expr(ann.left) and _is_bool_annotation(ann.right)
        )
    if (
        isinstance(ann, ast.Subscript)
        and isinstance(ann.value, ast.Name)
        and ann.value.id == "Optional"
    ):
        return _is_bool_annotation(ann.slice)
    return False


def _count_positional_bool_args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    pos_args = [*fn.args.posonlyargs, *fn.args.args]
    defaults = fn.args.defaults
    offset = len(pos_args) - len(defaults)
    count = 0
    for idx, arg in enumerate(pos_args):
        if arg.arg in ("self", "cls"):
            continue
        has_bool_default = False
        if idx >= offset:
            default_expr = defaults[idx - offset]
            has_bool_default = isinstance(default_expr, ast.Constant) and isinstance(
                default_expr.value, bool
            )
        if _is_bool_annotation(arg.annotation) or has_bool_default:
            count += 1
    return count


def _record_self_attr_target(target: ast.AST, attrs: set[str]) -> None:
    if (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    ):
        attrs.add(target.attr)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _record_self_attr_target(elt, attrs)
    elif isinstance(target, ast.Starred):
        _record_self_attr_target(target.value, attrs)


def _count_class_self_attrs(cls: ast.ClassDef) -> int:
    attrs: set[str] = set()
    stack: list[ast.AST] = list(ast.iter_child_nodes(cls))
    while stack:
        node = stack.pop()
        if isinstance(node, ast.ClassDef):
            continue
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _record_self_attr_target(target, attrs)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            _record_self_attr_target(node.target, attrs)
        stack.extend(ast.iter_child_nodes(node))
    return len(attrs)


def _is_discarded_arbiter_apply(node: ast.Expr) -> bool:
    val = node.value.value if isinstance(node.value, ast.Await) else node.value
    if not isinstance(val, ast.Call):
        return False
    func = val.func
    if not isinstance(func, ast.Attribute) or func.attr != "apply":
        return False
    target = func.value
    return (isinstance(target, ast.Attribute) and target.attr == "arbiter") or (
        isinstance(target, ast.Name) and target.id == "arbiter"
    )


def _is_dynamic_hook_probe(node: ast.Call) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "getattr"):
        return False
    if len(node.args) < 2:
        return False
    attr_arg = node.args[1]
    if not (isinstance(attr_arg, ast.Constant) and isinstance(attr_arg.value, str)):
        return False
    hook = attr_arg.value
    return hook.endswith(HOOK_PROBE_SUFFIXES) or hook.startswith(HOOK_PROBE_PREFIXES)


def _analyze_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[int, int, int, int]:
    end = node.end_lineno or node.lineno
    is_long = int(end - node.lineno + 1 > MAX_FUNC_LOC)
    is_nested = int(_max_control_nesting(node) > MAX_NESTING_DEPTH)
    has_many_params = int(_count_non_self_params(node) > MAX_FUNC_PARAMS)
    bool_args = _count_positional_bool_args(node)
    return is_long, is_nested, has_many_params, bool_args


def analyze_ast_metrics(path: Path) -> AstFileMetrics:
    source = path.read_text(encoding="utf-8")
    loc = len(source.splitlines())
    tree = ast.parse(source, filename=str(path))
    any_refs = 0
    long_functions = 0
    reexport_shims = 0
    excess_nesting = 0
    too_many_params = 0
    positional_bool_args = 0
    bloated_classes = 0
    discarded_arbiter_effects = 0
    dynamic_hook_probes = 0
    for node in ast.walk(tree):
        if _is_any_node(node):
            any_refs += 1
        if isinstance(node, ast.ImportFrom):
            reexport_shims += _count_reexport_shims(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_long, is_nested, has_many, bool_args = _analyze_function(node)
            long_functions += is_long
            excess_nesting += is_nested
            too_many_params += has_many
            positional_bool_args += bool_args
        elif (
            isinstance(node, ast.ClassDef)
            and _count_class_self_attrs(node) > MAX_CLASS_SELF_ATTRS
        ):
            bloated_classes += 1
        elif isinstance(node, ast.Expr) and _is_discarded_arbiter_apply(node):
            discarded_arbiter_effects += 1
        elif isinstance(node, ast.Call) and _is_dynamic_hook_probe(node):
            dynamic_hook_probes += 1
    return AstFileMetrics(
        loc=loc,
        any_refs=any_refs,
        long_functions=long_functions,
        reexport_shims=reexport_shims,
        excess_nesting=excess_nesting,
        too_many_params=too_many_params,
        positional_bool_args=positional_bool_args,
        bloated_classes=bloated_classes,
        discarded_arbiter_effects=discarded_arbiter_effects,
        dynamic_hook_probes=dynamic_hook_probes,
    )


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
        ast_metrics = analyze_ast_metrics(path)
        raw_loc[rel] = ast_metrics.loc
        files[rel] = FileMetrics(
            comments=comments,
            type_ignores=type_ignores,
            any_refs=ast_metrics.any_refs,
            over_700_loc=max(0, ast_metrics.loc - MAX_FILE_LOC),
            long_functions=ast_metrics.long_functions,
            ruff_complexity=complexity_map.get(rel, 0),
            reexport_shims=ast_metrics.reexport_shims,
            excess_nesting=ast_metrics.excess_nesting,
            too_many_params=ast_metrics.too_many_params,
            positional_bool_args=ast_metrics.positional_bool_args,
            bloated_classes=ast_metrics.bloated_classes,
            discarded_arbiter_effects=ast_metrics.discarded_arbiter_effects,
            dynamic_hook_probes=ast_metrics.dynamic_hook_probes,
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
    schema_version = int(raw.get("schema_version", 1))
    items: dict[str, FileMetrics] = {}
    untracked: dict[str, frozenset[str]] = {}
    for rel, vals in raw.get("files", {}).items():
        items[rel] = FileMetrics(
            comments=int(vals["comments"]),
            type_ignores=int(vals["type_ignores"]),
            any_refs=int(vals["any_refs"]),
            over_700_loc=int(vals["over_700_loc"]),
            long_functions=int(vals["long_functions"]),
            ruff_complexity=int(vals["ruff_complexity"]),
            reexport_shims=int(vals.get("reexport_shims", 0)),
            excess_nesting=int(vals.get("excess_nesting", 0)),
            too_many_params=int(vals.get("too_many_params", 0)),
            positional_bool_args=int(vals.get("positional_bool_args", 0)),
            bloated_classes=int(vals.get("bloated_classes", 0)),
            discarded_arbiter_effects=int(vals.get("discarded_arbiter_effects", 0)),
            dynamic_hook_probes=int(vals.get("dynamic_hook_probes", 0)),
        )
        if schema_version < SCHEMA_VERSION:
            missing = frozenset(k for k in V2_RATCHET_FIELDS if k not in vals)
            if missing:
                untracked[rel] = missing
    dag_violations = [str(x) for x in raw.get("dag_violations", [])]
    return BaselineFiles(items, untracked=untracked), dag_violations


def serialize_baseline(snap: Snapshot) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "limits": {
            "max_file_loc": MAX_FILE_LOC,
            "max_func_loc": MAX_FUNC_LOC,
            "max_nesting_depth": MAX_NESTING_DEPTH,
            "max_func_params": MAX_FUNC_PARAMS,
            "max_class_self_attrs": MAX_CLASS_SELF_ATTRS,
        },
        "dag_violations": snap.dag_violations,
        "files": {rel: asdict(metrics) for rel, metrics in sorted(snap.files.items())},
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def evaluate_hard_invariants(snap: Snapshot) -> list[str]:
    errors: list[str] = []
    if snap.unreachable:
        errors.append(f"Unreachable modules: {', '.join(snap.unreachable)}")
    for cycle in snap.cycles:
        errors.append(f"Import cycle detected: {' -> '.join(cycle)}")
    if snap.unmapped:
        errors.append(
            f"Unmapped modules (add to LAYER_MAP): {', '.join(snap.unmapped)}"
        )
    for edge in snap.dag_violations:
        errors.append(f"DAG violation (zero-tolerance): {edge}")
    for rel, cur in sorted(snap.files.items()):
        if cur.comments > 0:
            errors.append(
                f"{rel}: has {cur.comments} non-directive comment(s) (zero-tolerance)"
            )
        if cur.type_ignores > 0:
            errors.append(
                f"{rel}: has {cur.type_ignores} # type: ignore(s) (zero-tolerance)"
            )
        if cur.long_functions > 0:
            errors.append(
                f"{rel}: has {cur.long_functions} function(s) > {MAX_FUNC_LOC} LOC "
                "(zero-tolerance)"
            )
        if cur.discarded_arbiter_effects > 0:
            errors.append(
                f"{rel}: has {cur.discarded_arbiter_effects} discarded "
                "arbiter.apply() effect(s) (zero-tolerance)"
            )
        if cur.dynamic_hook_probes > 0:
            errors.append(
                f"{rel}: has {cur.dynamic_hook_probes} dynamic getattr "
                "hook probe(s) (zero-tolerance)"
            )
    return errors


def evaluate_regressions(
    snap: Snapshot,
    base_files: dict[str, FileMetrics],
    base_dag: list[str] | None = None,
) -> list[str]:
    del base_dag
    errors = evaluate_hard_invariants(snap)
    untracked = base_files.untracked if isinstance(base_files, BaselineFiles) else {}
    for rel, cur in sorted(snap.files.items()):
        prev = base_files.get(rel)
        if prev is None:
            errors.extend(_check_new_file(rel, cur))
            continue
        errors.extend(
            _check_existing_file(rel, cur, prev, untracked.get(rel, frozenset()))
        )
    return errors


def _check_new_file(rel: str, cur: FileMetrics) -> list[str]:
    checks = (
        (cur.any_refs, f"New file {rel} has {cur.any_refs} Any/cast(Any) ref(s)"),
        (
            cur.over_700_loc,
            f"New file {rel} exceeds {MAX_FILE_LOC} LOC (+{cur.over_700_loc})",
        ),
        (
            cur.ruff_complexity,
            f"New file {rel} has {cur.ruff_complexity} ruff complexity finding(s)",
        ),
        (
            cur.reexport_shims,
            f"New file {rel} has {cur.reexport_shims} re-export shim(s)",
        ),
        (
            cur.excess_nesting,
            f"New file {rel} has {cur.excess_nesting} function(s) exceeding "
            f"nesting depth {MAX_NESTING_DEPTH}",
        ),
        (
            cur.too_many_params,
            f"New file {rel} has {cur.too_many_params} function(s) with "
            f">= {MAX_FUNC_PARAMS + 1} params",
        ),
        (
            cur.positional_bool_args,
            f"New file {rel} has {cur.positional_bool_args} positional bool "
            "parameter(s)",
        ),
        (
            cur.bloated_classes,
            f"New file {rel} has {cur.bloated_classes} class(es) with "
            f"> {MAX_CLASS_SELF_ATTRS} self attributes",
        ),
    )
    return [msg for val, msg in checks if val > 0]


def _check_existing_file(
    rel: str,
    cur: FileMetrics,
    prev: FileMetrics,
    skipped: frozenset[str] = frozenset(),
) -> list[str]:
    checks = (
        ("any_refs", cur.any_refs, prev.any_refs),
        ("over_700_loc", cur.over_700_loc, prev.over_700_loc),
        ("ruff_complexity", cur.ruff_complexity, prev.ruff_complexity),
        ("reexport_shims", cur.reexport_shims, prev.reexport_shims),
        ("excess_nesting", cur.excess_nesting, prev.excess_nesting),
        ("too_many_params", cur.too_many_params, prev.too_many_params),
        (
            "positional_bool_args",
            cur.positional_bool_args,
            prev.positional_bool_args,
        ),
        ("bloated_classes", cur.bloated_classes, prev.bloated_classes),
    )
    return [
        f"{rel}: {name} increased ({old} -> {new})"
        for name, new, old in checks
        if name not in skipped and new > old
    ]


def print_report(snap: Snapshot) -> None:
    vals = list(snap.files.values())
    total_comments = sum(m.comments for m in vals)
    total_ignores = sum(m.type_ignores for m in vals)
    total_any = sum(m.any_refs for m in vals)
    files_over_700 = sum(1 for m in vals if m.over_700_loc > 0)
    total_long_funcs = sum(m.long_functions for m in vals)
    total_complexity = sum(m.ruff_complexity for m in vals)
    total_reexports = sum(m.reexport_shims for m in vals)
    total_nesting = sum(m.excess_nesting for m in vals)
    total_params = sum(m.too_many_params for m in vals)
    total_bool_args = sum(m.positional_bool_args for m in vals)
    total_bloated = sum(m.bloated_classes for m in vals)
    total_discarded_arbiter = sum(m.discarded_arbiter_effects for m in vals)
    total_hook_probes = sum(m.dynamic_hook_probes for m in vals)
    print("=== Capyslop Architecture & Slop Guardrails Report ===")
    print(f"  live_modules              : {len(snap.files)}")
    print(f"  unreachable_modules       : {len(snap.unreachable)}")
    print(f"  import_cycles             : {len(snap.cycles)}")
    print(f"  unmapped_modules          : {len(snap.unmapped)}")
    print(f"  dag_violations            : {len(snap.dag_violations)}")
    print(f"  non_directive_comments    : {total_comments}")
    print(f"  type_ignores              : {total_ignores}")
    print(f"  any_refs                  : {total_any}")
    print(f"  files_over_700_loc        : {files_over_700}")
    print(f"  functions_over_80_loc     : {total_long_funcs}")
    print(f"  ruff_complexity           : {total_complexity}")
    print(f"  reexport_shims            : {total_reexports}")
    print(f"  excess_nesting            : {total_nesting}")
    print(f"  too_many_params           : {total_params}")
    print(f"  positional_bool_args      : {total_bool_args}")
    print(f"  bloated_classes           : {total_bloated}")
    print(f"  discarded_arbiter_effects : {total_discarded_arbiter}")
    print(f"  dynamic_hook_probes       : {total_hook_probes}")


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
        hard = evaluate_hard_invariants(snap)
        if hard:
            for msg in hard:
                print(f"ERROR: {msg}", file=sys.stderr)
            return 1
        if baseline_path.is_file() and not args.force:
            base_files, base_dag = load_baseline(baseline_path)
            regressions = evaluate_regressions(snap, base_files, base_dag)
            if regressions:
                for msg in regressions:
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
