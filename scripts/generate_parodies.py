#!/usr/bin/env python3
"""Generate, broadcast-master (-14 LUFS Opus), and install Capyslop parody tracks.

Usage:
  GEMINI_PAID_API_KEYS="key1,key2" python3 scripts/generate_parodies.py
  python3 scripts/generate_parodies.py \\
    --key-file ~/.config/discord-bot/gemini-paid-keys --sync-desktop
  python3 scripts/generate_parodies.py spongebob babyshark --clip
  python3 scripts/generate_parodies.py --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from friendbot.parody import parody_audio_dir  # noqa: E402
from scripts.parody_studio import (  # noqa: E402
    CLIP_LYRIA_MODEL,
    DEFAULT_LYRIA_MODEL,
    STUDIO_PROMPTS,
    PaidKeyPool,
    ParodyStudioError,
    check_prompt_ip_clean,
    generate_and_install_song,
    load_paid_api_keys,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Paid Tier 1 Lyria 3.5 studio tracks for ?parody."
    )
    parser.add_argument(
        "songs",
        nargs="*",
        default=list(STUDIO_PROMPTS),
        help="Song keys to generate (default: all new children's song parodies).",
    )
    parser.add_argument(
        "--key-file",
        type=Path,
        default=None,
        help="Path to multi-line Paid Tier 1 Google API key file.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: ~/.local/share/discord-bot/parodies).",
    )
    parser.add_argument(
        "--clip",
        action="store_true",
        help="Use lyria-3-clip-preview (30s, $0.04) instead of lyria-3.5 ($0.08).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate tracks even if <key>.ogg already exists in out-dir.",
    )
    parser.add_argument(
        "--sync-desktop",
        action="store_true",
        help="Copy generated .ogg files to desktop's parodies directory.",
    )
    parser.add_argument(
        "--desktop-host",
        default="desktop",
        help="SSH host alias for --sync-desktop (default: desktop).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=3,
        help="Max concurrent Lyria requests (default: 3).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate prompts and show plan without calling the Gemini API.",
    )
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> int:
    out_dir: Path = args.out_dir if args.out_dir is not None else parody_audio_dir()
    model = CLIP_LYRIA_MODEL if args.clip else DEFAULT_LYRIA_MODEL
    unit_cost = 0.04 if args.clip else 0.08

    for key in args.songs:
        if key not in STUDIO_PROMPTS:
            known = ", ".join(sorted(STUDIO_PROMPTS))
            print(f"ERROR: unknown song {key!r} (available: {known})", file=sys.stderr)
            return 2
        flagged = check_prompt_ip_clean(STUDIO_PROMPTS[key].prompt)
        if flagged:
            print(
                f"ERROR: prompt for {key!r} contains forbidden terms: {flagged}",
                file=sys.stderr,
            )
            return 2

    targets: list[str] = []
    for key in args.songs:
        dest = out_dir / f"{key}.ogg"
        if dest.is_file() and not args.overwrite:
            print(
                f"[skip] {key}: {dest} already exists (use --overwrite to regenerate)"
            )
            continue
        targets.append(key)

    if args.dry_run:
        est = len(targets) * unit_cost
        print(
            f"[dry-run] model={model} targets={targets} out_dir={out_dir} "
            f"est_cost=${est:.2f}"
        )
        return 0

    if not targets:
        print("All requested parody tracks already exist.")
        return 0

    keys = load_paid_api_keys(key_file=args.key_file)
    if not keys:
        print(
            "ERROR: No Paid Tier 1 Google API keys found. Provide GEMINI_PAID_API_KEYS "
            "or --key-file ~/.config/discord-bot/gemini-paid-keys.",
            file=sys.stderr,
        )
        return 1

    print(
        f"Loaded {len(keys)} Paid Tier 1 API key(s). Generating {len(targets)} song(s) "
        f"with {model} (~${len(targets) * unit_cost:.2f}) -> {out_dir}"
    )
    pool = PaidKeyPool(keys)
    sem = asyncio.Semaphore(max(1, int(args.concurrency)))
    generated_paths: list[Path] = []
    failed: list[tuple[str, str]] = []

    async def _one(key: str) -> None:
        async with sem:
            print(f"==> Generating {key} ({model})...", flush=True)
            try:
                out_path, result, metrics = await generate_and_install_song(
                    key,
                    pool,
                    audio_dir=out_dir,
                    model_override=model,
                )
            except (ParodyStudioError, OSError, RuntimeError, ValueError) as exc:
                failed.append((key, str(exc)))
                print(f"    FAIL {key}: {exc}", file=sys.stderr, flush=True)
                return
            generated_paths.append(out_path)
            print(
                f"    OK {out_path.name}: {metrics.duration_sec:.2f}s | "
                f"{metrics.codec_name} {metrics.sample_rate}Hz "
                f"{metrics.channels}ch | "
                f"{metrics.integrated_lufs:.1f} LUFS | "
                f"peak {metrics.true_peak_db:.1f} dBFS | "
                f"{metrics.size_bytes / 1024:.0f} KiB "
                f"(key #{result.key_index + 1})",
                flush=True,
            )
            if result.returned_lyrics:
                preview = " / ".join(
                    line.strip()
                    for line in result.returned_lyrics.splitlines()
                    if line.strip() and not line.strip().startswith("[")
                )[:160]
                print(f"    Lyrics preview: {preview}", flush=True)

    await asyncio.gather(*(_one(k) for k in targets))
    if failed:
        print(f"Completed with {len(failed)} failure(s): {failed}", file=sys.stderr)
        return 1

    if args.sync_desktop and generated_paths:
        remote_dir = "~/.local/share/discord-bot/parodies"
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", args.desktop_host, f"mkdir -p {remote_dir}"],
            check=True,
        )
        subprocess.run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                *(str(p) for p in generated_paths),
                f"{args.desktop_host}:{remote_dir}/",
            ],
            check=True,
        )
        print(
            f"Synced {len(generated_paths)} track(s) "
            f"to {args.desktop_host}:{remote_dir}/"
        )
    return 0


def main() -> int:
    return asyncio.run(_run(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
