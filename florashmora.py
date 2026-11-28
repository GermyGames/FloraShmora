#!/usr/bin/env python3
"""
florashmora.py — Unified CLI entry point for FloraShmora.

Lets an agent or developer execute a procedural botanical generator script
and automatically run triangle-budget auditing + 4-panel visual diagnostics
in a single command.

Usage:
  python florashmora.py run examples/stylized_oak.py --budget 800
  python florashmora.py run examples/phyllotaxis_fern.py --budget 450
  python florashmora.py inspect output/StylizedOak/StylizedOak.glb --budget 800 --out oak_preview.png
  python florashmora.py smoke
"""

from __future__ import annotations

import argparse
import runpy
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.inspect_flora import build_flora_diagnostic_sheet


def _snapshot_mesh_files(search_dirs: List[Path]) -> dict[Path, float]:
    """Record modification timestamps of all .glb and .ply files in search directories."""
    state: dict[Path, float] = {}
    for base in search_dirs:
        if not base.exists():
            continue
        for ext in ("*.glb", "*.ply"):
            for p in base.rglob(ext):
                try:
                    state[p.resolve()] = p.stat().st_mtime
                except OSError:
                    pass
    return state


def cmd_run(args: argparse.Namespace) -> int:
    script_path = args.script.resolve()
    if not script_path.exists():
        print(f"[FloraShmora] Error: Script not found: {script_path}", file=sys.stderr)
        return 1

    watch_dirs = [REPO_ROOT / "output", REPO_ROOT / "dist", Path.cwd()]
    if args.watch_dir:
        watch_dirs.append(args.watch_dir.resolve())

    before = _snapshot_mesh_files(watch_dirs)
    start_time = time.time()

    rel = script_path.relative_to(REPO_ROOT) if script_path.is_relative_to(REPO_ROOT) else script_path
    print(f"[FloraShmora] Running botanical generator: {rel}")
    runpy.run_path(str(script_path), run_name="__main__")

    after = _snapshot_mesh_files(watch_dirs)
    produced: List[Path] = []
    for path, mtime in sorted(after.items()):
        if path not in before or mtime > before[path] or mtime >= start_time - 0.5:
            produced.append(path)

    if not produced:
        print(
            "[FloraShmora] Warning: No new or updated .glb/.ply files detected. "
            "Pass --watch-dir if your script writes outside ./output, ./dist, or the current directory.",
            file=sys.stderr,
        )
        return 0

    out_dir = args.out_dir.resolve() if args.out_dir else None
    exit_code = 0

    for mesh_file in produced:
        if args.out and len(produced) == 1:
            preview_path = args.out.resolve()
        elif out_dir:
            preview_path = out_dir / f"{mesh_file.stem}_preview.png"
        else:
            preview_path = mesh_file.parent / f"{mesh_file.stem}_preview.png"

        saved, rep = build_flora_diagnostic_sheet(
            mesh_file,
            preview_path,
            budget_limit=args.budget,
            width=args.width,
            height=args.height,
        )
        within_budget = rep.triangle_count <= rep.budget_limit
        status = "PASS" if within_budget else "OVER-BUDGET"
        print(
            f"[FloraShmora] Inspected {mesh_file.name} [{status}: {rep.triangle_count}/{rep.budget_limit} tris] -> {saved} "
            f"(ground_wind_max={rep.ground_wind_max:.3f}, ao=[{rep.ao_min:.2f}, {rep.ao_max:.2f}])"
        )
        if not within_budget:
            exit_code = 2

    return exit_code


def cmd_inspect(args: argparse.Namespace) -> int:
    mesh_path = args.mesh_file.resolve()
    if not mesh_path.exists():
        print(f"[FloraShmora] Error: Mesh file not found: {mesh_path}", file=sys.stderr)
        return 1

    out_path = args.out.resolve() if args.out else mesh_path.parent / f"{mesh_path.stem}_preview.png"
    saved, rep = build_flora_diagnostic_sheet(
        mesh_path,
        out_path,
        budget_limit=args.budget,
        width=args.width,
        height=args.height,
    )
    within_budget = rep.triangle_count <= rep.budget_limit
    status = "PASS" if within_budget else "OVER-BUDGET"
    print(
        f"[FloraShmora] Inspected {mesh_path.name} [{status}: {rep.triangle_count}/{rep.budget_limit} tris] -> {saved} "
        f"(ground_wind_max={rep.ground_wind_max:.3f}, ao=[{rep.ao_min:.2f}, {rep.ao_max:.2f}])"
    )
    return 0 if within_budget else 2


def cmd_smoke(args: argparse.Namespace) -> int:
    smoke_script = REPO_ROOT / "scripts" / "flora_builder.py"
    sub_args = argparse.Namespace(
        script=smoke_script,
        out=None,
        out_dir=args.out_dir,
        watch_dir=None,
        budget=args.budget,
        width=args.width,
        height=args.height,
    )
    return cmd_run(sub_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="florashmora",
        description="Procedural botanical mesh generation with closed-loop vertex-channel & triangle-budget diagnostics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Execute a botanical generator script and audit all produced meshes")
    p_run.add_argument("script", type=Path, help="Path to Python botanical generator script")
    p_run.add_argument("--budget", type=int, default=800, help="Target triangle budget (default: 800)")
    p_run.add_argument("--out", type=Path, default=None, help="Explicit output PNG path (when 1 mesh is produced)")
    p_run.add_argument("--out-dir", type=Path, default=None, help="Directory to write *_preview.png files")
    p_run.add_argument("--watch-dir", type=Path, default=None, help="Extra directory to scan for output meshes")
    p_run.add_argument("--width", type=int, default=1600, help="Diagnostic sheet width (default: 1600)")
    p_run.add_argument("--height", type=int, default=1040, help="Diagnostic sheet height (default: 1040)")
    p_run.set_defaults(func=cmd_run)

    p_ins = sub.add_parser("inspect", help="Audit an existing .glb or .ply and render the 4-panel diagnostic sheet")
    p_ins.add_argument("mesh_file", type=Path, help="Path to .glb or .ply file")
    p_ins.add_argument("--budget", type=int, default=800, help="Target triangle budget (default: 800)")
    p_ins.add_argument("--out", type=Path, default=None, help="Output PNG path (default: <mesh>_preview.png)")
    p_ins.add_argument("--width", type=int, default=1600, help="Diagnostic sheet width (default: 1600)")
    p_ins.add_argument("--height", type=int, default=1040, help="Diagnostic sheet height (default: 1040)")
    p_ins.set_defaults(func=cmd_inspect)

    p_smk = sub.add_parser("smoke", help="Run built-in botanical smoke test and render diagnostic preview")
    p_smk.add_argument("--budget", type=int, default=800, help="Target triangle budget (default: 800)")
    p_smk.add_argument("--out-dir", type=Path, default=None, help="Directory to write *_preview.png files")
    p_smk.add_argument("--width", type=int, default=1600, help="Diagnostic sheet width (default: 1600)")
    p_smk.add_argument("--height", type=int, default=1040, help="Diagnostic sheet height (default: 1040)")
    p_smk.set_defaults(func=cmd_smoke)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
