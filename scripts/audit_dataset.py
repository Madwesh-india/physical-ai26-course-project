#!/usr/bin/env python3
"""Audit a LeRobot v3.0 cutlery dataset for bad/truncated/outlier episodes and optionally remove them."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Default spawn bounds matching my_specs/object_pose.ttl
SPAWN_BOUNDS = {
    "fork": ((7.00, 7.10), (3.00, 3.10)),
    "knife": ((6.90, 7.00), (3.10, 3.20)),
}


def load_parquet_table(dataset_dir: Path) -> tuple[pa.Table, dict]:
    info_path = dataset_dir / "meta" / "info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}

    files = sorted(dataset_dir.glob("data/chunk-*/file-*.parquet"))
    if not files:
        # Fallback for older v2.1 per-episode layout
        files = sorted(dataset_dir.glob("data/chunk-*/episode_*.parquet"))
    if not files:
        sys.exit(f"No parquet files found under {dataset_dir / 'data'}")

    available = set(pq.read_schema(files[0]).names)
    wanted = [
        "episode_index",
        "frame_index",
        "timestamp",
        "action",
        "observation.state",
        "object_position.fork",
        "object_position.knife",
        "object_position.plate",
    ]
    cols = [c for c in wanted if c in available]
    tables = [pq.read_table(f, columns=cols) for f in files]
    return pa.concat_tables(tables), info


def col_to_np(table: pa.Table, name: str) -> np.ndarray | None:
    if name not in table.column_names:
        return None
    return np.asarray(table[name].to_pylist(), dtype=np.float64)


def parse_id_list(raw: str | None) -> set[int]:
    if not raw:
        return set()
    return {int(x.strip()) for x in raw.split(",") if x.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit and optionally clean a LeRobot cutlery dataset.")
    ap.add_argument("--dataset-dir", required=True, type=Path, help="Local dataset directory")
    ap.add_argument("--repo-id", required=True, help="Dataset repo_id (e.g. Madwesh/cutlery-fixedGenV1-human)")

    # Layout / task defaults
    ap.add_argument("--plate-xy", nargs=2, type=float, default=[7.0, 2.9], help="Fallback plate (x, y) if column missing")
    ap.add_argument("--side-offset", type=float, default=0.10, help="Target x offset from plate center")

    # Thresholds
    ap.add_argument("--min-frac", type=float, default=0.5, help="Flag if length < min_frac * median")
    ap.add_argument("--max-frac", type=float, default=2.5, help="Flag if length > max_frac * median")
    ap.add_argument("--min-frames", type=int, default=0, help="Hard minimum frame count (0 = disabled)")
    ap.add_argument("--max-frames", type=int, default=0, help="Hard maximum frame count (0 = disabled)")
    ap.add_argument("--spawn-tol", type=float, default=0.005, help="Spawn OOB tolerance in meters (default 5 mm)")
    ap.add_argument("--max-plate-dist", type=float, default=0.15, help="Max allowed final XY distance from plate (m)")
    ap.add_argument("--max-target-dist", type=float, default=0.08, help="Max allowed final XY distance from +/-x target (m)")
    ap.add_argument("--max-end-dz", type=float, default=0.04, help="Flag if final object z > rest_z + max_end_dz (saved in air)")
    ap.add_argument("--max-end-move", type=float, default=0.015, help="Flag if object moved > this (m) in last 5 frames")
    ap.add_argument("--max-workspace-dist", type=float, default=0.60, help="Flag if object ever goes > this XY distance from plate (m)")
    ap.add_argument("--max-z-drop", type=float, default=0.12, help="Flag if object ever drops > this (m) below table rest_z")
    ap.add_argument("--max-z-rise", type=float, default=0.55, help="Flag if object ever climbs > this (m) above table rest_z")
    ap.add_argument("--max-arm-jump", type=float, default=0.45, help="Flag if any arm joint jumps > this (rad) in 1 frame")
    ap.add_argument("--min-arm-path", type=float, default=0.15, help="Flag frozen episode if total arm motion < this (rad)")
    ap.add_argument("--skip-end-checks", action="store_true", help="Disable final placement/air checks")

    # Output & deletion
    ap.add_argument("--log", type=Path, default=None, help="Where to save pre-cut audit JSON")
    ap.add_argument("--delete", action="store_true", help="Run lerobot-edit-dataset delete_episodes")
    ap.add_argument("--only", default=None, help="Comma-separated episode IDs to delete (overrides auto-flagged list)")
    ap.add_argument("--exclude", default=None, help="Comma-separated flagged episode IDs to KEEP")
    ap.add_argument("--new-repo-id", default=None, help="Output repo_id (default: <repo-id>-clean)")
    ap.add_argument("--new-root", type=Path, default=None, help="Output folder (default: <dataset-dir>-clean)")
    ap.add_argument("--in-place", action="store_true", help="Modify original in place (moves old copy to *_old)")
    ap.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    args = ap.parse_args()

    ds_dir = args.dataset_dir.resolve()
    table, info = load_parquet_table(ds_dir)
    fps = float(info.get("fps", 0.0)) or None

    ep_raw = col_to_np(table, "episode_index").astype(np.int64)
    fr_raw = col_to_np(table, "frame_index").astype(np.int64)
    order = np.lexsort((fr_raw, ep_raw))

    ep_idx = ep_raw[order]
    fr_idx = fr_raw[order]
    ts = col_to_np(table, "timestamp")
    ts = ts[order] if ts is not None else None
    act = col_to_np(table, "action")
    act = act[order] if act is not None else None
    state = col_to_np(table, "observation.state")
    state = state[order] if state is not None else None

    obj_pos = {}
    for name in ("fork", "knife", "plate"):
        arr = col_to_np(table, f"object_position.{name}")
        if arr is not None:
            obj_pos[name] = arr[order]

    uniq_eps, starts, counts = np.unique(ep_idx, return_index=True, return_counts=True)
    lengths = counts.astype(np.float64)
    len_med = float(np.median(lengths))

    # Metadata consistency check
    meta_issues = []
    if "total_episodes" in info and info["total_episodes"] != len(uniq_eps):
        meta_issues.append(f"info.json total_episodes={info['total_episodes']} != parquet episodes={len(uniq_eps)}")
    if "total_frames" in info and info["total_frames"] != len(ep_idx):
        meta_issues.append(f"info.json total_frames={info['total_frames']} != parquet frames={len(ep_idx)}")

    # Compute resting Z baselines from frame 0 (robust against mid-air endings)
    rest_z = {}
    for name in ("fork", "knife"):
        if name in obj_pos:
            z0 = obj_pos[name][starts, 2]
            z0_fin = z0[np.isfinite(z0)]
            if len(z0_fin):
                rest_z[name] = float(np.median(z0_fin))

    # Print dataset summary so you can sanity-check thresholds
    print(f"=== Audit: {ds_dir} ===")
    print(f"Episodes: {len(uniq_eps)} | Frames: {len(ep_idx)} | fps: {fps or 'unknown'} | format: {info.get('codebase_version', '?')}")
    print(f"Columns found: {table.column_names}")
    print(
        f"Length (frames): min={int(lengths.min())} p5={int(np.percentile(lengths, 5))} "
        f"median={int(len_med)} p95={int(np.percentile(lengths, 95))} max={int(lengths.max())}"
    )
    if rest_z:
        print("Resting start z median:", ", ".join(f"{k}={v:.4f}" for k, v in rest_z.items()))
    for mi in meta_issues:
        print(f"[META WARNING] {mi}")

    # Collect stats for quick distribution display
    end_plate_dists = {k: [] for k in ("fork", "knife") if k in obj_pos}
    end_target_dists = {k: [] for k in ("fork", "knife") if k in obj_pos}
    max_jumps = []

    flagged: dict[int, dict] = {}
    info_notes: list[str] = []

    for ep, s, n in zip(uniq_eps.tolist(), starts.tolist(), counts.tolist()):
        e = s + n
        reasons: list[str] = []
        metrics: dict[str, object] = {"length": n}

        # 1. Truncated / overly long episodes
        if n < args.min_frac * len_med or (args.min_frames and n < args.min_frames):
            reasons.append(f"SHORT_EP({n} vs med {int(len_med)})")
        if n > args.max_frac * len_med or (args.max_frames and n > args.max_frames):
            reasons.append(f"LONG_EP({n} vs med {int(len_med)})")

        # 2. Frame index / timestamp continuity
        f = fr_idx[s:e]
        expected_f = np.arange(n, dtype=np.int64)
        if not np.array_equal(f, expected_f):
            reasons.append(f"BAD_FRAMES(start={int(f[0])},end={int(f[-1])},n={n})")
        if ts is not None and n > 1:
            t = ts[s:e]
            if not np.all(np.isfinite(t)):
                reasons.append("NON_FINITE_TS")
            else:
                dt = np.diff(t)
                if np.any(dt <= 0):
                    reasons.append(f"NON_MONO_TS(min_dt={dt.min():.4f})")
                elif fps and np.max(dt) > 3.0 / fps:
                    reasons.append(f"TS_GAP(max_dt={dt.max():.3f}s)")

        # 3. Non-finite values & action/state glitches
        for label, arr in (("action", act), ("state", state)):
            if arr is not None:
                seg = arr[s:e]
                if not np.all(np.isfinite(seg)):
                    reasons.append(f"NON_FINITE_{label.upper()}")
                    continue
                if n > 1 and seg.ndim == 2:
                    arm_dims = min(7, seg.shape[1])  # exclude gripper (dim 7) from jump check
                    diffs = np.abs(np.diff(seg[:, :arm_dims], axis=0))
                    mx = float(diffs.max())
                    if label == "state":
                        max_jumps.append(mx)
                        total_path = float(diffs.sum())
                        metrics["arm_path"] = round(total_path, 3)
                        if total_path < args.min_arm_path:
                            reasons.append(f"FROZEN(path={total_path:.3f})")
                    if mx > args.max_arm_jump:
                        reasons.append(f"{label.upper()}_JUMP(max={mx:.3f}rad)")

        # 4. Object position checks (spawn, mid-episode flight/fall, final pose/air/moving)
        if "plate" in obj_pos:
            plate_xy = obj_pos["plate"][e - 1, :2]
        else:
            plate_xy = np.array(args.plate_xy, dtype=np.float64)

        for name in ("fork", "knife"):
            if name not in obj_pos:
                continue
            xyz = obj_pos[name][s:e]
            if not np.all(np.isfinite(xyz)):
                reasons.append(f"NON_FINITE_{name.upper()}")
                continue

            # Spawn bounds
            p0 = xyz[0]
            (xmin, xmax), (ymin, ymax) = SPAWN_BOUNDS[name]
            strictly_oob = p0[0] < xmin or p0[0] > xmax or p0[1] < ymin or p0[1] > ymax
            hard_oob = (
                p0[0] < xmin - args.spawn_tol
                or p0[0] > xmax + args.spawn_tol
                or p0[1] < ymin - args.spawn_tol
                or p0[1] > ymax + args.spawn_tol
            )
            if hard_oob:
                reasons.append(f"{name.upper()}_SPAWN_OOB({p0[0]:.3f},{p0[1]:.3f})")
            elif strictly_oob:
                info_notes.append(f"ep {ep}: {name} spawn barely outside by <={args.spawn_tol*1000:.0f}mm ({p0[0]:.6f}, {p0[1]:.6f})")

            # Mid-episode crazy displacement / drop / physics explosion
            d_plate_all = np.linalg.norm(xyz[:, :2] - plate_xy[None, :], axis=1)
            max_ws = float(d_plate_all.max())
            if max_ws > args.max_workspace_dist:
                reasons.append(f"{name.upper()}_FAR_MIDWAY(max_d={max_ws:.3f}m)")
            if name in rest_z:
                rz = rest_z[name]
                if xyz[0, 2] < rz - 0.05 or xyz[0, 2] > rz + 0.05:
                    reasons.append(f"{name.upper()}_SPAWN_Z({xyz[0, 2]:.3f} vs {rz:.3f})")
                if xyz[:, 2].min() < rz - args.max_z_drop:
                    reasons.append(f"{name.upper()}_FELL_TABLE(min_z={xyz[:, 2].min():.3f})")
                if xyz[:, 2].max() > rz + args.max_z_rise:
                    reasons.append(f"{name.upper()}_FLY_HIGH(max_z={xyz[:, 2].max():.3f})")

            # Final state checks (detects saved mid-way / failed drops / wrong side)
            pe = xyz[-1]
            dx = float(pe[0] - plate_xy[0])
            pd = float(np.linalg.norm(pe[:2] - plate_xy))
            sign = -1.0 if name == "fork" else +1.0
            target_xy = plate_xy + np.array([sign * args.side_offset, 0.0])
            td = float(np.linalg.norm(pe[:2] - target_xy))
            end_plate_dists[name].append(pd)
            end_target_dists[name].append(td)
            metrics[f"{name}_end_plate_d"] = round(pd, 4)
            metrics[f"{name}_end_target_d"] = round(td, 4)
            metrics[f"{name}_end_dx"] = round(dx, 4)
            metrics[f"{name}_end_z"] = round(float(pe[2]), 4)

            if not args.skip_end_checks:
                wrong_side = (name == "fork" and dx >= 0.0) or (name == "knife" and dx <= 0.0)
                if wrong_side:
                    reasons.append(f"{name.upper()}_WRONG_SIDE(dx={dx:+.3f})")
                if pd > args.max_plate_dist:
                    reasons.append(f"{name.upper()}_FAR_PLATE(d={pd:.3f}m)")
                elif td > args.max_target_dist:
                    reasons.append(f"{name.upper()}_FAR_TARGET(d={td:.3f}m)")
                if name in rest_z:
                    dz_end = float(pe[2] - rest_z[name])
                    if dz_end > args.max_end_dz:
                        reasons.append(f"{name.upper()}_IN_AIR(dz={dz_end:+.3f}m)")
                    elif dz_end < -0.05:
                        reasons.append(f"{name.upper()}_BELOW_TABLE(dz={dz_end:+.3f}m)")
                if n >= 5:
                    end_move = float(np.linalg.norm(xyz[-1] - xyz[-5]))
                    if end_move > args.max_end_move:
                        reasons.append(f"{name.upper()}_STILL_MOVING(5f={end_move:.3f}m)")

        if reasons:
            flagged[ep] = {"reasons": reasons, "metrics": metrics}

    for name in ("fork", "knife"):
        if name in end_plate_dists and end_plate_dists[name]:
            ap_arr = np.asarray(end_plate_dists[name])
            at_arr = np.asarray(end_target_dists[name])
            print(
                f"End {name:5s} dist: to_plate p50={np.percentile(ap_arr,50):.3f} p95={np.percentile(ap_arr,95):.3f} max={ap_arr.max():.3f} m | "
                f"to_target p50={np.percentile(at_arr,50):.3f} p95={np.percentile(at_arr,95):.3f} max={at_arr.max():.3f} m"
            )
    if max_jumps:
        mj = np.asarray(max_jumps)
        print(f"Max state arm jump/frame: p95={np.percentile(mj,95):.3f} max={mj.max():.3f} rad")

    print(f"\nFlagged episodes: {len(flagged)} / {len(uniq_eps)}")
    for ep in sorted(flagged):
        print(f"  ep {ep:3d} (len={flagged[ep]['metrics']['length']:4d}): " + "; ".join(flagged[ep]["reasons"]))

    if info_notes:
        print(f"\nBorderline info notes (kept, within {args.spawn_tol*1000:.0f} mm tolerance):")
        for note in info_notes:
            print(f"  [info] {note}")

    # Determine final cut list
    only_ids = parse_id_list(args.only)
    exclude_ids = parse_id_list(args.exclude)
    if only_ids:
        cut_ids = sorted(only_ids)
    else:
        cut_ids = sorted(set(flagged.keys()) - exclude_ids)

    log_path = args.log or Path(f"audit_{ds_dir.name}.json")
    log_payload = {
        "repo_id": args.repo_id,
        "dataset_dir": str(ds_dir),
        "total_episodes": int(len(uniq_eps)),
        "meta_issues": meta_issues,
        "flagged": {str(k): v for k, v in sorted(flagged.items())},
        "cut_indices_pre_renumber": cut_ids,
        "thresholds": {
            "min_frac": args.min_frac,
            "max_frac": args.max_frac,
            "spawn_tol": args.spawn_tol,
            "max_plate_dist": args.max_plate_dist,
            "max_target_dist": args.max_target_dist,
            "max_end_dz": args.max_end_dz,
            "max_end_move": args.max_end_move,
            "max_workspace_dist": args.max_workspace_dist,
            "max_arm_jump": args.max_arm_jump,
        },
    }
    log_path.write_text(json.dumps(log_payload, indent=2))
    print(f"\nSaved pre-cut audit log -> {log_path}")

    if flagged:
        print("\nInspect flagged episodes visually before deleting (first 5):")
        for ep in sorted(flagged)[:5]:
            print(
                f"  lerobot-dataset-viz --repo-id {args.repo_id} --root {ds_dir} "
                f"--mode local --episode-index {ep}"
            )

    if not cut_ids:
        print("\nNothing to delete.")
        return

    new_repo_id = args.new_repo_id or f"{args.repo_id}-clean"
    new_root = (args.new_root or Path(f"{ds_dir}-clean")).resolve()
    idx_str = "[" + ", ".join(str(i) for i in cut_ids) + "]"

    cmd = [
        "lerobot-edit-dataset",
        "--repo_id", args.repo_id,
        "--root", str(ds_dir),
        "--operation.type", "delete_episodes",
        "--operation.episode_indices", idx_str,
    ]
    if not args.in_place:
        cmd += ["--new_repo_id", new_repo_id, "--new_root", str(new_root)]

    print("\nProposed removal command:")
    print("  " + " ".join(shlex.quote(c) for c in cmd))

    if not args.delete:
        print("\n(Read-only mode. Re-run with --delete to execute; use --exclude or --only to pick exact IDs.)")
        return

    if args.in_place:
        print("\nWARNING: --in-place moves original to *_old, and a second in-place run deletes the previous *_old!")
    if not args.yes:
        ans = input(f"\nDelete {len(cut_ids)} episode(s) {idx_str}? [y/N]: ").strip().lower()
        if ans != "y":
            print("Aborted. Nothing modified.")
            return

    subprocess.run(cmd, check=True)
    target = ds_dir if args.in_place else new_root
    print(f"\nDone! Surviving episodes ({len(uniq_eps) - len(cut_ids)}) are renumbered from 0 at: {target}")
    print(f"Pre-cut log preserved at: {log_path}")
    print(f"Next: re-verify specs on {target}:")
    print(f"  python scripts/store.py ingest --dataset {target}")
    print(f"  python scripts/store.py verify --store stores/{target.name} --spec my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl")


if __name__ == "__main__":
    main()
