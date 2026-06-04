"""
Process all 5 Brigade Bangalore clips and emit events to events.jsonl.

Camera mapping (confirmed from frame inspection):
  CAM 1.mp4 → CAM_FLOOR_01    (top wall: Face Shop, Good Vibes, Derma…)
  CAM 2.mp4 → CAM_FLOOR_02    (bottom wall: Swiss Beauty, Lakme, Faces Canada, Maybelline)
  CAM 3.mp4 → CAM_ENTRY_01    (entry/exit glass door)
  CAM 4.mp4 → CAM_BACKROOM_01 (back room — all detections → is_staff=True)
  CAM 5.mp4 → CAM_BILLING_01  (cash counter / billing queue)

Clip timestamps (from on-screen OSD, IST → UTC):
  All clips from 10/04/2026 ~20:08 IST = 14:38 UTC
  We set a common start and let detect.py compute per-frame offsets.

Usage:
  cd pipeline
  python process_store.py [--videos ../videos] [--output ../data/events.jsonl]
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

CAMERA_MAP = [
    {
        "source":    "CAM 3.mp4",
        "camera_id": "CAM_ENTRY_01",
        "is_backroom": False,
        "clip_start_ts": "2026-04-10T14:38:00Z",
    },
    {
        "source":    "CAM 1.mp4",
        "camera_id": "CAM_FLOOR_01",
        "is_backroom": False,
        "clip_start_ts": "2026-04-10T14:38:00Z",
    },
    {
        "source":    "CAM 2.mp4",
        "camera_id": "CAM_FLOOR_02",
        "is_backroom": False,
        "clip_start_ts": "2026-04-10T14:38:00Z",
    },
    {
        "source":    "CAM 5.mp4",
        "camera_id": "CAM_BILLING_01",
        "is_backroom": False,
        "clip_start_ts": "2026-04-10T14:38:00Z",
    },
    {
        "source":    "CAM 4.mp4",
        "camera_id": "CAM_BACKROOM_01",
        "is_backroom": True,   # all detections will be is_staff=True
        "clip_start_ts": "2026-04-10T14:38:00Z",
    },
]

STORE_ID = "ST1008"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="../videos",
                        help="Directory containing CAM 1.mp4 … CAM 5.mp4")
    parser.add_argument("--layout", default="../data/store_layout.json")
    parser.add_argument("--output", default="../data/events.jsonl")
    parser.add_argument("--skip-backroom", action="store_true", default=True,
                        help="Skip CAM 4 (back room) — no customer events there")
    args = parser.parse_args()

    # Truncate output
    open(args.output, "w").close()

    for cam in CAMERA_MAP:
        if args.skip_backroom and cam["is_backroom"]:
            print(f"⏭  Skipping {cam['source']} (back room)")
            continue

        clip_path = os.path.join(args.videos, cam["source"])
        if not os.path.exists(clip_path):
            print(f"⚠️  Not found: {clip_path}")
            continue

        print(f"\n→ {cam['source']} → {cam['camera_id']}")

        cmd = [
            sys.executable, "detect.py",
            clip_path,
            "--store-id", STORE_ID,
            "--camera-id", cam["camera_id"],
            "--layout", args.layout,
            "--output", args.output,
            "--clip-start-ts", cam["clip_start_ts"],
        ]
        if cam["is_backroom"]:
            cmd.append("--force-staff")

        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
        if result.returncode != 0:
            print(f"  ✗ Failed with exit code {result.returncode}")

    total = sum(1 for _ in open(args.output) if _.strip())
    print(f"\n✓ Done. Total events: {total}  →  {args.output}")

    # Run POS import
    pos_csv = os.path.join(os.path.dirname(args.videos),
                           "data", "Brigade_Bangalore_10_April_26*.csv")
    print("\nImporting POS data...")
    subprocess.run([
        sys.executable, "import_pos.py",
        "--csv", pos_csv,
        "--events", args.output,
        "--output", os.path.join(os.path.dirname(args.output), "pos_transactions.jsonl"),
    ], cwd=os.path.dirname(os.path.abspath(__file__)))


if __name__ == "__main__":
    main()
