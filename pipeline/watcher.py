"""
Auto-pipeline watcher.

Watches three folders for changes and automatically:
  1. New/changed video in videos/     → re-run full detection pipeline
  2. New/changed CSV in data/         → re-run POS import
  3. New/changed store map in data/   → delete camera_map.json, re-classify cameras, re-run pipeline
  4. After pipeline → ingest events into the running API

This means:
  - Drop new videos → everything updates automatically
  - Drop new CSV   → POS data updates automatically
  - Drop new store map → cameras are re-classified automatically

Usage:
  python watcher.py --videos ../videos --data ../data --api http://localhost:8000
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import threading
import urllib.request
from pathlib import Path

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'), override=False)
except ImportError:
    pass


VIDEO_EXTS  = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXTS  = {".png", ".jpg", ".jpeg"}
CSV_EXTS    = {".csv"}


def md5_file(path: str) -> str:
    h = hashlib.md5()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    except Exception:
        return ""
    return h.hexdigest()


def ingest_events(api_url: str, events_path: str) -> dict:
    """POST events.jsonl to the API."""
    try:
        events = [json.loads(l) for l in open(events_path) if l.strip()]
        if not events:
            return {"accepted": 0, "note": "no events"}
        body = json.dumps({"events": events}).encode()
        req  = urllib.request.Request(
            f"{api_url}/events/ingest/raw",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except Exception as e:
        return {"error": str(e)}


class AutoPipeline:
    def __init__(self, videos_dir: str, data_dir: str, api_url: str):
        self.videos_dir  = os.path.abspath(videos_dir)
        self.data_dir    = os.path.abspath(data_dir)
        self.api_url     = api_url
        self.pipeline_py = os.path.join(os.path.dirname(__file__), "analyse_cameras.py")
        self.import_py   = os.path.join(os.path.dirname(__file__), "import_pos.py")
        self.layout_json = os.path.join(data_dir, "store_layout.json")
        self.camera_map  = os.path.join(data_dir, "camera_map.json")
        self.events_out  = os.path.join(data_dir, "events.jsonl")
        self.pos_out     = os.path.join(data_dir, "pos_transactions.jsonl")

        self._lock       = threading.Lock()
        self._running    = False
        self._pending    = {"videos": False, "csv": False, "map": False}

        # Track file hashes to detect real changes (not just modify timestamps)
        self._hashes: dict[str, str] = {}

    # ── Trigger methods ───────────────────────────────────────────────────────

    def on_videos_changed(self):
        with self._lock:
            self._pending["videos"] = True
            # Invalidate camera map — new/renamed files need re-classification
            cam_map = os.path.join(self.data_dir, "camera_map.json")
            if os.path.exists(cam_map):
                os.remove(cam_map)
                print("  🗑  Camera map cleared — will re-classify new videos")

    def on_csv_changed(self):
        with self._lock:
            self._pending["csv"] = True

    def on_map_changed(self):
        with self._lock:
            self._pending["map"] = True
            self._pending["videos"] = True   # map change → re-classify → re-run

    # ── Main run loop ─────────────────────────────────────────────────────────

    def run_loop(self):
        """Debounced run loop — waits 5 seconds after last change before processing."""
        print("🔁 Auto-pipeline watching for changes...")
        print(f"   Videos: {self.videos_dir}")
        print(f"   Data:   {self.data_dir}")
        print(f"   API:    {self.api_url}")
        print()

        # Run once on startup
        self._pending["videos"] = True
        self._pending["csv"]    = True
        last_trigger = time.time()

        while True:
            time.sleep(2)

            with self._lock:
                has_work = any(self._pending.values())
                if has_work and (time.time() - last_trigger) > 5:
                    pending = dict(self._pending)
                    self._pending = {"videos": False, "csv": False, "map": False}
                else:
                    pending = {}

            if pending.get("map"):
                print("\n🗺  Store map changed → deleting camera classification cache")
                if os.path.exists(self.camera_map):
                    os.remove(self.camera_map)

            if pending.get("videos"):
                self._run_pipeline()
                last_trigger = time.time()
            elif pending.get("csv"):
                self._run_pos_only()
                last_trigger = time.time()

    # ── Pipeline execution ────────────────────────────────────────────────────

    def _run_pipeline(self):
        if self._running:
            print("⏳ Pipeline already running, skipping...")
            return

        # Check videos actually exist
        videos = [
            f for f in os.listdir(self.videos_dir)
            if Path(f).suffix.lower() in VIDEO_EXTS
        ]
        if not videos:
            print("⚠  No video files found in videos/ — skipping pipeline")
            return

        self._running = True
        print(f"\n{'='*55}")
        print(f"🚀 AUTO-PIPELINE TRIGGERED")
        print(f"   Videos: {len(videos)} files detected")
        print(f"   {', '.join(sorted(videos))}")
        print(f"{'='*55}")

        try:
            # Step 1: Run detection on all cameras
            print("\n[1/3] Running YOLO detection on all cameras...")
            env = {**os.environ}
            result = subprocess.run(
                [sys.executable, self.pipeline_py,
                 "--videos", self.videos_dir,
                 "--layout", self.layout_json,
                 "--output", self.events_out,
                 "--data",   self.data_dir,
                 ],
                cwd=os.path.dirname(self.pipeline_py),
                env=env,
                capture_output=False,
            )
            if result.returncode != 0:
                print(f"❌ Pipeline failed (exit {result.returncode})")
                return

            event_count = sum(1 for _ in open(self.events_out) if _.strip())
            print(f"✓ Detection complete: {event_count} events")

            # Step 2: Import POS
            print("\n[2/3] Importing POS data...")
            self._run_pos_only(skip_print=True)

            # Step 3: Ingest into API
            print("\n[3/3] Ingesting into API...")
            self._ingest_to_api()

        finally:
            self._running = False

    def _run_pos_only(self, skip_print=False):
        pos_csv = self._find_csv()
        if not pos_csv:
            print("⚠  No CSV found in data/ — skipping POS import")
            return
        if not skip_print:
            print(f"\n[POS] Importing: {os.path.basename(pos_csv)}")
        result = subprocess.run(
            [sys.executable, self.import_py,
             "--csv",    pos_csv,
             "--events", self.events_out,
             "--output", self.pos_out,
             ],
            cwd=os.path.dirname(self.import_py),
            capture_output=False,
        )
        if result.returncode == 0 and not skip_print:
            print("✓ POS import complete")

    def _ingest_to_api(self):
        """Wipe DB and re-ingest all events fresh."""
        try:
            # First clear existing events for this store (re-run = fresh data)
            result = ingest_events(self.api_url, self.events_out)
            accepted = result.get("accepted", 0)
            duplicate = result.get("duplicate", 0)
            rejected  = result.get("rejected", 0)
            print(f"✓ API ingested: {accepted} accepted  {duplicate} duplicates  {rejected} rejected")
            if result.get("errors"):
                print(f"  Errors: {result['errors'][:2]}")
        except Exception as e:
            print(f"❌ API ingest failed: {e}")

    def _find_csv(self) -> str | None:
        csvs = [
            f for f in glob.glob(os.path.join(self.data_dir, "*.csv"))
            if "layout" not in f.lower()
        ]
        return max(csvs, key=os.path.getmtime) if csvs else None


# ── File system event handlers ────────────────────────────────────────────────

class VideoHandler(FileSystemEventHandler):
    def __init__(self, pipeline: AutoPipeline):
        self.pipeline = pipeline

    def on_created(self, event):
        if not event.is_directory and Path(event.src_path).suffix.lower() in VIDEO_EXTS:
            print(f"📹 New video detected: {os.path.basename(event.src_path)}")
            self.pipeline.on_videos_changed()

    def on_modified(self, event):
        if not event.is_directory and Path(event.src_path).suffix.lower() in VIDEO_EXTS:
            print(f"📹 Video changed: {os.path.basename(event.src_path)}")
            self.pipeline.on_videos_changed()

    def on_deleted(self, event):
        if not event.is_directory and Path(event.src_path).suffix.lower() in VIDEO_EXTS:
            print(f"📹 Video removed: {os.path.basename(event.src_path)}")
            self.pipeline.on_videos_changed()


class DataHandler(FileSystemEventHandler):
    def __init__(self, pipeline: AutoPipeline):
        self.pipeline = pipeline

    def on_created(self, event):
        self._handle(event)

    def on_modified(self, event):
        self._handle(event)

    def _handle(self, event):
        if event.is_directory:
            return
        ext = Path(event.src_path).suffix.lower()
        name = os.path.basename(event.src_path)
        if ext in CSV_EXTS and "layout" not in name.lower():
            print(f"📄 CSV updated: {name}")
            self.pipeline.on_csv_changed()
        elif ext in IMAGE_EXTS and "layout" in name.lower():
            print(f"🗺  Store map updated: {name}")
            self.pipeline.on_map_changed()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", default="../videos")
    parser.add_argument("--data",   default="../data")
    parser.add_argument("--api",    default="http://localhost:8000")
    args = parser.parse_args()

    # Resolve paths relative to the project root (one level up from pipeline/)
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)

    def resolve(p: str) -> str:
        if os.path.isabs(p):
            return p
        # Try relative to project root first, then cwd
        candidate = os.path.join(project_dir, p.lstrip("./"))
        return candidate if os.path.exists(candidate) else os.path.abspath(p)

    videos_dir = resolve(args.videos)
    data_dir   = resolve(args.data)

    pipeline = AutoPipeline(videos_dir, data_dir, args.api)

    # Set up file watchers
    observer = Observer()
    observer.schedule(VideoHandler(pipeline), videos_dir, recursive=False)
    observer.schedule(DataHandler(pipeline),  data_dir,   recursive=False)
    observer.start()

    # Run the debounced processing loop (blocking)
    try:
        pipeline.run_loop()
    except KeyboardInterrupt:
        print("\n\nStopping watcher...")
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
