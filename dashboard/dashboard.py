"""
Live terminal dashboard for Store Intelligence API.
Shows: metrics, funnel, heatmap, anomalies — all updating in real time.

Usage:
  python dashboard.py --events ../data/events.jsonl --api http://localhost:8000 --store ST1008 --replay
"""

import argparse
import json
import time

import httpx
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.layout import Layout
from rich.rule import Rule


# ── API helpers ───────────────────────────────────────────────────────────────

def fetch(api_url: str, path: str) -> dict:
    try:
        r = httpx.get(f"{api_url}{path}", timeout=5)
        return r.json()
    except Exception:
        return {}


def post_batch(api_url: str, events: list) -> dict:
    try:
        r = httpx.post(f"{api_url}/events/ingest", json={"events": events}, timeout=10)
        return r.json()
    except Exception as e:
        return {"accepted": 0, "duplicate": 0, "error": str(e)}


def tail_file(path: str):
    with open(path, "r") as f:
        f.seek(0, 2)
        while True:
            line = f.readline()
            if not line:
                time.sleep(0.2)
                continue
            yield line.strip()


def batch_lines(lines, batch_size=20):
    batch = []
    for line in lines:
        if not line:
            continue
        try:
            batch.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


# ── Panel builders ────────────────────────────────────────────────────────────

def metrics_panel(metrics: dict, ingested: int) -> Panel:
    store_id = metrics.get("store_id", "—")
    uv       = metrics.get("unique_visitors", 0)
    conv     = metrics.get("conversion_rate", 0)
    abandon  = metrics.get("abandonment_rate", 0)
    as_of    = metrics.get("as_of", "—")
    conf     = metrics.get("data_confidence", "—")

    t = Table(show_header=False, box=None, padding=(0, 1))
    t.add_column("Metric", style="bold white", min_width=22)
    t.add_column("Value", justify="right", style="cyan")

    t.add_row("Store ID", store_id)
    t.add_row("As Of (event date)", as_of[:10])
    t.add_row("─" * 22, "─" * 12)
    t.add_row("Unique Visitors", str(uv))

    conv_color = "green" if conv >= 0.25 else "yellow" if conv >= 0.1 else "red"
    t.add_row("Conversion Rate", f"[{conv_color}]{conv:.1%}[/{conv_color}]")

    ab_color = "red" if abandon >= 0.4 else "yellow" if abandon >= 0.2 else "green"
    t.add_row("Abandonment Rate", f"[{ab_color}]{abandon:.1%}[/{ab_color}]")

    queue = metrics.get("queue_depth", {})
    queue_str = ", ".join(f"{z}:{d}" for z, d in queue.items()) or "0"
    t.add_row("Queue Depth", queue_str)
    t.add_row("─" * 22, "─" * 12)
    t.add_row("Events Ingested", str(ingested))
    t.add_row("Data Confidence", f"[{'green' if conf=='HIGH' else 'yellow'}]{conf}[/{'green' if conf=='HIGH' else 'yellow'}]")

    return Panel(t, title="[bold cyan]📊 Store Metrics[/bold cyan]", border_style="cyan")


def funnel_panel(funnel: dict) -> Panel:
    stages = funnel.get("stages", [])

    t = Table(show_header=True, box=None, padding=(0, 1))
    t.add_column("Stage", style="bold white", min_width=16)
    t.add_column("Count", justify="right", style="cyan", min_width=7)
    t.add_column("Drop-off", justify="right", min_width=9)

    bars = ["█████████████████████", "████████████████", "████████████", "████████"]
    for i, stage in enumerate(stages):
        drop = stage.get("drop_off_pct", 0)
        if drop > 50:
            drop_str = f"[red]-{drop:.0f}%[/red]"
        elif drop > 20:
            drop_str = f"[yellow]-{drop:.0f}%[/yellow]"
        elif drop == 0:
            drop_str = "[dim]—[/dim]"
        else:
            drop_str = f"[green]-{drop:.0f}%[/green]"

        bar = bars[i] if i < len(bars) else ""
        count = stage.get("count", 0)
        bar_len = int(len(bars[0]) * count / max(stages[0].get("count", 1), 1)) if stages else 0
        bar_display = f"[dim cyan]{'█' * bar_len}[/dim cyan]"
        t.add_row(
            f"{stage['stage']} {bar_display}",
            str(count),
            drop_str if i > 0 else "[dim]—[/dim]",
        )

    return Panel(t, title="[bold magenta]🔻 Conversion Funnel[/bold magenta]", border_style="magenta")


def heatmap_panel(heatmap: dict) -> Panel:
    zones = sorted(heatmap.get("zones", []), key=lambda z: -z.get("normalised_score", 0))

    t = Table(show_header=True, box=None, padding=(0, 1))
    t.add_column("Zone", style="bold white", min_width=22)
    t.add_column("Score", justify="right", min_width=6)
    t.add_column("Avg Dwell", justify="right", min_width=10)
    t.add_column("Visits", justify="right", min_width=7)

    for z in zones[:10]:
        score = z.get("normalised_score", 0)
        dwell_s = z.get("avg_dwell_ms", 0) / 1000
        visits = z.get("visit_frequency", 0)

        bar_len = int(score / 10)
        bar = "█" * bar_len + "░" * (10 - bar_len)
        if score >= 75:
            bar_colored = f"[red]{bar}[/red]"
        elif score >= 40:
            bar_colored = f"[yellow]{bar}[/yellow]"
        else:
            bar_colored = f"[green]{bar}[/green]"

        t.add_row(
            z.get("zone_id", ""),
            bar_colored,
            f"{dwell_s:.1f}s",
            str(visits),
        )

    return Panel(t, title="[bold yellow]🔥 Zone Heatmap[/bold yellow]", border_style="yellow")


def anomalies_panel(anomalies_data: dict) -> Panel:
    anomalies = anomalies_data.get("active_anomalies", [])

    if not anomalies:
        content = Text("  ✅  No active anomalies", style="green")
        return Panel(content, title="[bold green]⚠️  Anomalies[/bold green]", border_style="green")

    t = Table(show_header=True, box=None, padding=(0, 1))
    t.add_column("Severity", min_width=10)
    t.add_column("Type", style="bold white", min_width=22)
    t.add_column("Description", min_width=35)

    severity_colors = {"CRITICAL": "red", "WARN": "yellow", "INFO": "blue"}

    for a in anomalies:
        sev = a.get("severity", "INFO")
        color = severity_colors.get(sev, "white")
        t.add_row(
            f"[{color}]{sev}[/{color}]",
            a.get("anomaly_type", ""),
            a.get("description", "")[:60],
        )

    border = "red" if any(a.get("severity") == "CRITICAL" for a in anomalies) else "yellow"
    return Panel(t, title="[bold red]⚠️  Anomalies[/bold red]", border_style=border)


def zone_dwell_panel(metrics: dict) -> Panel:
    zones = sorted(
        metrics.get("avg_dwell_per_zone", []),
        key=lambda z: -z.get("avg_dwell_ms", 0),
    )

    t = Table(show_header=True, box=None, padding=(0, 1))
    t.add_column("Zone", style="bold white", min_width=22)
    t.add_column("Avg Dwell", justify="right", min_width=10)
    t.add_column("Visits", justify="right", min_width=7)

    for z in zones[:8]:
        dwell_s = z.get("avg_dwell_ms", 0) / 1000
        dwell_color = "green" if dwell_s > 10 else "yellow" if dwell_s > 3 else "white"
        t.add_row(
            z.get("zone_id", ""),
            f"[{dwell_color}]{dwell_s:.1f}s[/{dwell_color}]",
            str(z.get("visit_count", 0)),
        )

    return Panel(t, title="[bold blue]⏱  Zone Dwell Times[/bold blue]", border_style="blue")


def build_dashboard(
    metrics: dict,
    funnel: dict,
    heatmap: dict,
    anomalies: dict,
    ingested: int,
    store_id: str,
) -> Layout:
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="top", size=20),
        Layout(name="bottom", size=18),
    )

    # Header
    ts = metrics.get("as_of", "")[:10] or "—"
    header_text = Text(
        f"  ⚡ Store Intelligence Dashboard  |  Store: {store_id}  |  Date: {ts}  |  Events: {ingested}",
        style="bold white on dark_green",
        justify="center",
    )
    layout["header"].update(Panel(header_text, style="dark_green"))

    # Top row: metrics + funnel + anomalies
    layout["top"].split_row(
        Layout(name="metrics", ratio=1),
        Layout(name="funnel",  ratio=1),
        Layout(name="anomalies", ratio=2),
    )
    layout["top"]["metrics"].update(metrics_panel(metrics, ingested))
    layout["top"]["funnel"].update(funnel_panel(funnel))
    layout["top"]["anomalies"].update(anomalies_panel(anomalies))

    # Bottom row: heatmap + dwell times
    layout["bottom"].split_row(
        Layout(name="heatmap", ratio=1),
        Layout(name="dwell",   ratio=1),
    )
    layout["bottom"]["heatmap"].update(heatmap_panel(heatmap))
    layout["bottom"]["dwell"].update(zone_dwell_panel(metrics))

    return layout


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", default="../data/events.jsonl")
    parser.add_argument("--api",    default="http://localhost:8000")
    parser.add_argument("--store",  default="ST1008")
    parser.add_argument("--replay", action="store_true",
                        help="Replay from start of file (simulated real-time)")
    args = parser.parse_args()

    console = Console()
    ingested_total = 0
    metrics = {}
    funnel  = {}
    heatmap = {}
    anomalies = {}

    console.print(f"[bold]Connecting to API at {args.api}...[/bold]")
    for _ in range(30):
        try:
            httpx.get(f"{args.api}/health", timeout=3)
            break
        except Exception:
            time.sleep(1)
    console.print("[green]API ready. Starting dashboard.[/green]\n")

    if args.replay:
        lines_iter = (line.strip() for line in open(args.events))
    else:
        lines_iter = tail_file(args.events)

    refresh_interval = 3
    last_refresh = 0

    empty_layout = build_dashboard({}, {}, {}, {}, 0, args.store)

    with Live(empty_layout, refresh_per_second=2, console=console, screen=True) as live:
        for batch in batch_lines(lines_iter, batch_size=20):
            result = post_batch(args.api, batch)
            ingested_total += result.get("accepted", 0) + result.get("duplicate", 0)

            now = time.time()
            if now - last_refresh > refresh_interval:
                metrics   = fetch(args.api, f"/stores/{args.store}/metrics")
                funnel    = fetch(args.api, f"/stores/{args.store}/funnel")
                heatmap   = fetch(args.api, f"/stores/{args.store}/heatmap")
                anomalies = fetch(args.api, f"/stores/{args.store}/anomalies")
                last_refresh = now

            live.update(build_dashboard(metrics, funnel, heatmap, anomalies, ingested_total, args.store))

            if args.replay:
                time.sleep(0.08)


if __name__ == "__main__":
    main()
