"""Show both model processes, actual signals, traffic, and local decision timelines."""

import argparse
from bisect import bisect_right
import csv
import html
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
import numpy as np
import sumolib

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.visualization.teacher import ACTION_COLORS, BACKGROUND, MUTED, PANEL, SIGNAL_COLORS, TEXT


def latest_run():
    runs = REPOSITORY_ROOT / "results/two_intersections_unitsa/runs"
    candidates = [path for path in runs.glob("teacher-*") if (path / "run_summary.json").is_file()]
    if not candidates:
        raise ValueError("Run python scripts/run_two_teachers.py first")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def create_replay(source, fps):
    config = json.loads((source / "config.json").read_text())
    summary = json.loads((source / "run_summary.json").read_text())
    tls_ids = config["tls_ids"]
    if config["controller"] != "two_independent_unitsa_processes" or len(tls_ids) != 2:
        raise ValueError("Expected a two-process teacher experiment")
    network_file = source / "scenario" / config["network"]
    network = sumolib.net.readNet(str(network_file), withInternal=True)
    connections = ET.parse(network_file).getroot().findall("connection")
    frames = []
    for step in ET.parse(source / "trajectories.xml").getroot():
        vehicles = step.findall("vehicle")
        frames.append({"time": float(step.get("time")),
                       "positions": np.array([(float(v.get("x")), float(v.get("y"))) for v in vehicles]).reshape(-1, 2),
                       "speeds": np.array([float(v.get("speed")) for v in vehicles])})
    signals = {
        tls: {float(row.get("time")): row.attrib
              for row in ET.parse(source / f"tls_states_{tls}.xml").getroot() if row.get("id") == tls}
        for tls in tls_ids
    }
    traffic = {float(row.get("time")): row.attrib for row in ET.parse(source / "summary.xml").getroot()}
    with (source / "decisions.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    decisions = {tls: [row for row in rows if row["tls_id"] == tls] for tls in tls_ids}
    if not frames or any(not decisions[tls] for tls in tls_ids):
        raise ValueError("Missing trajectories or local teacher decisions")
    if any(frame["time"] not in traffic or any(frame["time"] not in signals[tls] for tls in tls_ids) for frame in frames):
        raise ValueError("Signal and vehicle timestamps do not match")
    starts = {tls: [float(row["time_before_s"]) for row in decisions[tls]] for tls in tls_ids}

    fig = plt.figure(figsize=(14, 9), facecolor=BACKGROUND)
    grid = fig.add_gridspec(3, 2, width_ratios=(1.45, 1), height_ratios=(2.1, 2.1, 0.9),
                           left=0.055, right=0.97, bottom=0.12, top=0.81, hspace=0.4, wspace=0.15)
    overview = fig.add_subplot(grid[:2, 0])
    closeups = {tls: fig.add_subplot(grid[index, 1]) for index, tls in enumerate(tls_ids)}
    timeline = fig.add_subplot(grid[2, :])
    fig.text(0.055, 0.95, "UniTSA  /  Two independent teachers", color=TEXT, fontsize=22, weight="bold")
    fig.text(0.055, 0.91, f"Your generated scenario  |  {config['name']}  |  seed {config['seed']}  |  same checkpoint, separate processes",
             color=MUTED, fontsize=10)
    clock = fig.text(0.055, 0.865, "", color=TEXT, fontsize=12)
    cars, movement_lines, link_indices, labels = {}, {}, {}, {}
    for key, ax in [("network", overview), *closeups.items()]:
        ax.set_facecolor(PANEL)
        ax.set_aspect("equal")
        for edge in network.getEdges(withInternal=True):
            for lane in edge.getLanes():
                x, y = zip(*lane.getShape())
                ax.plot(x, y, color="#34445a", lw=3 if key == "network" else 11, zorder=1)
                ax.plot(x, y, color="#607086", lw=0.35, alpha=0.65, zorder=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#26364c")
        cars[key] = ax.scatter([], [], c=[], cmap="viridis", vmin=0, vmax=15,
                               s=22 if key == "network" else 30, edgecolors=BACKGROUND, linewidths=0.25, zorder=5)
        if key == "network":
            ax.set_title("SHARED ROAD NETWORK", loc="left", color=MUTED, fontsize=10, pad=12)
            for tls in tls_ids:
                x, y = network.getNode(tls).getCoord()
                ax.text(x + 12, y + 20, tls, color=TEXT, fontsize=11, weight="bold")
        else:
            x, y = network.getNode(key).getCoord()
            ax.set_xlim(x - 45, x + 45)
            ax.set_ylim(y - 30, y + 30)
            pid = summary["models"][key]["pid"]
            ax.set_title(f"{key}  /  Own UniTSA process: PID {pid}", loc="left", color=MUTED, fontsize=10, pad=10)
            local = [c for c in connections if c.get("tl") == key]
            link_indices[key] = [int(c.get("linkIndex")) for c in local]
            movement_lines[key] = LineCollection([network.getLane(c.get("via")).getShape() for c in local],
                                                linewidths=2.3, zorder=4)
            ax.add_collection(movement_lines[key])
            labels[key] = ax.text(0.02, 0.03, "", transform=ax.transAxes, fontsize=9, weight="bold", zorder=6,
                                  bbox={"facecolor": BACKGROUND, "alpha": 0.9, "edgecolor": "none", "pad": 4})

    timeline.set_facecolor(PANEL)
    for index, tls in enumerate(tls_ids):
        intervals = [(float(row["time_before_s"]), float(row["time_after_s"]) - float(row["time_before_s"]))
                     for row in decisions[tls]]
        timeline.broken_barh(intervals, (index - 0.25, 0.5),
                            facecolors=[ACTION_COLORS[row["meaning"]] for row in decisions[tls]],
                            edgecolors=BACKGROUND, linewidths=0.4)
    timeline.set_xlim(0, summary["simulated_seconds"])
    timeline.set_ylim(-0.6, 1.6)
    timeline.set_yticks(range(2), tls_ids)
    timeline.tick_params(colors=MUTED, labelsize=9, length=0)
    timeline.set_xlabel("Simulation time (seconds)  |  orange = SWITCH, blue = KEEP", color=MUTED, fontsize=9)
    for spine in timeline.spines.values():
        spine.set_visible(False)
    cursor = timeline.axvline(0, color=TEXT, lw=1.5)
    fig.text(0.055, 0.045, "Cars: purple = slow/stopped, yellow = faster. Colored curves: recorded red / yellow / green signals. Recorded replay.",
             color=MUTED, fontsize=9)
    sample_seconds = frames[1]["time"] - frames[0]["time"] if len(frames) > 1 else 1

    def update(index):
        frame = frames[index]
        timestamp = frame["time"]
        for collection in cars.values():
            collection.set_offsets(frame["positions"])
            collection.set_array(frame["speeds"])
        for tls in tls_ids:
            state = signals[tls][timestamp]["state"]
            movement_lines[tls].set_color([SIGNAL_COLORS.get(state[i].lower(), MUTED) for i in link_indices[tls]])
            decision = decisions[tls][max(0, bisect_right(starts[tls], timestamp) - 1)]
            labels[tls].set_text(f"Decision #{decision['decision']}: {decision['meaning'].upper()} @ t={float(decision['time_before_s']):g}s")
            labels[tls].set_color(ACTION_COLORS[decision["meaning"]])
        clock.set_text(f"t = {timestamp:05.1f}s  |  {fps * sample_seconds:g}x playback  |  Vehicles: {len(frame['speeds'])}  |  "
                       f"Stopped (<0.1 m/s): {np.count_nonzero(frame['speeds'] < 0.1)}  |  Arrived: {traffic[timestamp]['arrived']}")
        cursor.set_xdata([timestamp, timestamp])

    preview = max(range(len(frames)), key=lambda index: len(frames[index]["speeds"]))
    return fig, update, len(frames), preview


def render_run(source, fps=10, preview_only=False):
    source = Path(source).resolve()
    if fps <= 0:
        raise ValueError("fps must be positive")
    if not preview_only and not shutil.which("ffmpeg"):
        raise ValueError("ffmpeg is required; use --preview-only to save a PNG")
    fig, update, frames, preview = create_replay(source, fps)
    output = source.parent.parent / "videos" / source.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        update(preview)
        fig.savefig(output / "preview.png", dpi=110, facecolor=BACKGROUND)
        print("Preview:", output / "preview.png", flush=True)
        if preview_only:
            return output / "preview.png"
        animation = FuncAnimation(fig, update, frames=frames, interval=1000 / fps, blit=False)
        def progress(index, total):
            if index % 100 == 0 or index == total - 1:
                print(f"Rendering {index + 1}/{total} frames", flush=True)
        animation.save(output / "teacher.mp4", dpi=100,
                       writer=FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]),
                       progress_callback=progress)
        title = html.escape(source.name)
        player = output / "index.html"
        player.write_text(
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<title>Two UniTSA teachers — {title}</title>'
            '<style>body{margin:2rem auto;max-width:1400px;padding:0 1rem;background:#0b1220;'
            'color:#e2e8f0;font:16px system-ui}video{width:100%;border-radius:12px}p{color:#94a3b8}</style>'
            '<h1>Two independent UniTSA models</h1>'
            '<video controls autoplay muted playsinline preload="metadata" poster="preview.png" src="teacher.mp4"></video>'
            f'<p>Recorded replay at {fps:g} fps. Separate model processes control A0 and B0 in the same SUMO simulation. '
            'The junction colors show actual recorded signals; timelines show the teacher decisions.</p></html>\n'
        )
        print("Video:", output / "teacher.mp4", flush=True)
        print("Player:", player, flush=True)
        return player
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Default: latest completed two-model run")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--open", action="store_true", help="Open the generated video player in your browser")
    args = parser.parse_args()
    try:
        player = render_run(args.input_dir or latest_run(), args.fps, args.preview_only)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.open:
        import webbrowser
        webbrowser.open(player.as_uri())
