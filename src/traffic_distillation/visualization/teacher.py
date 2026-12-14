"""Replay vehicle trajectories, recorded signals, and UniTSA decisions together."""

import argparse
from bisect import bisect_right
import csv
import html
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
import numpy as np
import sumolib

from traffic_distillation.config import REPOSITORY_ROOT


BACKGROUND = "#0b1220"
PANEL = "#111e30"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
ACTION_COLORS = {"switch": "#f59e0b", "keep": "#38bdf8"}
SIGNAL_COLORS = {"r": "#ef4444", "y": "#facc15", "g": "#22c55e"}


def latest_run():
    runs = REPOSITORY_ROOT / "results/unitsa_teacher/runs"
    candidates = [
        path for path in runs.glob("run-*")
        if (path / "run_summary.json").is_file() and (path / "tls_states.xml").is_file()
    ]
    if not candidates:
        raise ValueError("No run with signal recordings. Run: python scripts/run_teacher.py")
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def load_run(source):
    config = json.loads((source / "config.json").read_text())
    network = source / "scenario" / config["scenario"] / "env" / config["network"]
    frames = []
    for step in ET.parse(source / "trajectories.xml").getroot():
        vehicles = step.findall("vehicle")
        frames.append({
            "time": float(step.attrib["time"]),
            "positions": np.array([(float(v.attrib["x"]), float(v.attrib["y"])) for v in vehicles]).reshape(-1, 2),
            "speeds": np.array([float(v.attrib["speed"]) for v in vehicles]),
        })
    signals = {
        float(state.attrib["time"]): state.attrib
        for state in ET.parse(source / "tls_states.xml").getroot()
        if state.attrib["id"] == config["tls_id"]
    }
    traffic = {float(step.attrib["time"]): step.attrib for step in ET.parse(source / "summary.xml").getroot()}
    with (source / "decisions.csv").open() as stream:
        decisions = list(csv.DictReader(stream))
    if not frames or not decisions:
        raise ValueError("The run contains no frames or teacher decisions")
    if any(frame["time"] not in signals or frame["time"] not in traffic for frame in frames):
        raise ValueError("Vehicle, signal, and traffic timestamps do not match")
    return config, network, frames, signals, traffic, decisions


def create_replay(source, fps):
    config, network_file, frames, signals, traffic, decisions = load_run(source)
    network = sumolib.net.readNet(str(network_file), withInternal=True)
    junction = network.getNode(config["tls_id"])
    center_x, center_y = junction.getCoord()
    connections = [
        connection for connection in ET.parse(network_file).getroot().findall("connection")
        if connection.get("tl") == config["tls_id"]
    ]
    movement_shapes = [network.getLane(connection.attrib["via"]).getShape() for connection in connections]
    link_indices = [int(connection.attrib["linkIndex"]) for connection in connections]
    starts = [float(row["time_before_s"]) for row in decisions]

    fig = plt.figure(figsize=(14, 8), facecolor=BACKGROUND)
    grid = fig.add_gridspec(3, 2, width_ratios=(1.35, 1), height_ratios=(3, 1.05, 0.8),
                           left=0.035, right=0.97, top=0.86, bottom=0.09, wspace=0.13, hspace=0.4)
    overview = fig.add_subplot(grid[:, 0])
    closeup = fig.add_subplot(grid[0, 1])
    info_ax = fig.add_subplot(grid[1, 1])
    timeline = fig.add_subplot(grid[2, 1])
    fig.text(0.035, 0.95, "UniTSA  /  Teacher in control", color=TEXT, fontsize=22, weight="bold")
    fig.text(0.035, 0.91, f"Authors' scenario: {config['scenario']}   |   route: {config['route']}   |   seed: {config['seed']}",
             color=MUTED, fontsize=10)
    fig.text(0.97, 0.95, "RECORDED REPLAY", ha="right", color="#38bdf8", fontsize=10, weight="bold")

    for ax, lane_width in ((overview, 2.8), (closeup, 12)):
        ax.set_facecolor(PANEL)
        ax.set_aspect("equal")
        for edge in network.getEdges(withInternal=True):
            for lane in edge.getLanes():
                x, y = zip(*lane.getShape())
                ax.plot(x, y, color="#34445a", lw=lane_width, solid_capstyle="butt", zorder=1)
                ax.plot(x, y, color="#607086", lw=0.35, alpha=0.65, zorder=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#26364c")
    overview.set_title("ROAD NETWORK", loc="left", color=MUTED, fontsize=10, pad=12)
    overview.text(center_x + 12, center_y + 18, config["tls_id"], color=TEXT, fontsize=10)
    closeup.set_xlim(center_x - 42, center_x + 42)
    closeup.set_ylim(center_y - 30, center_y + 30)
    closeup.set_title("JUNCTION DETAIL  /  Recorded signal states", loc="left", color=MUTED, fontsize=10, pad=12)
    movement_lines = LineCollection(movement_shapes, linewidths=2.3, alpha=0.95, zorder=4)
    closeup.add_collection(movement_lines)
    cars = [ax.scatter([], [], c=[], cmap="viridis", vmin=0, vmax=15,
                       s=size, edgecolors=BACKGROUND, linewidths=0.25, zorder=5)
            for ax, size in ((overview, 20), (closeup, 32))]
    fig.text(0.035, 0.045, "Cars: purple = slow/stopped, yellow = faster   |   Signal curves: red / yellow / green", color=MUTED, fontsize=9)

    info_ax.set_axis_off()
    clock = info_ax.text(0, 0.95, "", color=TEXT, fontsize=15, weight="bold", va="top")
    action_text = info_ax.text(0, 0.56, "", fontsize=12, weight="bold", va="top")
    stats_text = info_ax.text(0, 0.14, "", color=MUTED, fontsize=10, va="top")
    timeline.set_facecolor(PANEL)
    for meaning, y in (("switch", 1), ("keep", 0)):
        intervals = [(float(row["time_before_s"]), float(row["time_after_s"]) - float(row["time_before_s"]))
                     for row in decisions if row["meaning"] == meaning]
        timeline.broken_barh(intervals, (y - 0.25, 0.5), facecolors=ACTION_COLORS[meaning])
    timeline.set_xlim(0, float(decisions[-1]["time_after_s"]))
    timeline.set_ylim(-0.6, 1.6)
    timeline.set_yticks([0, 1], ["KEEP", "SWITCH"])
    timeline.tick_params(colors=MUTED, labelsize=8, length=0)
    timeline.set_xlabel("Simulation time (seconds)", color=MUTED, fontsize=9)
    for spine in timeline.spines.values():
        spine.set_visible(False)
    cursor = timeline.axvline(0, color=TEXT, lw=1.5)
    # FCD and TLS output are sampled at the same SUMO timestamps.
    sample_seconds = frames[1]["time"] - frames[0]["time"] if len(frames) > 1 else 1
    replay_speed = fps * sample_seconds

    def update(index):
        frame = frames[index]
        timestamp = frame["time"]
        signal = signals[timestamp]
        for collection in cars:
            collection.set_offsets(frame["positions"])
            collection.set_array(frame["speeds"])
        movement_lines.set_color([SIGNAL_COLORS.get(signal["state"][i].lower(), MUTED) for i in link_indices])
        decision = decisions[max(0, bisect_right(starts, timestamp) - 1)]
        meaning = decision["meaning"]
        clock.set_text(f"t = {timestamp:05.1f} s     |     {replay_speed:g}x playback")
        action_text.set_text(f"Last decision #{decision['decision']}: {meaning.upper()} at t={float(decision['time_before_s']):g}s")
        action_text.set_color(ACTION_COLORS[meaning])
        stopped = int(np.count_nonzero(frame["speeds"] < 0.1))
        stats_text.set_text(f"Vehicles: {len(frame['speeds'])}    Stopped (<0.1 m/s): {stopped}    Arrived: {traffic[timestamp]['arrived']}\n"
                            f"Recorded TLS phase: {signal['phase']}    |    Teacher: pretrained, no learning")
        cursor.set_xdata([timestamp, timestamp])
        return *cars, movement_lines, clock, action_text, stats_text, cursor

    preview_index = max(range(len(frames)), key=lambda index: len(frames[index]["speeds"]))
    return fig, update, len(frames), preview_index, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Recorded run; default: latest completed teacher run with signals")
    parser.add_argument("--fps", type=int, default=10, help="Frames per second; default gives 10x playback")
    parser.add_argument("--preview-only", action="store_true", help="Save a PNG without rendering the MP4")
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if not args.preview_only and not shutil.which("ffmpeg"):
        parser.error("ffmpeg is required for MP4; use --preview-only to save a PNG")
    try:
        source = args.input_dir.resolve() if args.input_dir else latest_run()
        fig, update, frame_count, preview_index, config = create_replay(source, args.fps)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    output = REPOSITORY_ROOT / "results" / config["name"] / "videos" / source.name
    output.mkdir(parents=True, exist_ok=True)
    try:
        update(preview_index)
        fig.savefig(output / "preview.png", dpi=110, facecolor=BACKGROUND)
        print("Preview:", output / "preview.png", flush=True)
        if not args.preview_only:
            animation = FuncAnimation(fig, update, frames=frame_count, interval=1000 / args.fps, blit=False)
            writer = FFMpegWriter(fps=args.fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
            def progress(index, total):
                if index % 100 == 0 or index == total - 1:
                    print(f"Rendering {index + 1}/{total} frames", flush=True)
            animation.save(output / "teacher.mp4", writer=writer, dpi=100, progress_callback=progress)
            title = html.escape(config["scenario"])
            (output / "index.html").write_text(
                '<!doctype html><html lang="en"><meta charset="utf-8">'
                f'<title>UniTSA teacher — {title}</title>'
                '<style>body{margin:2rem auto;max-width:1400px;padding:0 1rem;background:#0b1220;'
                'color:#e2e8f0;font:16px system-ui}video{width:100%;border-radius:12px}p{color:#94a3b8}</style>'
                f'<h1>UniTSA teacher — {title}</h1>'
                '<video controls preload="metadata" poster="preview.png" src="teacher.mp4"></video>'
                '<p>Recorded closed-loop simulation on the authors’ scenario. Use the player to pause and seek. '
                'The video shows vehicle motion, actual recorded signal states, and the teacher’s last decision.</p></html>\n'
            )
            print("Video:", output / "teacher.mp4")
            print("Player:", output / "index.html")
    finally:
        plt.close(fig)
