"""Presentation replay of student versus a baseline; entirely local, without ESP."""

import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
import numpy as np
import sumolib
import torch

from traffic_distillation.config import REPOSITORY_ROOT, load_experiment, resolve_saved_path
from traffic_distillation.student.model import load_student
from traffic_distillation.teacher.scratch import baseline_actions
from traffic_distillation.teacher.scratch_env import ScratchWorld


class RecordingWorld(ScratchWorld):
    """Observe each second without changing the existing control or reward logic."""

    def __init__(self, cases, workspace):
        super().__init__(cases, workspace)
        self.frames = []

    def update_lights(self):
        super().update_lights()
        if self.frames and self.frames[-1]['time'] == self.time:
            self.frames.pop()
        vehicles = self.sumo.vehicle.getIDList()
        self.frames.append(dict(
            time=self.time,
            positions=[self.sumo.vehicle.getPosition(v) for v in vehicles],
            speeds=[self.sumo.vehicle.getSpeed(v) for v in vehicles],
            signals=[self.sumo.trafficlight.getRedYellowGreenState(t) for t in self.tls_ids],
            arrived=self.arrived, pending=sum(self.pending().values()),
            stopped=sum(self.sumo.lane.getLastStepHaltingNumber(lane)
                        for light in self.lights.values() for lane in light['incoming']),
            cost=sum(light['cost'] for light in self.lights.values()) / max(self.time, 1)))


def record(case, workspace, model=None, baseline='always_switch'):
    world = RecordingWorld([case['experiment']], workspace)
    try:
        observations = world.reset()
        rng = np.random.default_rng(case['seed'])
        while world.time < world.seconds:
            actions = (model.predict(observations)[0] if model is not None
                       else baseline_actions(world, baseline, rng))
            observations, _, _, _ = world.advance(actions)
        summary = world.summary()
        if summary['unaccounted_vehicles'] or summary['collisions'] or summary['teleports']:
            raise RuntimeError(f'Invalid simulation: {summary}')
        return dict(frames=world.frames, summary=summary)
    finally:
        world.close()


def render(case, recordings, output, fps, preview_only):
    network_path = load_experiment(case['experiment'])['network']
    network = sumolib.net.readNet(str(network_path), withInternal=True)
    connections = ET.parse(network_path).getroot().findall('connection')
    colors = {'r': '#ff5468', 'y': '#ffc857', 'g': '#4ade80'}
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor='#0b1220')
    fig.subplots_adjust(left=.025, right=.975, bottom=.16, top=.8, wspace=.06)
    fig.suptitle('Student vs baseline | both intersections controlled on Mac',
                 color='white', fontsize=17, y=.96)
    fig.text(.5, .9, f"{case['profile']} | seed {case['seed']} | same traffic and phase constraints | {fps}x playback",
             ha='center', color='#94a3b8', fontsize=11)
    fig.text(.5, .055, 'Cars: purple = slow, yellow = fast. Signal curves: actual red / yellow / green.\n'
             'Cost = time-averaged congestion index (lower is better). Recorded SUMO replay; no ESP connected.',
             ha='center', color='#94a3b8', fontsize=10)
    panels = []
    for ax, (name, data) in zip(axes, recordings.items()):
        ax.set_facecolor('#101e30')
        for edge in network.getEdges(withInternal=True):
            for lane in edge.getLanes():
                shape = np.asarray(lane.getShape())
                ax.plot(shape[:, 0], shape[:, 1], color='#46566d', lw=2, zorder=1)
        for tls in ('A0', 'B0'):
            x, y = network.getNode(tls).getCoord()
            ax.text(x + 10, y + 22, tls, color='white', weight='bold')
        # Show the connecting road and approaches without wasting space on far boundaries.
        coords = np.asarray([network.getNode(t).getCoord() for t in ('A0', 'B0')])
        ax.set_xlim(coords[:, 0].min() - 150, coords[:, 0].max() + 150)
        ax.set_ylim(coords[:, 1].min() - 150, coords[:, 1].max() + 150)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(name, color='white', fontsize=14, pad=15)
        cars = ax.scatter([], [], c=[], cmap='viridis', vmin=0, vmax=15,
                          s=13, zorder=5)
        movements = []
        for tls in ('A0', 'B0'):
            local = [c for c in connections if c.get('tl') == tls]
            collection = LineCollection([network.getLane(c.get('via')).getShape() for c in local],
                                        linewidths=2, zorder=4)
            ax.add_collection(collection)
            movements.append((collection, [int(c.get('linkIndex')) for c in local]))
        info = ax.text(.02, -.1, '', transform=ax.transAxes, color='white', fontsize=10,
                       va='top')
        panels.append((data['frames'], cars, movements, info))
    count = len(panels[0][0])
    if any(len(p[0]) != count for p in panels):
        raise ValueError('Replay lengths differ')

    def update(index):
        for frames, cars, movements, info in panels:
            frame = frames[index]
            cars.set_offsets(np.asarray(frame['positions']).reshape(-1, 2))
            cars.set_array(np.asarray(frame['speeds']))
            for signal, (collection, indices) in zip(frame['signals'], movements):
                collection.set_color([colors.get(signal[i].lower(), '#94a3b8') for i in indices])
            info.set_text(f"t = {frame['time']:3d}s | stopped on approaches: {frame['stopped']}\n"
                          f"Arrived: {frame['arrived']} | pending insertion: {frame['pending']} | Cost: {frame['cost']:.2f}")

    try:
        preview = max(range(count), key=lambda i: sum(len(p[0][i]['speeds']) for p in panels))
        update(preview)
        fig.savefig(output / 'preview.png', dpi=120, facecolor=fig.get_facecolor())
        if not preview_only:
            animation = FuncAnimation(fig, update, frames=count, interval=1000 / fps, blit=False)
            def progress(index, total):
                if index % 100 == 0 or index == total - 1:
                    print(f'Rendering {index + 1}/{total} frames', flush=True)
            animation.save(output / 'comparison.mp4', dpi=100,
                           writer=FFMpegWriter(fps=fps, codec='libx264',
                                              extra_args=['-pix_fmt', 'yuv420p', '-crf', '20']),
                           progress_callback=progress)
    finally:
        plt.close(fig)
    player = output / 'index.html'
    media = ('<img src="preview.png" style="width:100%">' if preview_only else
             '<video src="comparison.mp4" poster="preview.png" controls autoplay muted style="width:100%"></video>')
    player.write_text('<!doctype html><meta charset="utf-8"><title>Student replay</title>'
                      '<body style="background:#0b1220;color:white;font:16px system-ui">'
                      f'<h1>Student / {html.escape(case["profile"])}</h1>{media}'
                      '<p>Both intersections run on Mac. Recorded replay, no ESP.</p></body>')
    return player


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=['balanced', 'tidal_peak'], default='tidal_peak')
    parser.add_argument('--seed', type=int, default=1201)
    parser.add_argument('--baseline', choices=['always_switch', 'queue_greedy'], default='always_switch')
    parser.add_argument('--checkpoint', type=Path, default=REPOSITORY_ROOT / 'checkpoints/student/student-mlp/best.pt')
    parser.add_argument('--splits', type=Path, default=REPOSITORY_ROOT / 'results/distillation/runs/student-mlp/splits.json')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--preview-only', action='store_true')
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args()
    if args.fps < 1:
        parser.error('--fps must be positive')
    if not args.preview_only and not shutil.which('ffmpeg'):
        parser.error('ffmpeg is required for MP4')
    cases = json.loads(args.splits.read_text())['test']
    case = next((c for c in cases if c['profile'] == args.profile and c['seed'] == args.seed), None)
    if case is None:
        parser.error('Profile/seed not found in the test manifest (default seeds: 1201–1210)')
    case = dict(case, experiment=str(resolve_saved_path(case['experiment'])))
    output = args.output_dir or (REPOSITORY_ROOT / 'results/student_videos' /
                                f'{args.profile}-{args.seed}-{datetime.now():%Y%m%d-%H%M%S-%f}')
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error('Output directory must be empty; choose a new --output-dir')
    torch.set_num_threads(2)
    model = load_student(args.checkpoint)
    with TemporaryDirectory(prefix='student-video-') as workspace:
        print('Recording student on Mac...', flush=True)
        student = record(case, Path(workspace) / 'student', model=model)
        print(f'Recording baseline {args.baseline}...', flush=True)
        baseline = record(case, Path(workspace) / 'baseline', baseline=args.baseline)
    recordings = {'Student (29-32-16-2)': student, args.baseline.replace('_', ' ').title(): baseline}
    (output / 'recording.json').write_text(json.dumps(dict(case=case, checkpoint=str(args.checkpoint),
                                                          hardware_tested=False, recordings=recordings)))
    player = render(case, recordings, output, args.fps, args.preview_only)
    print(f'Output: {output}', flush=True)
    if args.open:
        import webbrowser
        webbrowser.open(player.as_uri())
