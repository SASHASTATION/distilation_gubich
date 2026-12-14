"""Анимация сохранённых траекторий; для MP4 требуется ffmpeg."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import sumolib
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

from traffic_distillation.config import DEFAULT_EXPERIMENT, load_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--input-dir", type=Path, help="Папка прогона; по умолчанию reference")
    parser.add_argument("--show", action="store_true", help="Открыть окно анимации")
    args = parser.parse_args()
    config = load_experiment(args.experiment)
    source = (args.input_dir or config["reference"]).resolve()
    output = config["results"] / "videos" / source.name / "simulation.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    # Загрузка дорожной сети
    net = sumolib.net.readNet(str(config["network"]))

    # Загрузка траекторий
    root = ET.parse(source / "trajectories.xml").getroot()

    frames = []

    for step in root.findall("timestep"):
        vehicles = []

        for vehicle in step.findall("vehicle"):
            vehicles.append({
                "id": vehicle.get("id"),
                "x": float(vehicle.get("x")),
                "y": float(vehicle.get("y")),
                "speed": float(vehicle.get("speed")),
            })

        frames.append({
            "time": float(step.get("time")),
            "vehicles": vehicles,
        })

    print(f"Загружено кадров: {len(frames)}")

    # Создание графика
    fig, ax = plt.subplots(figsize=(14, 8))

    fig.patch.set_facecolor("#17251f")
    ax.set_facecolor("#17251f")

    # Отрисовка дорог
    for edge in net.getEdges():
        for lane in edge.getLanes():
            x, y = zip(*lane.getShape())

            ax.plot(
                x, y,
                color="#4b5563",
                linewidth=5,
                solid_capstyle="round",
                zorder=1
            )

            ax.plot(
                x, y,
                color="#9ca3af",
                linewidth=0.5,
                linestyle="--",
                zorder=2
            )

    # Расположение светофоров
    for node in net.getNodes():
        if node.getType().startswith("traffic_light"):
            x, y = node.getCoord()

            ax.scatter(
                x, y,
                color="orange",
                marker="s",
                s=70,
                zorder=4
            )

            ax.text(
                x + 8, y + 8,
                node.getID(),
                color="white"
            )

    # Объект для отображения автомобилей
    cars = ax.scatter(
        [], [],
        c=[],
        cmap="RdYlGn",
        vmin=0,
        vmax=15,
        s=25,
        zorder=5
    )

    colorbar = fig.colorbar(cars, ax=ax)
    colorbar.set_label("Speed (m/s)", color="white")
    colorbar.ax.tick_params(colors="white")

    # Информация о симуляции
    info = ax.text(
        0.02, 0.97, "",
        transform=ax.transAxes,
        color="white",
        fontsize=12,
        verticalalignment="top"
    )

    ax.set_aspect("equal")
    ax.autoscale()
    ax.set_axis_off()

    ax.set_title(
        "SUMO — Traffic Simulation",
        color="white",
        fontsize=16
    )

    # Обновление каждого кадра
    def update(frame_index):
        frame = frames[frame_index]
        vehicles = frame["vehicles"]

        if vehicles:
            positions = np.array([
                [v["x"], v["y"]]
                for v in vehicles
            ])

            speeds = np.array([
                v["speed"]
                for v in vehicles
            ])

            cars.set_offsets(positions)
            cars.set_array(speeds)

        else:
            cars.set_offsets(np.empty((0, 2)))
            cars.set_array(np.array([]))

        info.set_text(
            f"Time: {frame['time']:.1f} s\n"
            f"Vehicles: {len(vehicles)}"
        )

        return cars, info


    # Создание анимации
    ani = animation.FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=100,
        blit=True,
        repeat=True
    )

    plt.tight_layout()

    ani.save(
        str(output),
        writer="ffmpeg",
        fps=10,
        dpi=150
    )

    if args.show:
        plt.show()
    plt.close(fig)
    print(output)
