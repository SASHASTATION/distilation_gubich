"""Минимальный цикл управления SUMO готовой политикой UniTSA."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
from tempfile import mkdtemp
import tomllib
import xml.etree.ElementTree as ET

from traffic_distillation.config import REPOSITORY_ROOT


DEFAULT_CONFIG = REPOSITORY_ROOT / "experiments/unitsa_teacher/experiment.toml"
ACTION_NAMES = {0: "switch", 1: "keep"}


def run_teacher(config):
    # Импорт sumo устанавливает SUMO_HOME для установленного eclipse-sumo.
    import sumo  # noqa: F401
    import numpy as np
    import torch
    from loguru import logger
    from stable_baselines3 import PPO

    upstream = REPOSITORY_ROOT / "third_party/Universal-Light"
    # Нужен также при распаковке checkpoint: в нём сохранён класс EAttention.
    sys.path.insert(0, str(upstream))
    from sumo_env.make_tsc_env import make_env

    logger.remove()  # Убираем подробный лог библиотек на каждой секунде.
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = PPO.load(
        upstream / "save_models/last_rl_model.zip",
        device="cpu",
        # Расписание learning rate не используется при инференсе.
        custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0},
    )

    runs = REPOSITORY_ROOT / "results" / config["name"] / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="run-", dir=runs))
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    # Копия сохраняет входные файлы и оставляет вывод детекторов вне submodule.
    scenario_root = output / "scenario"
    shutil.copytree(
        upstream / "sumo_datasets" / config["scenario"],
        scenario_root / config["scenario"],
        ignore=shutil.ignore_patterns("*.output.xml", "*.out.xml", ".DS_Store"),
    )
    # Включаем штатную запись сигналов SUMO только в копии сценария.
    scenario = scenario_root / config["scenario"]
    signal_file = scenario / "add/tls_state.add.xml"
    signal_tree = ET.parse(signal_file)
    for event in signal_tree.getroot().findall("timedEvent"):
        event.set("source", config["tls_id"])
        event.set("dest", str(output / "tls_states.xml"))
    signal_tree.write(signal_file, encoding="utf-8", xml_declaration=True)
    sumocfg = scenario / "env" / config["sumocfg"]
    config_tree = ET.parse(sumocfg)
    additional = config_tree.getroot().find("input/additional-files")
    additional.set("value", additional.attrib["value"] + ",../add/tls_state.add.xml")
    config_tree.write(sumocfg, encoding="utf-8", xml_declaration=True)
    env_config = {
        "tls_id": config["tls_id"],
        "sumocfg": config["sumocfg"],
        "nets": [config["network"]],
        "routes": [config["route"]],
    }
    env = make_env(
        root_folder=str(scenario_root),
        init_config=env_config,
        env_dict={config["scenario"]: env_config},
        num_seconds=config["seconds"],
        use_gui=False,
        log_file=str(output),
        env_index=0,
    )()
    simulation = env.unwrapped.tsc_env
    simulation.sumo_seed = config["seed"]
    # В закреплённой версии tshub передача --seed находится в ветке False.
    # Одновременно это оставляет в tripinfo только завершённые поездки.
    simulation.tripinfo_output_unfinished = False
    simulation.trip_info = str(output / "tripinfo.xml")
    simulation.summary = str(output / "summary.xml")
    simulation.fcd_output = str(output / "trajectories.xml")

    print(f"Сценарий: {config['scenario']}, светофор: {config['tls_id']}")
    print(f"Лимит: {config['seconds']} с, seed: {config['seed']}, GUI: выключен")
    counts = {"switch": 0, "keep": 0}
    total_reward = 0.0
    decisions = 0
    try:
        # reset запускает SUMO и формирует первое наблюдение (5, 12, 7).
        obs, info = env.reset(seed=config["seed"])
        print("Форма наблюдения:", obs.shape)
        if obs.shape != model.observation_space.shape:
            raise ValueError(f"Форма наблюдения {obs.shape} не соответствует checkpoint")
        with (output / "decisions.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["decision", "time_before_s", "time_after_s", "action", "meaning", "reward"])
            while True:
                time_before = float(simulation.sim_step)
                # Модель получает наблюдение и выбирает 0 (switch) или 1 (keep).
                action, _ = model.predict(obs, deterministic=True)
                action = int(action.item())
                # Wrapper применяет действие и прокручивает несколько секунд SUMO.
                obs, reward, terminated, truncated, info = env.step(action)
                seconds = float(simulation.sim_step)
                decisions += 1
                counts[ACTION_NAMES[action]] += 1
                total_reward += float(reward)
                writer.writerow([decisions, time_before, seconds, action, ACTION_NAMES[action], float(reward)])
                if decisions <= 5 or decisions % 20 == 0:
                    print(f"Решение {decisions}: t={time_before:.0f} → {seconds:.0f} с, {ACTION_NAMES[action]}")
                if terminated or truncated:
                    break
    finally:
        env.close()

    summary = {
        "scenario": config["scenario"],
        "seed": config["seed"],
        "requested_seconds": config["seconds"],
        "simulated_seconds": seconds,
        "observation_shape": list(model.observation_space.shape),
        "decisions": decisions,
        "actions": counts,
        "total_reward": total_reward,
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Готово: {decisions} решений, {seconds:.0f} с симуляции; действия: {counts}")
    print("Результаты:", output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seconds", type=int, help="Переопределить длительность из TOML")
    args = parser.parse_args()
    with args.experiment.open("rb") as stream:
        config = tomllib.load(stream)
    if args.seconds is not None:
        config["seconds"] = args.seconds
    if config["seconds"] <= 0:
        parser.error("Длительность должна быть положительной")
    run_teacher(config)
