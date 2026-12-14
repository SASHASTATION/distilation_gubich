"""A bounded, reproducible PPO fine-tuning study with disjoint train/validation/test seeds."""

import argparse
import json
from pathlib import Path
import shutil
from statistics import mean, stdev
import subprocess
import sys
from tempfile import mkdtemp
import tomllib

from traffic_distillation.config import REPOSITORY_ROOT
from traffic_distillation.teacher.checkpoints import ORIGINAL, UPSTREAM, freeze_original, sha256


DEFAULT_CONFIG = REPOSITORY_ROOT / "experiments/teacher_finetune/config.toml"


def load_policy(checkpoint, env=None, training=False, parameters=None, seed=7):
    import torch
    from stable_baselines3 import PPO
    sys.path.insert(0, str(UPSTREAM))
    torch.set_num_threads(2 if training else 1)
    lr = parameters["learning_rate"] if training else 0.0
    return PPO.load(checkpoint, env=env, device="cpu",
                    custom_objects={"learning_rate": lr, "lr_schedule": lambda _: lr,
                                    "clip_range": 0.1, "clip_range_vf": None},
                    **{"tensorboard_log": None, "verbose": 0,
                       **({**parameters, "seed": seed} if training else {})})


def actor_fingerprint(model):
    import hashlib
    digest = hashlib.sha256()
    for key, tensor in sorted(model.policy.state_dict().items()):
        if key.startswith(("features_extractor.", "mlp_extractor.policy_net.", "action_net.")):
            digest.update(key.encode())
            digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def evaluate_candidate(checkpoint, manifest, output):
    from traffic_distillation.teacher.training_env import TrafficSession
    model = load_policy(checkpoint)
    manifest = json.loads(Path(manifest).read_text())
    records = []
    for index, case in enumerate(manifest["validation"]):
        session = TrafficSession(case["experiment"], Path(output).parent / "validation_work" / str(index),
                                 reward=manifest.get("reward"),
                                 unfinished_penalty=manifest.get("selection", {}).get("unfinished_penalty_seconds", 60))
        try:
            while session.time < session.seconds:
                choices = {tls: int(model.predict(session.observation(tls), deterministic=True)[0].item()) for tls in session.ready()}
                session.advance(choices)
            record = {**case, **session.summary()}
            if record["unaccounted_vehicles"] != 0:
                raise ValueError(f"Validation demand not accounted for: {record}")
            records.append(record)
        finally:
            session.close()
    result = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "feature_version": "next_phase_v2", "cases": records,
              "score": mean(record["selection_score"] for record in records)}
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validation score: {result['score']:.4f} (lower is better)", flush=True)
    return result


def candidate_main():
    parser = argparse.ArgumentParser(description="Evaluate one frozen PPO candidate on validation seeds only")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate_candidate(args.checkpoint, args.manifest, args.output)


def audit_features(case, workspace):
    import numpy as np
    from traffic_distillation.teacher.training_env import TrafficSession
    from traffic_distillation.teacher.observations import encode_frame
    session = TrafficSession(case, workspace)
    records = []
    try:
        for tick in range(9):
            if tick in (0, 8):
                for tls in session.tls_ids:
                    legacy = encode_frame(session.state["tls"][tls])
                    corrected = session.frame(tls)
                    np.testing.assert_array_equal(legacy[:, :6], corrected[:, :6])
                    assert corrected[:, 6].sum() > 0
                    records.append({"time": session.time, "tls_id": tls,
                                    "legacy_next_phase": legacy[:, 6].tolist(),
                                    "corrected_next_phase": corrected[:, 6].tolist(),
                                    "first_six_features_unchanged": True})
            if tick < 8:
                session.advance({tls: 0 for tls in session.ready()})
    finally:
        session.close()
    return {"finding": "Pinned tshub leaves next_phase at zero; v2 derives the next cyclic green from phase2movements.",
            "limitation": "This repairs feature semantics; the original checkpoint's historic training input contract is not established.",
            "records": records}


def prepare_cases(output, config):
    from traffic_distillation.simulation.prepare_unitsa import generate_scenario
    splits = {"train": [], "validation": [], "test": []}
    for split, seeds in (("train", config["train_seeds"]), ("validation", config["validation_seeds"]), ("test", config["test_seeds"])):
        for profile in ("balanced", "tidal_peak"):
            for seed in seeds:
                case = output / "datasets" / split / f"{profile}-{seed}"
                vehicles = 600 if split == "train" and profile == "tidal_peak" else (1200 if profile == "tidal_peak" else 1800)
                generate_scenario(case, seed=seed, vehicles=vehicles, period=0.8 if profile == "tidal_peak" else 2,
                                  profile=profile)
                splits[split].append({"profile": profile, "seed": seed, "experiment": str(case / "experiment.toml")})
    manifest = output / "splits.json"
    manifest.write_text(json.dumps({**splits, "reward": config["reward"], "selection": config["selection"]}, indent=2) + "\n")
    return splits, manifest


def final_evaluation(output, splits, best):
    from traffic_distillation.teacher.two_intersections import run_experiment
    from traffic_distillation.evaluation.metrics import read_metrics
    from traffic_distillation.evaluation.compare import write_csv
    variants = {
        "fixed_time": {"controller": "fixed_time"},
        "always_switch": {"controller": "always_switch"},
        "original_legacy": {"feature_version": "legacy"},
        "original_next_phase": {"feature_version": "next_phase_v2"},
        "selected_checkpoint": {"checkpoint": best, "feature_version": "next_phase_v2"},
        "last_trained": {"checkpoint": Path(best).parent / "last.zip", "feature_version": "next_phase_v2"},
    }
    saved_results = output / "test_results.json"
    rows = json.loads(saved_results.read_text())["per_seed"] if saved_results.exists() else []
    # Older reports called the validation-selected policy "finetuned", even at step zero.
    for row in rows:
        if row["variant"] == "finetuned":
            row["variant"] = "selected_checkpoint"
    frozen_best_sha = sha256(best)
    if saved_results.exists():
        assert json.loads(saved_results.read_text())["best_checkpoint_sha256"] == frozen_best_sha
    for case in splits["test"]:
        previous = [row for row in rows if row["profile"] == case["profile"] and row["seed"] == case["seed"]]
        reference = json.loads((Path(previous[0]["run"]) / "config.json").read_text()) if previous else None
        for variant, options in variants.items():
            if any(row["variant"] == variant for row in previous):
                continue
            print(f"TEST {case['profile']} seed={case['seed']} variant={variant}", flush=True)
            source = run_experiment(case["experiment"], runs_dir=output / "test_runs" / f"{case['profile']}-{case['seed']}", **options)
            metadata = json.loads((source / "config.json").read_text())
            if reference is None:
                reference = metadata
            for key in ("input_sha256", "traffic_settings", "seed", "seconds"):
                if metadata[key] != reference[key]:
                    raise ValueError(f"Unpaired held-out test settings: {key}")
            rows.append({"profile": case["profile"], "variant": variant, **read_metrics(source)})
        assert sha256(best) == frozen_best_sha, "Checkpoint changed during test evaluation"
    write_csv(output / "test_per_seed.csv", rows)
    keys = ["arrived", "remaining", "waiting_for_insertion", "mean_halting", "mean_waiting_time_s", "mean_trip_duration_s"]
    stats = {}
    for profile in ("balanced", "tidal_peak"):
        stats[profile] = {}
        for variant in variants:
            local = [row for row in rows if row["profile"] == profile and row["variant"] == variant]
            stats[profile][variant] = {key: {"mean": mean(row[key] for row in local),
                                                    "std": stdev(row[key] for row in local) if len(local) > 1 else 0}
                                              for key in keys}
    (output / "test_results.json").write_text(json.dumps({"best_checkpoint_sha256": frozen_best_sha, "statistics": stats,
                                                         "per_seed": rows, "test_used_for_selection": False}, indent=2) + "\n")
    return stats


def write_final_report(output, config, models, reference, audit, history, stats):
    selected = json.loads((models / "best.json").read_text())
    lines = ["# Дообучение UniTSA", "", f"PPO-шагов: {config['total_timesteps']}; train seed: {config['train_seeds']}; "
             f"validation: {config['validation_seeds']}; test: {config['test_seeds']}.", "",
             "Исходный checkpoint сохранён без изменения. next_phase_v2 вычисляет следующий циклический зелёный; "
             "исходный legacy-вход сохранён для отдельного сравнения. Семантическое исправление не доказывает, "
             "какой вход использовался при историческом обучении checkpoint.", "",
             "Одни общие веса PPO обучались на локальных наблюдениях обоих перекрёстков: роль learner чередуется "
             "между A0 и B0, второй перекрёсток действует текущей общей политикой. Только реально применённые "
             "действия learner попадают в PPO rollout. Награда учитывает стоящие машины, очередь вставки и активные машины; "
             "оценка выбора checkpoint учитывает незавершённые поездки. Ограничение максимального зелёного не добавлялось.", "",
             "Actor и encoder инициализированы из UniTSA; выход critic обнулён под новую награду, состояние Adam сброшено. "
             "Learning rate положительный. Лучший checkpoint выбран только по validation; test выполнен после фиксации best.", "",
             f"Исходный SHA-256: `{reference['sha256']}`.", f"Best: `{models / 'best.zip'}`.", "",
             f"Выбранный checkpoint: {selected['trained_steps']} PPO-шагов; финальный обученный: {config['total_timesteps']} шагов (`last.zip`).",
             ("Validation выбрала начальную политику до обновления весов: этот запуск дообучения не дал подтверждённого улучшения."
              if selected["trained_steps"] == 0 else "Validation выбрала checkpoint после обновления весов."), "",
             "## Выбор checkpoint", "", "| PPO steps | Validation score ↓ |", "|---|---:|"]
    lines += [f"| {row['steps']} | {row['score']:.4f} |" for row in history]
    for profile, local in stats.items():
        lines += ["", f"## Test: {profile}", "", "Среднее ± выборочное стандартное отклонение. Время/ожидание — только завершённые поездки.", "",
                  "| Вариант | Прибыли ↑ | Стоят в сети ↓ | Остались в сети ↓ | Ждут вставки ↓ | Ожидание завершённых, с ↓ |",
                  "|---|---:|---:|---:|---:|---:|"]
        for variant, metrics in local.items():
            cells = [f"{metrics[key]['mean']:.2f} ± {metrics[key]['std']:.2f}" for key in
                     ("arrived", "mean_halting", "remaining", "waiting_for_insertion", "mean_waiting_time_s")]
            lines.append("| " + " | ".join([variant, *cells]) + " |")
    lines += ["", "Артефакты: feature_audit.json, splits.json, training_history.json, test_results.json, test_per_seed.csv, "
              "progress.csv и исходные test_runs/. Результат ограничен одной геометрией и выбранными профилями; "
              "победа дообучения над простыми стратегиями не предполагается заранее."]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    plot_results(output, history, stats)


def plot_results(output, history, stats):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot([row["steps"] for row in history], [row["score"] for row in history], "o-")
    axes[0].set(xlabel="PPO steps", ylabel="Validation cost (lower is better)", title="Checkpoint selection")
    local = stats["tidal_peak"]
    labels = list(local)
    axes[1].bar(range(len(labels)), [local[label]["arrived"]["mean"] for label in labels],
                yerr=[local[label]["arrived"]["std"] for label in labels], capsize=3)
    axes[1].set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=8)
    axes[1].set(ylabel="Completed trips (mean ± sample SD)", title="Held-out tidal traffic: 3 seeds")
    fig.tight_layout()
    fig.savefig(output / "summary.png", dpi=180)
    plt.close(fig)


def run_finetune(config_path=DEFAULT_CONFIG, timesteps=None):
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from traffic_distillation.teacher.training_env import SharedPolicyEnv

    config = tomllib.loads(Path(config_path).read_text())
    if config["feature_version"] != "next_phase_v2":
        raise ValueError("This fine-tuning protocol uses the explicitly versioned next_phase_v2 features")
    if timesteps is not None:
        config["total_timesteps"] = timesteps
    sets = [set(config[key]) for key in ("train_seeds", "validation_seeds", "test_seeds")]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
        raise ValueError("Train, validation, and test seeds must be disjoint")
    if config["total_timesteps"] <= 0 or config["total_timesteps"] % config["ppo"]["n_steps"]:
        raise ValueError("Timesteps must be a multiple of PPO n_steps")
    root = REPOSITORY_ROOT / "results/teacher_finetune/runs"
    root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="finetune-", dir=root))
    models = REPOSITORY_ROOT / "checkpoints/teacher_finetune" / output.name
    models.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    reference = freeze_original()
    (output / "reference.json").write_text(json.dumps(reference, indent=2) + "\n")
    print("Preparing disjoint train/validation/test cases...", flush=True)
    splits, manifest = prepare_cases(output, config)
    audit = audit_features(splits["train"][0]["experiment"], output / "audit_work")
    (output / "feature_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    env = SharedPolicyEnv([row["experiment"] for row in splits["train"]], output / "training_work", config["training_seed"], config["reward"])
    model = load_policy(reference["copy"], env=env, training=True, parameters=config["ppo"], seed=config["training_seed"])
    initial_actor = actor_fingerprint(model)
    torch.nn.init.zeros_(model.policy.value_net.weight)
    torch.nn.init.zeros_(model.policy.value_net.bias)
    model.policy.optimizer = model.policy.optimizer_class(model.policy.parameters(), lr=config["ppo"]["learning_rate"], **model.policy.optimizer_kwargs)
    model.num_timesteps = model._n_updates = 0
    model._last_obs = None
    model.ep_info_buffer = model.ep_success_buffer = None  # Discard telemetry stored in the upstream archive.
    model.set_logger(configure(str(output), ["csv"]))
    env.policy = model
    history = []
    best_score = float("inf")

    class Progress(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 512 == 0:
                print(f"PPO {self.num_timesteps}/{config['total_timesteps']} steps; completed episodes={len(env.completed_episodes)}", flush=True)
            return True

    try:
        targets = list(range(config["checkpoint_interval"], config["total_timesteps"] + 1, config["checkpoint_interval"]))
        if not targets or targets[-1] != config["total_timesteps"]:
            targets.append(config["total_timesteps"])
        for target in [0, *targets]:
            if target:
                if model.lr_schedule(1) <= 0:
                    raise RuntimeError("Fine-tuning learning rate is zero")
                model.learn(total_timesteps=target - model.num_timesteps, callback=Progress(), reset_num_timesteps=False, log_interval=1)
            candidate = models / f"step-{target}.zip"
            model.save(candidate)
            metadata = {"feature_version": "next_phase_v2", "trained_steps": target,
                        "source_sha256": reference["sha256"], "actor_sha256": actor_fingerprint(model)}
            candidate.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            validation = output / f"validation-{target}.json"
            print(f"Validating frozen candidate step={target}", flush=True)
            subprocess.run([sys.executable, str(REPOSITORY_ROOT / "scripts/evaluate_teacher_candidate.py"),
                            "--checkpoint", str(candidate), "--manifest", str(manifest), "--output", str(validation)], check=True)
            score = json.loads(validation.read_text())["score"]
            history.append({"steps": target, "score": score, "checkpoint": str(candidate), **metadata})
            if score < best_score:
                best_score = score
                shutil.copy2(candidate, models / "best.zip")
                (models / "best.json").write_text(json.dumps({**metadata, "validation_score": score}, indent=2) + "\n")
            (output / "training_history.json").write_text(json.dumps(history, indent=2) + "\n")
        model.save(models / "last.zip")
        (models / "last.json").write_text(json.dumps(history[-1], indent=2) + "\n")
    finally:
        env.close()
    assert sha256(ORIGINAL) == reference["sha256"] == sha256(reference["copy"])
    if actor_fingerprint(model) == initial_actor:
        raise RuntimeError("PPO did not change actor/encoder weights")
    (output / "training_episodes.json").write_text(json.dumps(env.completed_episodes, indent=2) + "\n")
    frozen = {"best_checkpoint": str(models / "best.zip"), "sha256": sha256(models / "best.zip"),
              "selection": json.loads((models / "best.json").read_text()), "test_results_read_during_selection": False}
    (output / "best_selection.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("Best checkpoint frozen; now evaluating untouched test seeds.", flush=True)
    stats = final_evaluation(output, splits, models / "best.zip")
    write_final_report(output, config, models, reference, audit, history, stats)
    print("Report:", output / "report.md", flush=True)
    print("Selected checkpoint:", models / "best.zip", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--timesteps", type=int, help="Override the bounded PPO budget")
    args = parser.parse_args()
    run_finetune(args.config, args.timesteps)
