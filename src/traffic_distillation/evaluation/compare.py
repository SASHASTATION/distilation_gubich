"""Reproducible paired comparisons on independently generated traffic demands."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import mkdtemp

from traffic_distillation.config import load_experiment
from traffic_distillation.evaluation.metrics import completed_trips, decisions_signature, longest_signal_hold, physical_trace_hash, read_metrics
from traffic_distillation.simulation.prepare_unitsa import generate_scenario
from traffic_distillation.teacher.two_intersections import DEFAULT_EXPERIMENT, run_experiment


POLICIES = ("fixed_time", "always_switch", "unitsa")
LABELS = {"fixed_time": "SUMO fixed-time", "always_switch": "Always SWITCH", "unitsa": "2 × UniTSA"}
METRICS = (("mean_waiting_time_s", "Ожидание завершённых поездок, с ↓"),
           ("mean_trip_duration_s", "Длительность завершённых поездок, с ↓"),
           ("mean_halting", "Стоящих машин в сети, среднее ↓"),
           ("arrived", "Завершили поездку ↑"), ("remaining", "Осталось в сети ↓"),
           ("waiting_for_insertion", "Ждут выезда вне сети к концу ↓"))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    result = {}
    keys = [key for key, _ in METRICS] + ["mean_time_loss_s", "max_halting", "halting_vehicle_seconds"]
    for policy in POLICIES:
        local = [row for row in rows if row["policy"] == policy]
        result[policy] = {}
        for key in keys:
            values = [row[key] for row in local if row[key] is not None]
            result[policy][key] = {"mean": mean(values) if values else None,
                                   "std": stdev(values) if len(values) > 1 else 0.0,
                                   "n": len(values)}
    return result


def comparison_table(stats):
    lines = ["| Метрика | SUMO fixed-time | Всегда SWITCH | Две UniTSA |",
             "|---|---:|---:|---:|"]
    for key, label in METRICS:
        cells = []
        for policy in POLICIES:
            value = stats[policy][key]
            cells.append(f"{value['mean']:.2f} ± {value['std']:.2f}" if value["mean"] is not None else "нет завершённых поездок")
        lines.append("| " + " | ".join([label, *cells]) + " |")
    return "\n".join(lines)


def make_chart(output, stats, seeds, seconds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (key, title) in zip(axes.flat, (
            ("mean_waiting_time_s", "Waiting time, completed trips (s) ↓"),
            ("mean_trip_duration_s", "Travel time, completed trips (s) ↓"),
            ("mean_halting", "Mean stopped vehicles in network ↓"),
            ("arrived", "Completed trips ↑"))):
        heights = [stats[policy][key]["mean"] or 0 for policy in POLICIES]
        deviations = [stats[policy][key]["std"] for policy in POLICIES]
        bars = ax.bar(range(3), heights, yerr=deviations, capsize=5, color=["#64748b", "#f59e0b", "#0284c7"])
        ax.set_xticks(range(3), [LABELS[policy] for policy in POLICIES], fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(1, max(value + error for value, error in zip(heights, deviations))) * 1.25)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.bar_label(bars, labels=[f"{stats[policy][key]['mean']:.2f}" if stats[policy][key]["mean"] is not None else "n/a"
                                  for policy in POLICIES], padding=12, fontsize=9)
    fig.suptitle(f"Paired controller comparison | {len(seeds)} seeds | {seconds} s per run\nError bars: sample standard deviation", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output / "comparison.png", dpi=180)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


def run_comparison(experiment=DEFAULT_EXPERIMENT, seeds=(42, 43, 44, 45, 46), seconds=None):
    config = load_experiment(experiment)
    seconds = config["simulation"]["steps"] if seconds is None else seconds
    generation = json.loads((Path(experiment).resolve().parent / "manifest.json").read_text())
    comparisons = config["results"] / "comparisons"
    comparisons.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="comparison-", dir=comparisons))
    protocol = {"seeds": list(seeds), "seconds_per_run": seconds, "policies": list(POLICIES),
                "vehicles_per_demand": generation["vehicle_count"],
                "demand_profile": generation.get("demand_profile", "balanced"),
                "demand_horizon_seconds": generation["demand_end_seconds"],
                "departure_period_seconds": generation["departure_period_seconds"],
                "averaging": "equal-weight seeds, sample standard deviation (ddof=1)",
                "trip_population": "completed trips; stopped-vehicle metrics include all active vehicles",
                "method": "same libsumo runner, input hashes, seed, traffic settings and duration within each triplet"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    rows, checks, cohort_rows = [], [], []
    for seed in seeds:
        print(f"\n=== Seed {seed}: three paired controllers ===", flush=True)
        inputs = output / "inputs" / f"seed-{seed}"
        generate_scenario(inputs, seed, generation["vehicle_count"], generation["departure_period_seconds"],
                          generation["max_detector_length_m"], profile=generation.get("demand_profile", "balanced"))
        sources = {}
        metadata = {}
        for policy in POLICIES:
            print(f"Starting {policy}", flush=True)
            sources[policy] = run_experiment(inputs / "experiment.toml", seconds, controller=policy,
                                              runs_dir=output / "runs" / f"seed-{seed}")
            metadata[policy] = json.loads((sources[policy] / "config.json").read_text())
            rows.append({"policy": policy, **read_metrics(sources[policy])})
        reference = metadata["fixed_time"]
        for policy in POLICIES:
            for key in ("input_sha256", "traffic_settings", "seed", "seconds"):
                if metadata[policy][key] != reference[key]:
                    raise ValueError(f"Unmatched {key} for {policy}, seed {seed}")
        teacher_decisions = decisions_signature(sources["unitsa"])
        checks.append({"seed": seed,
                       "teacher_keep_decisions": sum(action == 1 for _, _, action in teacher_decisions),
                       "same_decisions_as_always_switch": teacher_decisions == decisions_signature(sources["always_switch"]),
                       "identical_vehicle_trajectories": physical_trace_hash(sources["unitsa"], "trajectories.xml") ==
                                                           physical_trace_hash(sources["always_switch"], "trajectories.xml"),
                       "identical_signal_traces": all(physical_trace_hash(sources["unitsa"], f"tls_states_{tls}.xml") ==
                                                      physical_trace_hash(sources["always_switch"], f"tls_states_{tls}.xml")
                                                      for tls in config["teacher"]["tls_ids"]),
                       "teacher_max_unchanged_signal_seconds": {
                           tls: longest_signal_hold(sources["unitsa"], tls) for tls in config["teacher"]["tls_ids"]}})
        trips = {policy: completed_trips(source) for policy, source in sources.items()}
        common = set.intersection(*(set(value) for value in trips.values()))
        for policy in POLICIES:
            cohort_rows.append({"seed": seed, "policy": policy, "common_completed_vehicles": len(common),
                                "mean_waiting_time_s": mean(float(trips[policy][v]["waitingTime"]) for v in common) if common else None,
                                "mean_trip_duration_s": mean(float(trips[policy][v]["duration"]) for v in common) if common else None})
        print("Paired checks:", checks[-1], flush=True)
    return write_report(output, protocol, rows, checks, cohort_rows)


def write_report(output, protocol, rows, checks, cohort_rows):
    """Render saved raw-run measurements without repeating simulations."""
    seeds, seconds = protocol["seeds"], protocol["seconds_per_run"]
    stats = aggregate(rows)
    write_csv(output / "per_seed.csv", rows)
    write_csv(output / "common_completed_cohort.csv", cohort_rows)
    aggregate_rows = []
    for key, label in METRICS:
        row = {"metric": key, "description": label}
        for policy in POLICIES:
            row[policy + "_mean"] = stats[policy][key]["mean"]
            row[policy + "_std"] = stats[policy][key]["std"]
        aggregate_rows.append(row)
    write_csv(output / "comparison.csv", aggregate_rows)
    (output / "comparison.json").write_text(json.dumps({"protocol": protocol, "statistics": stats,
                                                         "policy_checks": checks, "per_seed": rows}, indent=2) + "\n")
    table = comparison_table(stats)
    equivalent = all(check["same_decisions_as_always_switch"] and check["identical_vehicle_trajectories"] and
                     check["identical_signal_traces"] for check in checks)
    conclusion = ("Во всех проверенных seed UniTSA повторила правило «всегда SWITCH»: совпали действия, сигналы и траектории. "
                  "Дополнительного транспортного выигрыша от нейросети в этих условиях не обнаружено."
                  if equivalent else "Поведение UniTSA отличается от правила «всегда SWITCH» хотя бы для одного seed; см. policy_checks в comparison.json.")
    if not equivalent and stats["unitsa"]["arrived"]["mean"] < stats["always_switch"]["arrived"]["mean"] and stats["unitsa"]["mean_halting"]["mean"] > stats["always_switch"]["mean_halting"]["mean"]:
        conclusion += (" UniTSA завершает меньше поездок и накапливает больше стоящих машин, чем Always SWITCH. "
                       "Низкое среднее ожидание завершённых поездок не означает улучшения всей системы: "
                       "застрявшие машины не входят в эту среднюю величину. Длительные удержания сигналов "
                       "записаны в teacher_max_unchanged_signal_seconds.")
    report = (f"# Сравнение контроллеров\n\nSeed: {', '.join(map(str, seeds))}; длительность каждого прогона: {seconds} с.\n\n"
              "Для каждого seed заново сгенерирован спрос. Все три контроллера используют одни и те же входные файлы "
              "и параметры SUMO; это проверено по хешам и metadata. UniTSA и Always SWITCH используют один next_or_not-контроллер, "
              "fixed-time сохраняет исходную программу сети.\n\nЗначения: среднее ± выборочное стандартное отклонение между seed.\n\n"
              + table + "\n\n" + conclusion + "\n\n"
              "Время ожидания, длительность и timeLoss усредняются только по завершённым поездкам. "
              "Число стоящих машин усредняется по всем секундам и всем активным автомобилям. "
              "Сопоставление одних и тех же завершивших поездку автомобилей сохранено отдельно в common_completed_cohort.csv. "
              "Его выборка также исключает не завершившие поездку машины.\n\n"
              f"Профиль спроса: {protocol['demand_profile']}; горизонт спроса: {protocol['demand_horizon_seconds']:g} с; "
              f"горизонт наблюдения: {seconds} с. "
              "Это предварительный эксперимент на одной геометрии, а не доказательство для всех сетей и нагрузок.\n\n"
              "Файлы: comparison.csv, per_seed.csv, comparison.json, comparison.png, comparison.pdf; "
              "inputs/ содержит входы, runs/ — все 15 исходных прогонов при стандартном наборе из пяти seed.\n")
    (output / "report.md").write_text(report)
    make_chart(output, stats, seeds, seconds)
    print("\n" + table + "\n\n" + conclusion, flush=True)
    print("Report:", output / "report.md", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--seconds", type=int)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    run_comparison(args.experiment, args.seeds, args.seconds)
