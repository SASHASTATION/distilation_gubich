"""Read transport metrics without confusing insertion delay with traffic waiting."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET


def completed_trips(source):
    return {row.get("id"): row.attrib for row in ET.parse(Path(source) / "tripinfo.xml").getroot().findall("tripinfo")
            if float(row.get("arrival", "-1")) >= 0 and not row.get("vaporized")}


def read_metrics(source):
    source = Path(source)
    config = json.loads((source / "config.json").read_text())
    steps = ET.parse(source / "summary.xml").getroot().findall("step")
    times = [float(row.get("time")) for row in steps]
    if times != list(range(config["seconds"])):
        raise ValueError(f"Incomplete or unexpected one-second summary: {source}")
    trips = completed_trips(source)
    last = steps[-1]
    if len(trips) != int(last.get("arrived")):
        raise ValueError("TripInfo and summary completion counts differ")
    halted = [int(row.get("halting")) for row in steps]
    metrics = {"seed": config["seed"], "controller": config["controller"], "run": str(source),
               "arrived": len(trips), "inserted": int(last.get("inserted")),
               "remaining": int(last.get("running")), "waiting_for_insertion": int(last.get("waiting")),
               "mean_halting": mean(halted), "max_halting": max(halted),
               "halting_vehicle_seconds": sum(halted),
               "collision_flag": int(any(int(row.get("collisions")) > 0 for row in steps)),
               "teleport_flag": int(any(int(row.get("teleports")) > 0 for row in steps))}
    for field, column in (("duration", "mean_trip_duration_s"), ("waitingTime", "mean_waiting_time_s"),
                          ("timeLoss", "mean_time_loss_s")):
        metrics[column] = mean(float(trip[field]) for trip in trips.values()) if trips else None
    return metrics


def decisions_signature(source):
    with (Path(source) / "decisions.csv").open() as stream:
        return [(row["tls_id"], float(row["time_before_s"]), int(row["action"])) for row in csv.DictReader(stream)]


def physical_trace_hash(source, filename):
    # Ignore XML comments with wall-clock timestamps and paths to output files.
    root = ET.parse(Path(source) / filename).getroot()
    return hashlib.sha256(ET.tostring(root, encoding="utf-8")).hexdigest()


def longest_signal_hold(source, tls_id):
    """Longest unchanged signal string in one-second recordings (green or transition)."""
    longest = current = 0
    previous_state, previous_time = None, None
    for row in ET.parse(Path(source) / f"tls_states_{tls_id}.xml").getroot():
        timestamp, state = float(row.get("time")), row.get("state")
        current = current + 1 if state == previous_state and previous_time is not None and timestamp == previous_time + 1 else 1
        longest = max(longest, current)
        previous_time, previous_state = timestamp, state
    return longest
