# Two intersections for UniTSA

This is a separate, generated variant of `../two_intersections/`. The original
network, trips, routes, and historical results are preserved.

## Contents

| File | Purpose |
| --- | --- |
| `network.net.xml` | Two signalized intersections, A0 and B0, with no U-turn connections |
| `trips.trips.xml` | 1,800 seeded boundary-to-boundary trips, one departure every 2 seconds |
| `routes.rou.xml` | Routes calculated by SUMO duarouter; no ignored routing errors |
| `detectors.add.xml` | 16 lane-area detectors using the tshub naming convention |
| `scenario.sumocfg` | SUMO configuration loading the network, routes, and detectors |
| `experiment.toml` | Paths and settings for the project's commands |
| `manifest.json` | Generator settings, SUMO version, movement IDs, and route counts |

The layout follows the original grid: two junctions separated by 300 m,
200 m boundary attachments, and two lanes per direction. Each junction has
12 movements: left, straight, and right for each of four approaches.
Each incoming lane has an E2 detector ending at its stop line and covering
up to 200 m. Shared lanes contribute to all their permitted movements, as
in the authors' feature extraction.

## Generation

From the repository root in the active environment:

```bash
python scripts/prepare_two_intersections.py
```

Defaults are seed 42, 1,800 vehicles, and a 2-second departure period.
The default demand spans an hour, with departures from t=0 to t=3598 s.
The simulation example in experiment.toml runs only the first 600 seconds.
Seed 42 gives 1,078 routes crossing both intersections. Each of the six
boundary entry edges receives exactly 300 vehicles.

The original demand contained U-turns and vehicles starting or ending on
the road between the lights. It is not reused. The new demand chooses six
boundary entry edges and a different exit boundary. This changes origin–
destination pairs while keeping the original departure rate. Compare future
teacher, student, and fixed-time runs using this same new demand.

Regeneration replaces the known generated files in this folder. For another
seed without overwriting them, use a separate directory:

```bash
python scripts/prepare_two_intersections.py --seed 43 --output-dir experiments/two_intersections_unitsa_seed43
```

## Validation and baseline

```bash
python scripts/validate_unitsa_scenario.py
python scripts/run_simulation.py --experiment experiments/two_intersections_unitsa/experiment.toml
```

Validation runs 60 seconds with a scripted KEEP action for both lights.
It checks real detector readings, matches every encoded frame against the
original UniTSA encoder, and verifies that the checkpoint accepts both
`(5, 12, 7)` observations, individually and as a `(2, 5, 12, 7)` batch.
Teacher test predictions are not applied to the simulation.

Reports and example observations are saved under
`results/two_intersections_unitsa/runs/validation-*/`:

- `validation.json`: checks, movement IDs, occupancy, and input shapes.
- `sample_observations.npz`: arrays A0 and B0, each `(61, 5, 12, 7)`,
  plus their `time_seconds`. The first five history frames repeat the initial state.
- A copy of the input scenario, summary.xml, and trajectories.xml.

The second command is a separate 600-step baseline using the network's
fixed signal programs. Its output is stored under `runs/run-*/`.
New detector output is written inside each run, not into this input folder.

## Two independent UniTSA models

```bash
python scripts/run_two_teachers.py --visualize --open
```

Two persistent Python worker processes each load their own copy of the
same UniTSA checkpoint. One receives only A0's `(5, 12, 7)` observations;
the other receives only B0's. Both control a single shared SUMO simulation,
using the same routes. The model weights are not shared in memory.
The coordinator prints both worker PIDs and records their ownership.

Each light has its own five-frame history and decision clock. A model is
queried only when its light is ready. KEEP lasts 5 seconds; SWITCH uses an
8-second interval including the yellow transition. The coordinator advances
SUMO once per second and updates both histories, even when only one model
is ready. Training is not performed.

`--seconds 60` selects a shorter experiment. `--experiment <TOML>` selects
another generated variant. `--visualize` renders a replay after the run;
`--open` renders and opens the player in your browser. For an existing run:

```bash
python scripts/visualize_two_teachers.py --open
```

Results are saved in `results/two_intersections_unitsa/runs/teacher-*/`:

| File | Contents |
| --- | --- |
| `config.json` | Controller type, checkpoint hash, seed, duration, and traffic-light IDs |
| `run_summary.json` | Separate worker PIDs, ownership, decision counts, and completed-trip metrics |
| `decisions.csv` | Intersection ID, worker PID, action, and local decision interval |
| `tls_states_A0.xml`, `tls_states_B0.xml` | Actual signals at each simulation second |
| `summary.xml`, `tripinfo.xml`, `trajectories.xml` | Traffic statistics, completed trips, and vehicle motion |
| `scenario/` | Input snapshot and detector output |

`time_after_s` in decisions.csv is clipped to the episode end;
`scheduled_next_decision_s` retains the controller's full 5- or 8-second deadline.
The 600-second episode ends at t=600, even if a decision interval extends further.
Metrics in run_summary.json cover completed trips only, so they omit vehicles
still traveling at the episode end.

Videos, preview PNGs, and local HTML players are written to `videos/teacher-*/`.
Replays use 10x speed by default and show the actual recorded signals, model
ownership, and last decision for each light. Use `--input-dir <run directory>`
with visualize_two_teachers.py to select a specific experiment.

In the first checked 600-second run, each model made 75 SWITCH decisions
and no KEEP decisions. This is the checkpoint's observed behavior on this
scenario; independent model processes need not choose different actions.
Run the paired traffic-quality comparison with `python scripts/compare_controllers.py`:
fixed-time, Always SWITCH, and two UniTSA processes on five seeded demands.
It produces a table, CSV, JSON, PNG/PDF plots, and all raw runs under
`results/two_intersections_unitsa/comparisons/`. In the first comparison,
UniTSA and Always SWITCH had identical actions, recorded signals, and vehicle
trajectories on every seed. A labeled distillation dataset is a later step.
No teacher retraining has been performed.
