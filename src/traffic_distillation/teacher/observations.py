"""Encode each local traffic-light state using the UniTSA checkpoint convention."""

import numpy as np


FEATURE_NAMES = (
    "occupancy_div_100", "is_straight", "is_left", "is_right",
    "lane_count_div_5", "is_now_phase", "is_next_phase",
)


def encode_frame(tls_state):
    movements = tls_state["movement_ids"]
    if not 0 < len(movements) <= 12:
        raise ValueError(f"UniTSA expects 1–12 movements, got {len(movements)}")
    frame = np.zeros((12, 7), dtype=np.float32)
    for index, movement in enumerate(movements):
        direction = tls_state["movement_directions"][movement]
        if direction not in {"s", "l", "r"}:
            raise ValueError(f"Unsupported movement direction: {direction}")
        frame[index] = [
            tls_state["last_step_occupancy"][index] / 100,
            direction == "s", direction == "l", direction == "r",
            tls_state["movement_lane_numbers"][movement] / 5,
            tls_state["this_phase"][index], tls_state["next_phase"][index],
        ]
    if not np.isfinite(frame).all():
        raise ValueError("Observation contains non-finite features")
    return frame


def encode_local_frame(simulation, tls_id, tls_state, feature_version="legacy"):
    """Version the semantic next-green-phase repair without changing old experiments."""
    if feature_version == "legacy":
        return encode_frame(tls_state)
    if feature_version != "next_phase_v2":
        raise ValueError(f"Unknown feature version: {feature_version}")
    traffic_light = simulation.scene_objects["tls"].traffic_lights[tls_id]
    controller = traffic_light.tls_action
    next_index = (controller.phase_index + 1) % controller.num_green_phases
    permitted = set(traffic_light.phase2movements[next_index])
    repaired = dict(tls_state)
    repaired["next_phase"] = [movement in permitted for movement in tls_state["movement_ids"]]
    return encode_frame(repaired)
