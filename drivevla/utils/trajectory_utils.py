import re
import numpy as np
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Physical constants for nuScenes urban driving
# ---------------------------------------------------------------------------
DT        = 0.5    # seconds between consecutive waypoints
MAX_VEL   = 12.0   # m/s  (~43 km/h)
MAX_ACCEL = 4.0    # m/s²
EGO_W     = 1.85   # ego vehicle width  (metres, same as metric.py self.W)
EGO_L     = 4.084  # ego vehicle length (metres, same as metric.py self.H)


# ===========================================================================
# ORIGINAL FUNCTION — one change: fallback uses velocity-decaying extrapolation
# ===========================================================================

def retrieve_traj(text: str) -> List[Tuple[float, float]]:
    """
    Parse a trajectory from the raw LLM output string.

    CHANGE vs original: fallback when fewer than 6 pairs are parsed now uses
    velocity-decaying extrapolation instead of repeating the last point.

    Repeating the last point freezes the vehicle which can land inside a
    moving agent's bounding box at later timesteps, unfairly inflating
    the collision metric.
    """
    text = re.sub(r'[a-zA-Z]', '', text)
    text = re.sub(r'[\u4e00-\u9fff]', '', text)
    text = re.sub(r'(\d+)\.\\.+', r'\1.', text)
    text = re.sub(r'[<>]', '', text)
    text = re.sub(r'(\d+\.\d+)\s+(\d+\.\d+)(?=\s*[,\)])', r'\1, \2', text)
    text = re.sub(r'(\d+\.\d+)-(\d+\.\d+)', r'\1, \2', text)
    text = re.sub(r'(\(\s*-?\d+\.\d+,\s*-?\d+\.\d+),\s*-?\d+\.\d+(\s*\))', r'\1\2', text)
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'(\d+\.\d+)\.(\d+)', r'\1\2', text)
    text = re.sub(r'(\d+)\.\.(\d+)', r'\1.\2', text)
    text = re.sub(r'(\d+)\.\-(\d+)', r'\1.\2', text)

    coord_pairs = re.findall(r'[\[\(]([-\deE.+]+),\s*([-\deE.+]+)[\]\)]', text)
    coords_list = [(float(x), float(y)) for x, y in coord_pairs]

    if len(coords_list) > 6:
        coords_list = coords_list[:6]

    # CHANGE: velocity-decaying extrapolation instead of point repetition
    if len(coords_list) < 6:
        n_missing = 6 - len(coords_list)
        if len(coords_list) >= 2:
            decay = 0.85
            vx = coords_list[-1][0] - coords_list[-2][0]
            vy = coords_list[-1][1] - coords_list[-2][1]
            for _ in range(n_missing):
                vx *= decay
                vy *= decay
                last = coords_list[-1]
                coords_list.append((last[0] + vx, last[1] + vy))
        else:
            while len(coords_list) < 6:
                coords_list.append(coords_list[-1])

    return coords_list


# ===========================================================================
# ORIGINAL HELPERS — unchanged
# ===========================================================================

def trajectory_is_valid(trajectory: List[Tuple[float, float]]) -> bool:
    return (
        isinstance(trajectory, list)
        and len(trajectory) == 6
        and all(
            isinstance(pt, tuple)
            and len(pt) == 2
            and all(isinstance(c, float) for c in pt)
            for pt in trajectory
        )
    )


def check_traj(trajectory: List[Tuple[float, float]]) -> None:
    assert trajectory_is_valid(trajectory), \
        f"VLM Output Trajectory is not valid: {trajectory}"


# ===========================================================================
# NEW FUNCTIONS — physical feasibility filters used by eval_drivevla.py
# ===========================================================================

def is_kinematically_valid(traj: List[Tuple[float, float]]) -> bool:
    """
    True if trajectory satisfies speed and acceleration limits.
    Prepends ego origin (0,0) so the step from rest to waypoint_0 is checked.
    """
    pts  = np.array(traj, dtype=float)       # (6, 2)
    full = np.vstack([[0.0, 0.0], pts])       # (7, 2)

    for i in range(1, len(full)):
        dist = np.linalg.norm(full[i] - full[i-1])
        if dist > MAX_VEL * DT:
            return False
        if i >= 2:
            v_prev = (full[i-1] - full[i-2]) / DT
            v_curr = (full[i]   - full[i-1]) / DT
            if np.linalg.norm((v_curr - v_prev) / DT) > MAX_ACCEL:
                return False
    return True


def is_agent_collision_free(
    traj: List[Tuple[float, float]],
    track_bbox_tensor,
    safety_margin: float = 0.5,
) -> bool:
    """
    True if no waypoint intersects any tracked agent's bounding box.
    Uses Minkowski sum (agent box + ego footprint + safety margin).

    track_bbox_tensor: result_track['track_bbox_results'][0][0].tensor
    Shape (N, 9): [cx, cy, cz, w, l, h, yaw, vx, vy] in ego-frame metres.
    """
    if track_bbox_tensor is None or len(track_bbox_tensor) == 0:
        return True

    boxes = track_bbox_tensor.cpu().numpy()   # (N, 9)
    pts   = np.array(traj, dtype=float)       # (6, 2)

    for box in boxes:
        cx, cy, w, l, yaw = box[0], box[1], box[3], box[4], box[6]
        half_l = l / 2.0 + EGO_L / 2.0 + safety_margin
        half_w = w / 2.0 + EGO_W / 2.0 + safety_margin
        c, s   = np.cos(-yaw), np.sin(-yaw)
        dx     = pts[:, 0] - cx
        dy     = pts[:, 1] - cy
        lx     =  c * dx - s * dy
        ly     =  s * dx + c * dy
        if np.any((np.abs(lx) < half_l) & (np.abs(ly) < half_w)):
            return False
    return True


def is_ego_consistent(
    traj: List[Tuple[float, float]],
    sdc_box_tensor,
    tolerance: float = 1.5,
) -> bool:
    """
    True if the first waypoint is reachable from the ego's current velocity.

    sdc_box_tensor: result_track['sdc_boxes_3d'].tensor  shape (1, 9)
    Uses vx/vy (cols 7-8): current ego velocity in m/s ego-frame.
    """
    if sdc_box_tensor is None:
        return True
    box            = sdc_box_tensor.cpu().numpy()[0]
    vx, vy         = float(box[7]), float(box[8])
    expected_x     = vx * DT
    expected_y     = vy * DT
    actual_x, actual_y = traj[0]
    error = np.sqrt((actual_x - expected_x)**2 + (actual_y - expected_y)**2)
    return error < tolerance
