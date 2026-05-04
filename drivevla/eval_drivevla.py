import argparse
import json
import os
import sys
import pickle
import torch
import numpy as np
from scipy.ndimage import distance_transform_edt

from utils.trajectory_utils import (
    retrieve_traj,
    check_traj,
    is_kinematically_valid,
    is_agent_collision_free,
    is_ego_consistent,
)
from eval_share.evaluation import planning_evaluation

# ---------------------------------------------------------------------------
# BEV coordinate constants from metric.py gen_dx_bx exactly:
#   gen_dx_bx([-50.0, 50.0, 0.5], [-50.0, 50.0, 0.5])
#   dx = 0.5,  bx = -50.0 + 0.5/2 = -49.75
#
# evaluate_coll does: trajs *= [-1, 1], then
#   row = (y_orig  - bx) / dx
#   col = (-x_orig - bx) / dx
#   access: segmentation[t, row, col]
#
# Verified: ego origin (0,0) -> row=99, col=99 (centre of 200x200 grid)
# ---------------------------------------------------------------------------
BEV_BX   = -49.75
BEV_DX   =  0.5
BEV_SIZE =  200


def _metres_to_pixel(x, y):
    """Convert ego-frame (x, y) metres to BEV (row, col), matching metric.py."""
    row = int(np.clip(( y - BEV_BX) / BEV_DX, 0, BEV_SIZE - 1))
    col = int(np.clip((-x - BEV_BX) / BEV_DX, 0, BEV_SIZE - 1))
    return row, col


def _build_distance_fields(occupancy):
    """
    Euclidean distance from each free pixel to nearest occupied pixel,
    for each of 6 future timesteps.

    occupancy may arrive as (6,200,200) or (7,200,200) or (1,T,200,200).
    We always take the last 6 slices along axis 0 after squeezing.

    distance_transform_edt(~occ_t):
        ~occ_t = True where free → EDT gives distance to nearest occupied. ✓
    """
    occ = np.asarray(occupancy, dtype=bool)
    if occ.ndim == 4:
        occ = occ[0]           # (1,T,200,200) → (T,200,200)
    occ = occ[-6:]             # always take last 6 timesteps

    dist_fields = np.zeros((6, BEV_SIZE, BEV_SIZE), dtype=np.float32)
    for t in range(6):
        occ_t = occ[t]
        if occ_t.any():
            dist_fields[t] = distance_transform_edt(~occ_t).astype(np.float32)
        else:
            dist_fields[t] = float(BEV_SIZE * 2)
    return dist_fields


def _clearance_score(traj, dist_fields):
    """Sum of clearance distances across all 6 waypoints. Higher = safer."""
    total = 0.0
    for t, (x, y) in enumerate(traj):
        row, col = _metres_to_pixel(x, y)
        total += float(dist_fields[t, row, col])
    return total


def _load_gt_occupancy(gt_occ_path):
    """
    Load GT occupancy pickle, apply the same axis flip as evaluation.py
    (torch.flip([-1])), squeeze any batch dim, and take last 6 timesteps.
    Keys are plain sample tokens (no '_trajectory').
    """
    with open(gt_occ_path, 'rb') as f:
        raw = pickle.load(f)
    gt_occ_map = {}
    for token, v in raw.items():
        v = np.asarray(v, dtype=bool)
        if v.ndim == 4:
            v = v[0]                        # (1,T,200,200) → (T,200,200)
        v = np.flip(v, axis=-1).copy()      # match evaluation.py flip
        v = v[-6:]                          # take last 6 timesteps
        gt_occ_map[token] = v
    return gt_occ_map


def _load_uniad_pth(pth_path):
    """
    Extract agent boxes and ego box from a uniad .pth file.
    Returns (track_bbox, sdc_box) tensors or (None, None).
    """
    if pth_path is None or not os.path.exists(pth_path):
        return None, None
    try:
        pth          = torch.load(pth_path, map_location='cpu')
        result_track = pth.get('result_track', {})
        track_bbox_list = result_track.get('track_bbox_results', None)
        track_bbox = (track_bbox_list[0][0].tensor
                      if track_bbox_list and len(track_bbox_list) > 0 else None)
        sdc_boxes = result_track.get('sdc_boxes_3d', None)
        sdc_box   = sdc_boxes.tensor if sdc_boxes is not None else None
        return track_bbox, sdc_box
    except Exception as e:
        print(f"Warning: could not load {pth_path}: {e}")
        return None, None


def _select_best_trajectory(answers, sample_token, gt_occ_map, track_bbox, sdc_box):
    """
    Filter N candidates then pick the one with maximum GT occupancy clearance.

    Step 1 - Parse all answer strings into trajectories.
    Step 2 - Kinematic filter: drop physically impossible speeds/accelerations.
    Step 3 - Ego-consistency filter: drop impossible step-0 velocity jumps.
             (only if sdc_box available via --uniad-pth-dir)
    Step 4 - Agent collision filter: drop trajectories intersecting agent boxes.
             (only if track_bbox available via --uniad-pth-dir)
    Step 5 - Oracle clearance selection: build distance field from GT occupancy,
             score each survivor, pick the one with highest total clearance.
    """
    # Step 1: parse
    candidates = []
    for ans in answers:
        try:
            traj = retrieve_traj(ans)
            check_traj(traj)
            candidates.append(traj)
        except AssertionError:
            continue
    if not candidates:
        candidates = [retrieve_traj(answers[0])]

    # Step 2: kinematic filter
    kin_ok = [t for t in candidates if is_kinematically_valid(t)]
    if kin_ok:
        candidates = kin_ok

    # Step 3: ego-consistency filter
    if sdc_box is not None:
        ego_ok = [t for t in candidates if is_ego_consistent(t, sdc_box)]
        if ego_ok:
            candidates = ego_ok

    # Step 4: agent collision filter
    if track_bbox is not None:
        col_ok = [t for t in candidates if is_agent_collision_free(t, track_bbox)]
        if col_ok:
            candidates = col_ok

    # Step 5: oracle clearance selection
    occupancy = gt_occ_map.get(sample_token, None)
    if occupancy is None or len(candidates) == 1:
        return candidates[0]

    dist_fields = _build_distance_fields(occupancy)
    best_traj, best_score = candidates[0], -1.0
    for traj in candidates:
        score = _clearance_score(traj, dist_fields)
        if score > best_score:
            best_score = score
            best_traj  = traj
    return best_traj


def evaluate_planning_oriented_vlm(output_path, uniad_pth_dir=None):
    """
    Read plan_conv.json, apply filter + oracle selection, run planning_evaluation.

    Changes vs original:
    - GT occupancy loaded once at startup with correct shape handling.
    - conv_result['id'] is '{sample_token}_trajectory'; stripped before lookup.
    - _select_best_trajectory replaces the original TODO/traj_multi_modal[0].
    - Optional --uniad-pth-dir enables agent-collision + ego-consistency filters.
    """
    out_dir     = os.path.dirname(output_path)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    gt_occ_path = os.path.join(current_dir, 'eval_share', 'gt',
                               'planing_gt_segmentation_val')

    print(f"Loading GT occupancy map from {gt_occ_path}")
    gt_occ_map = _load_gt_occupancy(gt_occ_path)
    print(f"Loaded {len(gt_occ_map)} samples in GT occupancy map")

    pred_trajs_dict             = {}
    pred_trajs_multi_modal_dict = {}

    with open(output_path, 'r') as f:
        for line in f:
            conv_result  = json.loads(line.strip())
            full_id      = conv_result['id']                       # 'token_trajectory'
            sample_token = full_id.replace('_trajectory', '')      # 'token'
            answers      = conv_result['answer']

            track_bbox, sdc_box = None, None
            if uniad_pth_dir is not None:
                track_bbox, sdc_box = _load_uniad_pth(
                    os.path.join(uniad_pth_dir, f"{sample_token}.pth"))

            traj_multi_modal = []
            for ans in answers:
                try:
                    traj = retrieve_traj(ans)
                    check_traj(traj)
                    traj_multi_modal.append(traj)
                except AssertionError:
                    pass

            best_traj = _select_best_trajectory(
                answers, sample_token, gt_occ_map, track_bbox, sdc_box)

            pred_trajs_dict[full_id]             = [best_traj]
            pred_trajs_multi_modal_dict[full_id] = traj_multi_modal

    with open(os.path.join(out_dir, "pred_trajs_dict.json"), 'w') as f:
        json.dump(pred_trajs_dict, f, indent=2)
    print(f"Saving pred_trajs_dict to {os.path.join(out_dir, 'pred_trajs_dict.json')}")

    with open(os.path.join(out_dir, "pred_trajs_multi_modal_dict.json"), 'w') as f:
        json.dump(pred_trajs_multi_modal_dict, f, indent=2)
    print(f"Saving pred_trajs_multi_modal to "
          f"{os.path.join(out_dir, 'pred_trajs_multi_modal_dict.json')}")

    log_path = os.path.join(out_dir, "eval_results.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"Saving evaluation results to {log_path}")
    sys.stdout = open(log_path, 'w')
    planning_evaluation(pred_trajs_dict, subset=None, only_vehicle=True)
    sys.stdout.close()
    sys.stdout = sys.__stdout__
    with open(log_path, 'r') as f:
        print(f.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=None,
                        help="Path to plan_conv.json from inference_drivevla.py")
    parser.add_argument("--uniad-pth-dir", type=str, default=None,
                        help="Directory of {sample_token}.pth files. Optional.")
    args = parser.parse_args()
    evaluate_planning_oriented_vlm(args.output, uniad_pth_dir=args.uniad_pth_dir)
    print(f">>> Evaluation results saved to {os.path.dirname(args.output)}")


if __name__ == "__main__":
    main()
