#!/usr/bin/env python3
"""Fixed-checkpoint label-assignment diagnostics for AI-TOD-v2."""

from __future__ import annotations
import argparse
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

def parse_args():
    """Parse paths and run identity without requiring GPU packages."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project", type=Path, default=Path("/kaggle/working/team-project"))
    parser.add_argument("--source-ref", default="origin/main")
    parser.add_argument("--source-dir", type=Path, default=Path("/kaggle/working/step7_sources"))
    parser.add_argument("--no-fetch", action="store_true", help="Use the existing local Git reference.")
    parser.add_argument("--dataset-root", type=Path, default=Path("/kaggle/input/datasets/amongus1504/tod-aitodv2-full"))
    parser.add_argument("--checkpoint", type=Path, help="Epoch-100 checkpoint; auto-detected on Kaggle if omitted.")
    parser.add_argument("--yolox-repo", type=Path, default=Path("/kaggle/working/huy-demo-YOLOX"))
    parser.add_argument("--data-dir", type=Path, default=Path("/kaggle/working/phuong_step7_data"))
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/phuong_step7"))
    parser.add_argument("--run-tag", default="script_run_01", help="Use a fresh tag when switching from the notebook.")
    parser.add_argument("--no-cache-predictions", action="store_true")
    args = parser.parse_args()
    if (not args.run_tag or args.run_tag in {".", ".."} or "/" in args.run_tag or ("\\" in args.run_tag)):
        parser.error("--run-tag must be a single directory name.")
    return args

if __name__ == "__main__":
    CLI_ARGS = parse_args()
import numpy as np
import pandas as pd

INPUT_HW = (800, 800)
STRIDES = (8, 16, 32)
SEED = 42
EXPECTED_IMAGES = 495
YOLOX_COMMIT = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
CFG = {
    "protocol_version": "phuong_step7_v1",
    "input_hw": list(INPUT_HW),
    "strides": list(STRIDES),
    "candidate_definition": "center_only",
    "center_radius": 1.5,
    "boundary": "strict",
    "center_r": 1.0,
    "center_distance": "chebyshev_divided_by_stride",
    "simota_topk": 10,
    "simota_iou_weight": 3.0,
    "simota_pool": "per_gt_hard_mask",
    "iou_log_eps": 1e-08,
    "prob_eps": 1e-07,
    "tal_topk": 10,
    "tal_alpha": 1.0,
    "tal_beta": 6.0,
    "tal_score": "sqrt(obj*cls_gt)",
    "conflict_scope": "initial_claimants_only",
    "refill_after_conflict": False,
    "candidate_tie": "global_index_ascending",
    "gt_tie": "ann_id_ascending",
    "size_bin_main": "size_bin_input",
    "q_assigned": "max_iou_empty_zero",
    "q_oracle": "max_iou_empty_zero",
    "tau1": 0.5,
    "tau2": 0.1,
    "tau1_grid": [0.3, 0.5, 0.7],
    "tau2_grid": [0.05, 0.1, 0.2],
    "threshold_comparison": ">=",
    "m_denominator": "all_retained_gt_in_bin",
    "bootstrap_repeats": 1000,
    "bootstrap_seed": 42,
    "confidence": 0.95
}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

ASSIGNERS = ("center", "simota_controlled", "tal")
MAIN_BINS = ("Very Tiny", "Tiny", "Small", "Medium")
BIN_NAMES = ("Below 2", *MAIN_BINS, "64+")

def size_bin(w, h):
    size = np.sqrt(np.asarray(w, dtype=np.float64) * np.asarray(h, dtype=np.float64))
    index = np.searchsorted([2, 8, 16, 32, 64], size, side="right")
    return np.asarray(BIN_NAMES)[index]

def cxcywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    return np.concatenate([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], axis=-1)

def make_grid():
    centers, strides = ([], [])
    for stride in STRIDES:
        yy, xx = np.meshgrid(np.arange(INPUT_HW[0] // stride), np.arange(INPUT_HW[1] // stride), indexing="ij")
        centers.append(np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], axis=1).astype(np.float32) * stride)
        strides.append(np.full(xx.size, stride, dtype=np.float32))
    return (np.concatenate(centers), np.concatenate(strides))

GRID, ANCHOR_STRIDES = make_grid()
assert len(GRID) == 13125

def pairwise_iou(gt_boxes, pred_boxes):
    gt_boxes = np.asarray(gt_boxes, np.float32)
    pred_boxes = np.asarray(pred_boxes, np.float32)
    lo = np.maximum(gt_boxes[:, None, :2], pred_boxes[None, :, :2])
    hi = np.minimum(gt_boxes[:, None, 2:], pred_boxes[None, :, 2:])
    intersection = np.maximum(hi - lo, 0).prod(axis=2)
    gt_area = np.maximum(gt_boxes[:, 2:] - gt_boxes[:, :2], 0).prod(axis=1)
    pred_area = np.maximum(pred_boxes[:, 2:] - pred_boxes[:, :2], 0).prod(axis=1)
    union = gt_area[:, None] + pred_area[None, :] - intersection
    iou = np.zeros_like(intersection)
    np.divide(intersection, union, out=iou, where=union > 0)
    assert np.isfinite(iou).all()
    return np.clip(iou, 0, 1)

def resolve_conflicts(initial, priority, ann_ids):
    """Resolve conflicts among initial claimants; lower priority wins."""
    final = initial.copy()
    ann_ids = np.asarray(ann_ids, dtype=np.int64)
    for candidate in np.flatnonzero(initial.sum(axis=0) > 1):
        claimants = np.flatnonzero(initial[:, candidate])
        order = np.lexsort((ann_ids[claimants], priority[claimants, candidate]))
        winner = claimants[order[0]]
        final[claimants, candidate] = False
        final[winner, candidate] = True
    assert (final.sum(axis=0) <= 1).all()
    return final

def run_assigner(name, mask, iou, cls_cost, tal_log, distance, ann_ids):
    initial = np.zeros_like(mask, dtype=bool)
    requested_k = np.zeros(len(mask), dtype=np.int64)
    cost = None
    if name == "simota_controlled":
        cost = cls_cost + np.float32(CFG["simota_iou_weight"]) * -np.log(iou + np.float32(CFG["iou_log_eps"]))
    for g in range(len(mask)):
        eligible = np.flatnonzero(mask[g])
        if len(eligible) == 0:
            continue
        if name == "center":
            selected = eligible[distance[g, eligible] < CFG["center_r"]]
            if len(selected) == 0:
                order = np.argsort(distance[g, eligible], kind="stable")
                selected = eligible[order[:1]]
            requested_k[g] = len(selected)
        elif name == "simota_controlled":
            top_n = min(CFG["simota_topk"], len(eligible))
            top_ious = np.sort(iou[g, eligible])[-top_n:]
            k = min(len(eligible), max(1, int(np.floor(top_ious.sum(dtype=np.float32)))))
            order = np.argsort(cost[g, eligible], kind="stable")
            selected = eligible[order[:k]]
            requested_k[g] = k
        elif name == "tal":
            valid = eligible[np.isfinite(tal_log[g, eligible])]
            k = min(CFG["tal_topk"], len(valid))
            order = np.argsort(-tal_log[g, valid], kind="stable")
            selected = valid[order[:k]]
            requested_k[g] = k
        else:
            raise ValueError(name)
        initial[g, selected] = True
    if name == "center":
        priority = distance
    elif name == "simota_controlled":
        priority = cost
    else:
        priority = -iou
    final = resolve_conflicts(initial, priority, ann_ids)
    assert not (final & ~mask).any()
    return (final, initial.sum(axis=1), requested_k)

POSITIVE_COLUMNS = ["image_id", "ann_id", "assigner", "candidate_index", "stride", "iou", "score_sqrt_obj_cls"]

def diagnose_one_image(prediction, gt, mask):
    prediction = np.asarray(prediction, np.float32)
    mask = np.asarray(mask, bool)
    assert prediction.shape == (13125, 13)
    assert mask.shape == (len(gt), 13125)
    assert np.isfinite(prediction).all()
    assert (prediction[:, 2:4] > 0).all()
    assert ((prediction[:, 4:] >= 0) & (prediction[:, 4:] <= 1)).all(), "Expected probabilities, not logits."
    if len(gt) == 0:
        return (pd.DataFrame(), pd.DataFrame(columns=POSITIVE_COLUMNS))
    prediction.setflags(write=False)
    mask.setflags(write=False)
    gt_boxes = gt[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    gt_centers = gt[["cx", "cy"]].to_numpy(np.float32)
    labels = gt.class_id.to_numpy(np.int64)
    pred_boxes = cxcywh_to_xyxy(prediction[:, :4])
    iou = pairwise_iou(gt_boxes, pred_boxes)
    distance = np.max(np.abs(GRID[None] - gt_centers[:, None]) / ANCHOR_STRIDES[None, :, None], axis=2)
    inside = (
        (GRID[None, :, 0] > gt_boxes[:, None, 0])
        & (GRID[None, :, 0] < gt_boxes[:, None, 2])
        & (GRID[None, :, 1] > gt_boxes[:, None, 1])
        & (GRID[None, :, 1] < gt_boxes[:, None, 3])
    )
    n_inside = inside.sum(axis=1)
    n_eligible = mask.sum(axis=1)
    q_oracle = np.where(mask, iou, 0).max(axis=1)
    score = np.sqrt(prediction[:, 4:5] * prediction[:, 5:])
    prob = np.clip(score, CFG["prob_eps"], 1 - CFG["prob_eps"])
    neg_cost = -np.log1p(-prob)
    pos_cost = -np.log(prob)
    cls_cost = neg_cost.sum(axis=1)[None, :] + (pos_cost - neg_cost).T[labels]
    score_gt = score[:, labels].T
    valid = (score_gt > 0) & (iou > 0)
    tal_log = np.full_like(iou, -np.inf)
    tal_log[valid] = CFG["tal_alpha"] * np.log(score_gt[valid]) + CFG["tal_beta"] * np.log(iou[valid])
    for array in [iou, distance, cls_cost, tal_log]:
        array.setflags(write=False)
    gt_results = []
    positive_results = []
    for name in ASSIGNERS:
        positive, n_before, requested_k = run_assigner(name, mask, iou, cls_cost, tal_log, distance, gt.ann_id.to_numpy())
        n_pos = positive.sum(axis=1)
        positive_iou = np.where(positive, iou, 0)
        q_assigned = positive_iou.max(axis=1)
        sum_pos_iou = positive_iou.sum(axis=1)
        mean_pos_iou = np.divide(sum_pos_iou, n_pos, out=np.full(len(gt), np.nan), where=n_pos > 0)
        assert (q_assigned <= q_oracle + 1e-06).all()
        zero_reason = np.where(
            n_pos > 0,
            "not_zero",
            np.where(
                n_eligible == 0,
                "no_candidate",
                np.where(n_before == 0, "no_positive_alignment", "lost_conflict")
            )
        )
        rows = gt.copy()
        values = {
            "assigner": name,
            "n_inside": n_inside,
            "n_eligible": n_eligible,
            "q_oracle": q_oracle,
            "n_selected_before_conflict": n_before,
            "requested_k": requested_k,
            "n_pos": n_pos,
            "zero_positive": n_pos == 0,
            "zero_positive_reason": zero_reason,
            "q_assigned": q_assigned,
            "dq": q_oracle - q_assigned,
            "sum_pos_iou": sum_pos_iou,
            "mean_pos_iou": mean_pos_iou
        }
        for key, value in values.items():
            rows[key] = value
        gt_results.append(rows)
        g_index, candidate_index = np.nonzero(positive)
        positive_results.append(
            pd.DataFrame(
                {
                    "image_id": gt.image_id.to_numpy()[g_index],
                    "ann_id": gt.ann_id.to_numpy()[g_index],
                    "assigner": name,
                    "candidate_index": candidate_index,
                    "stride": ANCHOR_STRIDES[candidate_index].astype(int),
                    "iou": iou[g_index, candidate_index],
                    "score_sqrt_obj_cls": score_gt[g_index, candidate_index]
                }
            )
        )
    return (
        pd.concat(gt_results, ignore_index=True),
        pd.concat(positive_results, ignore_index=True)[POSITIVE_COLUMNS]
    )

@dataclass(frozen=True)
class SourceFiles:
    commit: str
    diagnostic: Path
    setup: Path
    geometry_code: Path
    geometry_csv: Path
    geometry_manifest: Path

@dataclass
class DatasetBundle:
    dataset: Any
    image_meta: dict
    max_labels: int
    train_hash: str

def configure_runtime(args):
    """Validate the pinned YOLOX checkout and configure deterministic inference."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Enable a Kaggle GPU.")
    repo = args.yolox_repo.resolve()
    commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    assert commit == YOLOX_COMMIT and (not dirty), "YOLOX must be clean and pinned to the required commit."
    sys.path.insert(0, str(repo))

    import yolox
    assert (Path(yolox.__file__).resolve().is_relative_to(repo)), "YOLOX was imported from a different checkout."

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("GPU:", torch.cuda.get_device_name(0))


def prepare_sources(args):
    """Read and verify the exact Git snapshot used by the diagnostics."""
    assert (args.project / ".git").exists(), "Run the shared Git setup first."
    if not args.no_fetch:
        subprocess.run(["git", "-C", str(args.project), "fetch", "origin"], check=True)
    commit = subprocess.check_output(["git", "-C", str(args.project), "rev-parse", args.source_ref], text=True).strip()
    root = args.source_dir / commit
    relative_paths = [
        "outputs/aitodv2_setup/diagnostic_train_ids.json",
        "outputs/aitodv2_setup/setup_summary.json",
        "scripts/geometry.py",
        "outputs/aitodv2_geometry/geometry_per_gt_diagnostic.csv",
        "outputs/aitodv2_geometry/geometry_method.json"
    ]
    for relative in relative_paths:
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = subprocess.check_output(["git", "-C", str(args.project), "show", f"{commit}:{relative}"])
        if destination.exists():
            assert (destination.read_bytes() == expected), f"Source snapshot was modified: {destination}"
        else:
            destination.write_bytes(expected)
    sources = SourceFiles(commit, *(root / relative for relative in relative_paths))
    spec = importlib.util.spec_from_file_location("step7_geometry", sources.geometry_code)
    geometry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(geometry)
    assert geometry.CENTER_RADIUS == 1.5
    assert tuple(geometry.STANDARD_STRIDES) == STRIDES
    print("Source commit:", commit)
    return (sources, geometry)

def validate_inputs(args, sources, geometry):
    """Validate checkpoint metadata, diagnostic IDs, and Linh's geometry outputs."""
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        candidates = []
        for path in sorted(Path("/kaggle/input").rglob("epoch_100.pth")):
            config_path = path.parent / "config.json"
            if not config_path.is_file():
                continue
            config = json.loads(config_path.read_text())
            if (config.get("seed") == SEED and config.get("protocol_version") == "huy_simota_v3_coco_finetune"):
                candidates.append(path)
        assert (len(candidates) == 1), f"Found {len(candidates)} matching checkpoints. Supply --checkpoint explicitly:\n{candidates}"
        checkpoint_path = candidates[0]
    checkpoint_path = Path(checkpoint_path)
    baseline_config_path = checkpoint_path.parent / "config.json"
    assert checkpoint_path.is_file()
    assert baseline_config_path.is_file()
    baseline_cfg = json.loads(baseline_config_path.read_text())
    assert baseline_cfg["seed"] == SEED
    assert baseline_cfg["yolox_commit"] == YOLOX_COMMIT
    assert baseline_cfg["protocol_version"] == "huy_simota_v3_coco_finetune"
    diag = json.loads(sources.diagnostic.read_text())
    diag_ids = list(map(int, diag["image_ids"]))
    assert diag["split"] == "train"
    assert len(diag_ids) == len(set(diag_ids)) == EXPECTED_IMAGES
    diag_ids = sorted(diag_ids)
    linh_setup = json.loads(sources.setup.read_text())
    linh_method = json.loads(sources.geometry_manifest.read_text())
    assert linh_method["center_radius"] == 1.5
    assert linh_method["yolox_commit"] == YOLOX_COMMIT
    assert tuple(linh_method["input_hw"]) == INPUT_HW
    assert tuple(linh_method["strides_standard"]) == STRIDES
    assert linh_method["diagnostic_images"] == EXPECTED_IMAGES
    definition = linh_method["candidate_definition"].lower()
    assert ("center prior only" in definition and "strict" in definition), "Geometry manifest must specify strict center-only candidates."
    assert linh_setup["sha256"]["diagnostic_train_ids.json"] == sha256(sources.diagnostic)
    linh_gt = pd.read_csv(sources.geometry_csv, float_precision="round_trip")
    required_columns = [
        "image_id",
        "ann_id",
        "loader_row_index",
        "class_id",
        "cx",
        "cy",
        "w_input",
        "h_input",
        "x1",
        "y1",
        "x2",
        "y2",
        "eligible__Standard_8_16_32"
    ]
    assert set(required_columns).issubset(linh_gt.columns)
    for column in ["in_diagnostic", "retained_by_loader"]:
        if column in linh_gt:
            assert linh_gt[column].astype(str).str.lower().isin(["true", "1", "1.0"]).all(), column
    assert not linh_gt.duplicated(["image_id", "ann_id"]).any()
    assert set(linh_gt.image_id).issubset(diag_ids)
    expected_eligible64 = sum(
        (
            geometry.counts_for_boxes(linh_gt.x1, linh_gt.y1, linh_gt.x2, linh_gt.y2, stride)[
                "eligible"
            ]
            for stride in STRIDES
        )
    )
    np.testing.assert_array_equal(expected_eligible64, linh_gt["eligible__Standard_8_16_32"].to_numpy())
    print("Checkpoint:", checkpoint_path)
    print("Diagnostic images:", len(diag_ids))
    print("GT trong CSV Linh:", len(linh_gt))
    return (checkpoint_path, baseline_cfg, diag_ids, linh_setup, linh_gt)

def prepare_dataset(args, baseline_cfg, linh_setup, diag_ids):
    """Reproduce and hash-check cleaned annotations, then link diagnostic images."""
    from PIL import Image
    from yolox.data import COCODataset, TrainTransform

    dataset_root = args.dataset_root
    assert dataset_root.is_dir(), f"Dataset root does not exist: {dataset_root}"
    raw_train = dataset_root / "annotations/aitodv2_train.json"
    raw = json.loads(raw_train.read_text())
    expected_classes = {
        0: "airplane",
        1: "bridge",
        2: "storage-tank",
        3: "ship",
        4: "swimming-pool",
        5: "vehicle",
        6: "person",
        7: "wind-mill"
    }
    assert {int(category["id"]): category["name"] for category in raw["categories"]} == expected_classes
    image_meta = {image["id"]: image for image in raw["images"]}
    assert len(image_meta) == len(raw["images"])
    assert set(diag_ids).issubset(image_meta)
    assert len({a["id"] for a in raw["annotations"]}) == len(raw["annotations"])
    clean_annotations = []
    for annotation in raw["annotations"]:
        box = annotation.get("bbox")
        image = image_meta.get(annotation.get("image_id"))
        if image is None or annotation.get("category_id") not in expected_classes:
            continue
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or (
                not all((isinstance(value, (int, float)) and math.isfinite(value) for value in box))
            )
        ):
            continue
        x, y, w, h = map(float, box)
        if w <= 0 or h <= 0:
            continue
        W, H = (float(image["width"]), float(image["height"]))
        x1 = max(0.0, min(x, W))
        y1 = max(0.0, min(y, H))
        x2 = max(0.0, min(x + w, W))
        y2 = max(0.0, min(y + h, H))
        if x2 <= x1 or y2 <= y1:
            continue
        clean_annotations.append({**annotation, "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
    clean = {
        "images": [{**image, "file_name": Path(image["file_name"]).name} for image in raw["images"]],
        "annotations": clean_annotations,
        "categories": raw["categories"]
    }
    data_dir = args.data_dir
    (data_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (data_dir / "images").mkdir(parents=True, exist_ok=True)
    train_json = data_dir / "annotations/aitodv2_train.json"
    with train_json.open("w", encoding="utf-8") as f:
        json.dump(clean, f)
    train_hash = sha256(train_json)
    assert (train_hash == baseline_cfg["train_sha256"]), "Annotation hash differs from the baseline checkpoint. Do not bypass this check."
    assert (train_hash == linh_setup["sha256"]["aitodv2_train.json"]), "Annotation hash differs from the dataset setup."
    needed_names = {Path(image_meta[image_id]["file_name"]).name for image_id in diag_ids}
    image_files = {}
    for path in (dataset_root / "images").rglob("*"):
        if path.is_file() and path.name in needed_names:
            assert path.name not in image_files, f"Duplicate image basename: {path.name}"
            image_files[path.name] = path
    assert set(image_files) == needed_names, f"Missing images: {needed_names - set(image_files)}"
    for image_id in diag_ids:
        metadata = image_meta[image_id]
        name = Path(metadata["file_name"]).name
        source = image_files[name].resolve()
        destination = data_dir / "images" / name
        with Image.open(source) as image:
            assert image.size == (metadata["width"], metadata["height"]), image_id
        if destination.is_symlink():
            assert destination.resolve() == source
        elif destination.exists():
            raise RuntimeError(f"Refusing to overwrite an existing file: {destination}")
        else:
            destination.symlink_to(source)
    max_labels = int(baseline_cfg["max_labels"])
    assert max_labels >= max(Counter((a["image_id"] for a in clean_annotations)).values())
    dataset = COCODataset(
        data_dir=str(data_dir),
        json_file=train_json.name,
        name="images",
        img_size=INPUT_HW,
        preproc=TrainTransform(max_labels=max_labels, flip_prob=0.0, hsv_prob=0.0),
        cache=False
    )
    assert list(dataset.class_ids) == list(range(8))
    print("Annotation SHA256 verified.")
    print("Images linked:", len(image_files))
    print("max_labels:", max_labels)
    return DatasetBundle(dataset, image_meta, max_labels, train_hash)


def load_model(checkpoint_path, baseline_cfg):
    """Load the epoch-100 EMA weights for inference only."""
    import torch
    from yolox.exp import get_exp

    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert state["epoch"] == 100
    assert state.get("next_batch", 0) == 0
    assert state["config"] == baseline_cfg
    assert "ema" in state
    exp = get_exp(None, "yolox-s")
    exp.num_classes = 8
    exp.input_size = exp.test_size = INPUT_HW
    model = exp.get_model()
    model.load_state_dict(state["ema"], strict=True)
    model = model.cuda().float().eval()
    model.head.decode_in_inference = True
    del state
    return model


def prepare_output(args, sources, bundle, checkpoint_path, baseline_cfg, diag_ids):
    """Record input and code provenance; reject incompatible existing output."""
    import torch
    import cv2

    max_labels = bundle.max_labels
    train_hash = bundle.train_hash
    cache_predictions = not args.no_cache_predictions
    out = args.output_root / f"seed_{SEED}" / args.run_tag
    assignment_source = "\n\n".join(
        (
            inspect.getsource(function)
            for function in [
                size_bin,
                cxcywh_to_xyxy,
                make_grid,
                pairwise_iou,
                resolve_conflicts,
                run_assigner,
                diagnose_one_image,
            ]
        )
    )
    run_config = {
        "protocol": CFG,
        "seed": SEED,
        "diagnostic_image_ids": diag_ids,
        "source_commit": sources.commit,
        "yolox_commit": YOLOX_COMMIT,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_key": "ema",
        "checkpoint_sha256": sha256(checkpoint_path),
        "baseline_config": baseline_cfg,
        "train_sha256": train_hash,
        "diagnostic_sha256": sha256(sources.diagnostic),
        "geometry_sha256": sha256(sources.geometry_code),
        "geometry_csv_sha256": sha256(sources.geometry_csv),
        "geometry_manifest_sha256": sha256(sources.geometry_manifest),
        "runner_sha256": sha256(Path(__file__)),
        "assignment_code_sha256": hashlib.sha256(assignment_source.encode()).hexdigest(),
        "max_labels": max_labels,
        "coordinate_tolerance": 0.0001,
        "cache_predictions": cache_predictions,
        "runtime": {
            "python": sys.version,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "opencv": cv2.__version__,
            "gpu": torch.cuda.get_device_name(0)
        }
    }
    run_fingerprint = hashlib.sha256(
        json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    config_file = out / "step7_config.json"
    if config_file.is_file():
        previous = json.loads(config_file.read_text())
        assert (
            previous["fingerprint"] == run_fingerprint
        ), "Inputs, code, or configuration changed. Use a new --run-tag."
    else:
        assert not any(
            out.iterdir()
        ), "Output directory is not empty and has no matching manifest. Use a new --run-tag."
        write_json(config_file, {**run_config, "fingerprint": run_fingerprint})
    shards = out / "per_image"
    shards.mkdir(exist_ok=True)
    if cache_predictions:
        (out / "predictions").mkdir(exist_ok=True)
    (out / "assignment_code.py").write_text(assignment_source, encoding="utf-8")
    print("Output:", out)
    return (out, run_fingerprint)

def run_diagnostics(bundle, linh_gt, geometry, model, diag_ids, out, run_fingerprint, cache_predictions):
    """Check loader geometry, run a pilot and all images, then merge audited shards."""
    import torch
    from yolox.utils import xyxy2cxcywh

    dataset = bundle.dataset
    row_of_image = {int(image_id): index for index, image_id in enumerate(dataset.ids)}
    image_meta = bundle.image_meta
    max_labels = bundle.max_labels
    shards = out / "per_image"
    gt_columns = [
        "image_id",
        "ann_id",
        "loader_row_index",
        "class_id",
        "x_original",
        "y_original",
        "w_original",
        "h_original",
        "cx",
        "cy",
        "w_input",
        "h_input",
        "x1",
        "y1",
        "x2",
        "y2",
        "size_bin_input",
        "size_bin_original"
    ]
    linh_by_image = {
        int(image_id): group.sort_values("loader_row_index").reset_index(drop=True)
        for image_id, group in linh_gt.groupby("image_id")
    }

    def load_image_gt(image_id):
        dataset_index = row_of_image[int(image_id)]
        image, target, info, returned_id = dataset[dataset_index]
        assert int(np.asarray(returned_id).ravel()[0]) == image_id
        target = np.asarray(target, dtype=np.float32)
        target = target[(target[:, 3] > 0) & (target[:, 4] > 0)]
        raw_labels, _, resized_hw, _ = dataset.annotations[dataset_index]
        annotations = dataset.coco.loadAnns(
            dataset.coco.getAnnIds(imgIds=[image_id], iscrowd=False)
        )
        annotations = [annotation for annotation in annotations if "clean_bbox" in annotation]
        assert len(annotations) == len(raw_labels)
        ratio1 = min(
            INPUT_HW[0] / image_meta[image_id]["height"],
            INPUT_HW[1] / image_meta[image_id]["width"],
        )
        expected_raw = np.asarray(
            [
                [*annotation["clean_bbox"], dataset.class_ids.index(annotation["category_id"])]
                for annotation in annotations
            ],
            dtype=float,
        ).reshape(-1, 5)
        expected_raw[:, :4] *= ratio1
        np.testing.assert_allclose(expected_raw, raw_labels, rtol=0, atol=1e-09)
        boxes = xyxy2cxcywh(raw_labels[:, :4].copy())
        ratio2 = min(INPUT_HW[0] / resized_hw[0], INPUT_HW[1] / resized_hw[1])
        boxes *= ratio2
        keep = np.minimum(boxes[:, 2], boxes[:, 3]) > 1.0
        if len(keep) and (not keep.any()):
            keep[:] = True
        expected_target = np.column_stack([raw_labels[:, 4], boxes])[keep].astype(np.float32)
        assert len(expected_target) <= max_labels
        np.testing.assert_allclose(target, expected_target, rtol=0, atol=0.0001)
        retained_annotations = [annotation for annotation, retained in zip(annotations, keep) if retained]
        xyxy = cxcywh_to_xyxy(target[:, 1:5])
        rows = []
        for loader_index, (annotation, t, box) in enumerate(
            zip(retained_annotations, target, xyxy)
        ):
            x, y, w, h = annotation["bbox"]
            rows.append(
                {
                    "image_id": image_id,
                    "ann_id": int(annotation["id"]),
                    "loader_row_index": loader_index,
                    "class_id": int(t[0]),
                    "x_original": x,
                    "y_original": y,
                    "w_original": w,
                    "h_original": h,
                    "cx": float(t[1]),
                    "cy": float(t[2]),
                    "w_input": float(t[3]),
                    "h_input": float(t[4]),
                    "x1": float(box[0]),
                    "y1": float(box[1]),
                    "x2": float(box[2]),
                    "y2": float(box[3]),
                    "size_bin_input": str(size_bin(t[3], t[4])),
                    "size_bin_original": str(size_bin(w, h))
                }
            )
        gt = pd.DataFrame(rows, columns=gt_columns)
        reference = linh_by_image.get(image_id, pd.DataFrame(columns=linh_gt.columns))
        assert len(gt) == len(reference), f"image_id={image_id}: loader contains {len(gt)} GT; the reference CSV contains {len(reference)} GT."
        if len(gt):
            for column in ["ann_id", "loader_row_index", "class_id"]:
                np.testing.assert_array_equal(gt[column].to_numpy(), reference[column].to_numpy())
            coordinate_columns = ["cx", "cy", "w_input", "h_input"]
            np.testing.assert_allclose(
                gt[coordinate_columns].to_numpy(np.float32),
                reference[coordinate_columns].to_numpy(np.float32),
                rtol=0,
                atol=0.0001
            )
            mask = geometry.candidate_matrix(target[:, 1], target[:, 2], strides=STRIDES, dtype=np.float32)
            reference_mask = geometry.candidate_matrix(
                reference.cx.to_numpy(np.float32),
                reference.cy.to_numpy(np.float32),
                strides=STRIDES,
                dtype=np.float32,
            )
            np.testing.assert_array_equal(mask, reference_mask)
            radius = 1.5 * ANCHOR_STRIDES
            direct_mask = (
                (GRID[None, :, 0] > target[:, 1, None] - radius)
                & (GRID[None, :, 0] < target[:, 1, None] + radius)
                & (GRID[None, :, 1] > target[:, 2, None] - radius)
                & (GRID[None, :, 1] < target[:, 2, None] + radius)
            )
            np.testing.assert_array_equal(mask, direct_mask)
            differences = pd.DataFrame(
                {
                    "image_id": image_id,
                    "ann_id": gt.ann_id,
                    "n_eligible_csv": reference["eligible__Standard_8_16_32"].to_numpy(),
                    "n_eligible_loader": mask.sum(axis=1)
                }
            )
            differences = differences[differences.n_eligible_csv != differences.n_eligible_loader]
        else:
            mask = np.zeros((0, 13125), dtype=bool)
            differences = pd.DataFrame(columns=["image_id", "ann_id", "n_eligible_csv", "n_eligible_loader"])
        return (np.asarray(image, np.float32), gt, mask, differences)

    def process_image(image_id):
        folder = shards / str(image_id)
        marker = folder / "done.json"
        if marker.is_file():
            check = json.loads(marker.read_text())
            assert check["fingerprint"] == run_fingerprint
            for filename, expected_hash in check["files"].items():
                assert (sha256(folder / filename) == expected_hash), f"Invalid cached shard: {folder / filename}"
            return check
        folder.mkdir(exist_ok=True)
        image, gt, mask, differences = load_image_gt(image_id)
        cache = out / "predictions" / f"{image_id}.npz"
        if cache_predictions and cache.is_file():
            with np.load(cache, allow_pickle=False) as saved:
                assert str(saved["fingerprint"]) == run_fingerprint
                assert int(saved["image_id"]) == image_id
                prediction = saved["prediction"].copy()
            assert prediction.dtype == np.float32
        else:
            with torch.inference_mode():
                tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0).cuda().float()
                output = model(tensor)
                assert output.shape == (1, 13125, 13)
                prediction = output[0].float().cpu().numpy().copy()
            if cache_predictions:
                tmp = cache.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, prediction=prediction, image_id=image_id, fingerprint=run_fingerprint)
                tmp.replace(cache)
        prediction_hash = hashlib.sha256(prediction.tobytes()).hexdigest()
        mask_hash = hashlib.sha256(mask.tobytes()).hexdigest()
        per_gt, positives = diagnose_one_image(prediction, gt, mask)
        assert hashlib.sha256(prediction.tobytes()).hexdigest() == prediction_hash
        assert hashlib.sha256(mask.tobytes()).hexdigest() == mask_hash
        gt.to_parquet(folder / "gt.parquet", index=False)
        per_gt.to_parquet(folder / "per_gt.parquet", index=False)
        positives.to_parquet(folder / "positives.parquet", index=False)
        differences.to_csv(folder / "geometry_differences.csv", index=False)
        filenames = [
            "gt.parquet",
            "per_gt.parquet",
            "positives.parquet",
            "geometry_differences.csv"
        ]
        check = {
            "image_id": image_id,
            "n_gt": len(gt),
            "n_geometry_count_differences": len(differences),
            "fingerprint": run_fingerprint,
            "status": "PASS",
            "files": {name: sha256(folder / name) for name in filenames}
        }
        write_json(marker, check)
        return check

    pilot_ids = []
    if len(linh_gt):
        pilot_ids.append(int(linh_gt.groupby("image_id").size().idxmax()))
        if "size_bin" in linh_gt:
            for group in MAIN_BINS:
                ids = sorted(linh_gt.loc[linh_gt.size_bin == group, "image_id"].unique())
                if len(ids):
                    pilot_ids.append(int(ids[0]))
    pilot_ids = list(dict.fromkeys(pilot_ids + diag_ids))[:12]
    for image_id in pilot_ids:
        result = process_image(image_id)
        print("PILOT PASS:", image_id, "| GT:", result["n_gt"])
    started = time.monotonic()
    checks = []
    for index, image_id in enumerate(diag_ids, 1):
        checks.append(process_image(image_id))
        if index % 25 == 0 or index == len(diag_ids):
            minutes = (time.monotonic() - started) / 60
            print(f"{index}/{len(diag_ids)} images | {minutes:.1f} minutes")
    gt_tables = []
    result_tables = []
    positive_tables = []
    difference_tables = []
    for image_id in diag_ids:
        folder = shards / str(image_id)
        gt_tables.append(pd.read_parquet(folder / "gt.parquet"))
        result = pd.read_parquet(folder / "per_gt.parquet")
        if len(result):
            result_tables.append(result)
        positive_tables.append(pd.read_parquet(folder / "positives.parquet"))
        difference_tables.append(pd.read_csv(folder / "geometry_differences.csv"))
    assert result_tables, "No diagnostic ground truths were retained."
    gt_all = pd.concat(gt_tables, ignore_index=True)
    per_gt = pd.concat(result_tables, ignore_index=True)
    positives = pd.concat(positive_tables, ignore_index=True)
    geometry_differences = pd.concat(difference_tables, ignore_index=True)
    assert len(checks) == EXPECTED_IMAGES
    assert len(per_gt) == 3 * len(gt_all)
    assert not per_gt.duplicated(["image_id", "ann_id", "assigner"]).any()
    assert (per_gt.groupby(["image_id", "ann_id"]).assigner.nunique() == 3).all()
    for column in ["q_oracle", "n_eligible", "n_inside"]:
        assert (per_gt.groupby(["image_id", "ann_id"])[column].nunique() == 1).all(), column
    assert not positives.duplicated(["image_id", "assigner", "candidate_index"]).any()
    assert len(positives) == int(per_gt.n_pos.sum())
    assert (per_gt.q_assigned <= per_gt.q_oracle + 1e-06).all()
    assert (per_gt.n_pos <= per_gt.n_selected_before_conflict).all()
    gt_all.to_csv(out / "step7_gt.csv", index=False)
    per_gt.to_csv(out / "step7_per_gt.csv", index=False)
    positives.to_parquet(out / "step7_positives.parquet", index=False)
    geometry_differences.to_csv(out / "geometry_count_differences.csv", index=False)
    write_json(
        out / "step7_checks.json",
        {
            "status": "PASS",
            "fingerprint": run_fingerprint,
            "n_images": len(checks),
            "n_gt": len(gt_all),
            "n_per_gt_rows": len(per_gt),
            "n_positives": len(positives),
            "n_geometry_count_differences": len(geometry_differences),
            "per_image": checks,
        },
    )
    print(gt_all.groupby("size_bin_input").agg(n_gt=("ann_id", "size"), n_images=("image_id", "nunique")).to_string())
    print("Ground truths with different float64/float32 candidate counts:", len(geometry_differences))
    return (gt_all, per_gt, positives, geometry_differences)

def summarize_results(per_gt, diag_ids, out):
    """Compute GT-weighted statistics and paired image-bootstrap confidence intervals."""

    def safe_ratio(numerator, denominator):
        numerator = np.asarray(numerator, dtype=float)
        denominator = np.asarray(denominator, dtype=float)
        return np.divide(
            numerator,
            denominator,
            out=np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan),
            where=denominator > 0,
        )

    def confidence_interval(values):
        values = np.asarray(values)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return (np.nan, np.nan, 0)
        tail = (1 - CFG["confidence"]) / 2
        lower, upper = np.quantile(values, [tail, 1 - tail])
        return (float(lower), float(upper), len(values))

    rng = np.random.default_rng(CFG["bootstrap_seed"])
    bootstrap_weights = rng.multinomial(len(diag_ids), np.full(len(diag_ids), 1 / len(diag_ids)), size=CFG["bootstrap_repeats"])
    image_to_row = {image_id: index for index, image_id in enumerate(diag_ids)}
    summary_rows = []
    sensitivity_rows = []
    bootstrap_results = {}
    for size_group in MAIN_BINS:
        for assigner in ASSIGNERS:
            group = per_gt[(per_gt.size_bin_input == size_group) & (per_gt.assigner == assigner)].copy()
            image_indices = np.asarray([image_to_row[int(image_id)] for image_id in group.image_id], dtype=int)

            def aggregate_by_image(values):
                return np.bincount(image_indices, weights=np.asarray(values, dtype=float), minlength=len(diag_ids))

            ones = np.ones(len(group))
            image_gt_counts = aggregate_by_image(ones)
            bootstrap_gt_counts = bootstrap_weights @ image_gt_counts
            row = {
                "size_bin": size_group,
                "assigner": assigner,
                "n_gt": len(group),
                "n_images": group.image_id.nunique(),
                "n_images_sampled": len(diag_ids),
                "n_gt_oracle_good": int((group.q_oracle >= CFG["tau1"]).sum()),
                "n_gt_zero_pos": int((group.n_pos == 0).sum())
            }
            metrics = {
                "q_oracle_mean": (group.q_oracle, ones),
                "q_assigned_mean": (group.q_assigned, ones),
                "dq_mean": (group.dq, ones),
                "n_pos_mean": (group.n_pos, ones),
                "n_inside_mean": (group.n_inside, ones),
                "n_eligible_mean": (group.n_eligible, ones),
                "r_inside0": (group.n_inside == 0, ones),
                "r_eligible0": (group.n_eligible == 0, ones),
                "zero_positive_rate": (group.n_pos == 0, ones),
                "oracle_good_rate": (group.q_oracle >= CFG["tau1"], ones),
                "m_gap": ((group.q_oracle >= CFG["tau1"]) & (group.dq >= CFG["tau2"]), ones),
                "positive_iou_mean": (group.sum_pos_iou, group.n_pos)
            }
            for metric, (values, denominators) in metrics.items():
                numerator = aggregate_by_image(values)
                denominator = aggregate_by_image(denominators)
                point = float(safe_ratio(numerator.sum(), denominator.sum()))
                samples = safe_ratio(bootstrap_weights @ numerator, bootstrap_weights @ denominator)
                lower, upper, valid_count = confidence_interval(samples)
                row[metric] = point
                row[f"{metric}_ci_low"] = lower
                row[f"{metric}_ci_high"] = upper
                row[f"{metric}_valid_bootstrap"] = valid_count
                bootstrap_results[size_group, assigner, metric] = (point, samples)
            for column in ["q_oracle", "q_assigned", "dq"]:
                values = group[column].to_numpy(float)
                if len(values):
                    order = np.argsort(values, kind="stable")
                    sorted_values = values[order]
                    sorted_images = image_indices[order]
                    median_samples = []
                    for weights in bootstrap_weights:
                        cumulative = np.cumsum(weights[sorted_images])
                        total = cumulative[-1]
                        if total == 0:
                            median_samples.append(np.nan)
                            continue
                        left_rank = (total - 1) // 2
                        right_rank = total // 2
                        left = np.searchsorted(cumulative, left_rank, side="right")
                        right = np.searchsorted(cumulative, right_rank, side="right")
                        median_samples.append((sorted_values[left] + sorted_values[right]) / 2)
                    row[f"{column}_median"] = float(np.median(values))
                else:
                    median_samples = np.full(CFG["bootstrap_repeats"], np.nan)
                    row[f"{column}_median"] = np.nan
                lower, upper, valid_count = confidence_interval(median_samples)
                row[f"{column}_median_ci_low"] = lower
                row[f"{column}_median_ci_high"] = upper
                row[f"{column}_median_valid_bootstrap"] = valid_count
            summary_rows.append(row)
            for tau1, tau2 in itertools.product(CFG["tau1_grid"], CFG["tau2_grid"]):
                event = (group.q_oracle >= tau1) & (group.dq >= tau2)
                numerator = aggregate_by_image(event)
                samples = safe_ratio(bootstrap_weights @ numerator, bootstrap_gt_counts)
                lower, upper, valid_count = confidence_interval(samples)
                sensitivity_rows.append(
                    {
                        "size_bin": size_group,
                        "assigner": assigner,
                        "tau1": tau1,
                        "tau2": tau2,
                        "n_gt": len(group),
                        "n_event": int(event.sum()),
                        "m_gap": float(safe_ratio(numerator.sum(), image_gt_counts.sum())),
                        "ci_low": lower,
                        "ci_high": upper,
                        "valid_bootstrap": valid_count
                    }
                )
    pairwise_rows = []
    for size_group in MAIN_BINS:
        for a, b in itertools.combinations(ASSIGNERS, 2):
            for metric in ["dq_mean", "q_assigned_mean", "m_gap", "zero_positive_rate", "n_pos_mean"]:
                point_a, samples_a = bootstrap_results[size_group, a, metric]
                point_b, samples_b = bootstrap_results[size_group, b, metric]
                lower, upper, valid_count = confidence_interval(samples_a - samples_b)
                pairwise_rows.append(
                    {
                        "size_bin": size_group,
                        "assigner_a": a,
                        "assigner_b": b,
                        "metric": metric,
                        "difference_a_minus_b": point_a - point_b,
                        "ci_low": lower,
                        "ci_high": upper,
                        "valid_bootstrap": valid_count
                    }
                )
    summary = pd.DataFrame(summary_rows)
    pairwise = pd.DataFrame(pairwise_rows)
    sensitivity = pd.DataFrame(sensitivity_rows)
    summary.to_csv(out / "step7_summary.csv", index=False)
    pairwise.to_csv(out / "step7_pairwise.csv", index=False)
    sensitivity.to_csv(out / "step7_sensitivity.csv", index=False)
    print(
        summary[
            [
                "size_bin",
                "assigner",
                "n_gt",
                "q_oracle_mean",
                "q_assigned_mean",
                "dq_mean",
                "m_gap",
                "n_pos_mean",
                "zero_positive_rate"
            ]
        ].to_string()
    )
    return (summary, pairwise, sensitivity)

def save_figures_and_audit(out, per_gt, positives, summary, sensitivity, run_fingerprint):
    """Save three plots and verify that the exported diagnostic tables can be read."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    colors = {"center": "#7a7a7a", "simota_controlled": "#1768ac", "tal": "#db6b28"}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, size_group in zip(axes, MAIN_BINS):
        for assigner in ASSIGNERS:
            values = per_gt.loc[(per_gt.size_bin_input == size_group) & (per_gt.assigner == assigner), "dq"].to_numpy()
            if len(values):
                values = np.sort(values)
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=assigner, color=colors[assigner])
        ax.set(title=size_group, xlabel="Delta Q", xlim=(0, 1))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Empirical CDF")
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            axes[-1].legend(handles, labels, fontsize=8)
            break
    fig.tight_layout()
    fig.savefig(figures / "delta_q_ecdf.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, metric in zip(axes, ["q_assigned_mean", "zero_positive_rate", "n_pos_mean"]):
        for j, assigner in enumerate(ASSIGNERS):
            part = summary[summary.assigner == assigner].set_index("size_bin").reindex(MAIN_BINS)
            x = np.arange(4) + (j - 1) * 0.22
            ax.bar(x, part[metric], width=0.21, label=assigner, color=colors[assigner])
            ax.vlines(x, part[f"{metric}_ci_low"], part[f"{metric}_ci_high"], color="black", linewidth=1)
        ax.set_xticks(np.arange(4), MAIN_BINS, rotation=20)
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.2)
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "assignment_comparison.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(4, 3, figsize=(11, 12), constrained_layout=True)
    for i, size_group in enumerate(MAIN_BINS):
        for j, assigner in enumerate(ASSIGNERS):
            part = sensitivity[(sensitivity.size_bin == size_group) & (sensitivity.assigner == assigner)]
            matrix = part.pivot(index="tau1", columns="tau2", values="m_gap").reindex(index=CFG["tau1_grid"], columns=CFG["tau2_grid"])
            ax = axes[i, j]
            image = ax.imshow(matrix.to_numpy(), vmin=0, vmax=1, cmap="YlOrRd", aspect="auto")
            ax.set_xticks(range(3), CFG["tau2_grid"])
            ax.set_yticks(range(3), CFG["tau1_grid"])
            ax.set(title=f"{size_group} | {assigner}", xlabel="tau2", ylabel="tau1")
            for r in range(3):
                for c in range(3):
                    value = matrix.iloc[r, c]
                    label = "NA" if pd.isna(value) else f"{value:.1%}"
                    ax.text(c, r, label, ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="m_gap: fraction of all GT in bin")
    fig.savefig(figures / "sensitivity_heatmap.png", dpi=180)
    plt.close(fig)
    expected_files = [
        "step7_config.json",
        "step7_gt.csv",
        "step7_per_gt.csv",
        "step7_positives.parquet",
        "step7_summary.csv",
        "step7_pairwise.csv",
        "step7_sensitivity.csv",
        "step7_checks.json",
        "geometry_count_differences.csv",
        "assignment_code.py",
    ]
    assert len(pd.read_csv(out / "step7_per_gt.csv")) == len(per_gt)
    assert len(pd.read_parquet(out / "step7_positives.parquet")) == len(positives)
    audit = json.loads((out / "step7_checks.json").read_text())
    assert audit["status"] == "PASS"
    assert audit["n_images"] == EXPECTED_IMAGES
    write_json(
        out / "step7_outputs.json",
        {
            "fingerprint": run_fingerprint,
            "files": {filename: sha256(out / filename) for filename in expected_files},
            "figures": [str(path.relative_to(out)) for path in sorted(figures.glob("*.png"))],
        },
    )
    print("STEP 7 COMPLETE")
    print("Output:", out)
    for filename in expected_files:
        print(" -", filename)

def main(args):
    """Run the complete fixed-checkpoint diagnostic pipeline."""
    configure_runtime(args)
    sources, geometry = prepare_sources(args)
    checkpoint, baseline_cfg, diag_ids, linh_setup, linh_gt = validate_inputs(args, sources, geometry)
    bundle = prepare_dataset(args, baseline_cfg, linh_setup, diag_ids)
    model = load_model(checkpoint, baseline_cfg)
    out, fingerprint = prepare_output(args, sources, bundle, checkpoint, baseline_cfg, diag_ids)
    gt_all, per_gt, positives, geometry_differences = run_diagnostics(
        bundle, linh_gt, geometry, model, diag_ids, out, fingerprint, not args.no_cache_predictions
    )
    summary, pairwise, sensitivity = summarize_results(per_gt, diag_ids, out)
    save_figures_and_audit(out, per_gt, positives, summary, sensitivity, fingerprint)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not use python -O: validation assertions are required.")
    main(CLI_ARGS)