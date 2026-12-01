def size_bin(w, h):
    size = np.sqrt(np.asarray(w, dtype=np.float64) * np.asarray(h, dtype=np.float64))
    index = np.searchsorted([2, 8, 16, 32, 64], size, side="right")
    return np.asarray(BIN_NAMES)[index]


def cxcywh_to_xyxy(boxes):
    boxes = np.asarray(boxes, dtype=np.float32)
    return np.concatenate([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], axis=-1)


def make_grid():
    centers, strides = [], []
    for stride in STRIDES:
        yy, xx = np.meshgrid(np.arange(INPUT_HW[0] // stride), np.arange(INPUT_HW[1] // stride), indexing="ij")
        centers.append(np.stack([xx.ravel() + 0.5, yy.ravel() + 0.5], axis=1).astype(np.float32) * stride)
        strides.append(np.full(xx.size, stride, dtype=np.float32))
    return np.concatenate(centers), np.concatenate(strides)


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
    """Priority nhỏ hơn thắng; chỉ xét GT đã chọn candidate đó."""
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
        cost = (cls_cost + np.float32(CFG["simota_iou_weight"]) * (-np.log(iou + np.float32(CFG["iou_log_eps"]))))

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
            # finite log-score tương ứng s > 0 và IoU > 0.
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
    return final, initial.sum(axis=1), requested_k


def diagnose_one_image(prediction, gt, mask):
    prediction = np.asarray(prediction, np.float32)
    mask = np.asarray(mask, bool)

    assert prediction.shape == (N_ANCHORS, 13)
    assert mask.shape == (len(gt), N_ANCHORS)
    assert np.isfinite(prediction).all()
    assert (prediction[:, 2:4] > 0).all()
    assert ((prediction[:, 4:] >= 0) & (prediction[:, 4:] <= 1)).all(), "Cần probabilities, không phải logits."

    if len(gt) == 0:
        return (pd.DataFrame(), pd.DataFrame(columns=POSITIVE_COLUMNS))

    # Ngăn sửa dữ liệu chung in-place.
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

    # [A,8]: score sqrt(obj * cls) cho tất cả class.
    score = np.sqrt(prediction[:, 4:5] * prediction[:, 5:])

    # BCE đầy đủ 8 classes với target one-hot.
    prob = np.clip(score, CFG["prob_eps"], 1 - CFG["prob_eps"])
    neg_cost = -np.log1p(-prob)
    pos_cost = -np.log(prob)

    cls_cost = (neg_cost.sum(axis=1)[None, :] + (pos_cost - neg_cost).T[labels])

    # [G,A]: score của đúng lớp GT.
    score_gt = score[:, labels].T
    valid = (score_gt > 0) & (iou > 0)

    tal_log = np.full_like(iou, -np.inf)
    tal_log[valid] = (CFG["tal_alpha"] * np.log(score_gt[valid]) + CFG["tal_beta"] * np.log(iou[valid]))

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

        assert (q_assigned <= q_oracle + 1e-6).all()

        zero_reason = np.where(n_pos > 0, "not_zero", np.where(n_eligible == 0, "no_candidate", np.where(n_before == 0, "no_positive_alignment", "lost_conflict")))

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
        positive_results.append(pd.DataFrame({
            "image_id": gt.image_id.to_numpy()[g_index],
            "ann_id": gt.ann_id.to_numpy()[g_index],
            "assigner": name,
            "candidate_index": candidate_index,
            "stride": ANCHOR_STRIDES[candidate_index].astype(int),
            "iou": iou[g_index, candidate_index],
            "score_sqrt_obj_cls": score_gt[g_index, candidate_index]
        }))

    return (pd.concat(gt_results, ignore_index=True), pd.concat(positive_results, ignore_index=True)[POSITIVE_COLUMNS])
