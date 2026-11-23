"""Các hàm hình học cho AI-TOD-v2 và YOLOX tại commit 6ddff48.

Module chỉ chứa các phép tính NumPy thuần; không đọc dữ liệu và không phụ
thuộc vào model.

Quy ước:
- Tất cả bounding box đầu vào ở hệ tọa độ ảnh model 800x800, sau resize
  letterbox căn góc trên-trái giống YOLOX.
- Tâm lưới tại ((x + 0.5) * stride, (y + 0.5) * stride).
- Với mỗi GT, eligible là các tâm lưới nằm nghiêm ngặt bên trong hình vuông
  center prior của GT, có bán kính 1.5 * stride.
- Đây là candidate theo từng GT, không phải global candidate pool của SimOTA
  và cũng không bảo đảm GT sẽ nhận positive sau matching.

Khi ghép nhiều feature levels, chỉ số được nối theo thứ tự strides truyền vào;
trong từng level, thứ tự là row-major, tương ứng thứ tự flatten của YOLOX head.
"""

import numpy as np

INPUT_HW = (800, 800)  # (chiều cao, chiều rộng)
CENTER_RADIUS = 1.5
STANDARD_STRIDES = (8, 16, 32)
FINE_STRIDES = (4, 8, 16, 32)


def letterbox_ratio(img_w, img_h, input_hw=INPUT_HW):
    """Tính tỷ lệ resize bảo toàn tỷ lệ khung hình theo cách YOLOX."""
    return np.minimum(
        input_hw[1] / np.asarray(img_w, dtype=np.float64),
        input_hw[0] / np.asarray(img_h, dtype=np.float64),
    )


def coco_to_input_xyxy(x, y, w, h, ratio):
    """Đổi COCO bbox dạng xywh sang xyxy trong hệ tọa độ input."""
    x, y, w, h, ratio = np.broadcast_arrays(
        *[
            np.asarray(value, dtype=np.float64)
            for value in (x, y, w, h, ratio)
        ]
    )
    return x * ratio, y * ratio, (x + w) * ratio, (y + h) * ratio


def _centers(stride, dimension):
    """Tạo tọa độ tâm lưới trên một chiều của feature map."""
    if dimension % stride != 0:
        raise ValueError(
            f"Kích thước input {dimension} không chia hết cho stride {stride}"
        )
    return (np.arange(dimension // stride, dtype=np.float64) + 0.5) * stride


def _axis_count(lo, hi, stride, dimension):
    """Đếm tâm lưới nằm nghiêm ngặt trong khoảng mở (lo, hi)."""
    centers = _centers(stride, dimension)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    left = np.searchsorted(centers, lo, side="right")
    right = np.searchsorted(centers, hi, side="left")
    return np.maximum(right - left, 0).astype(np.int64)


def counts_for_boxes(x1, y1, x2, y2, stride, input_hw=INPUT_HW):
    """Tính số tâm lưới trong GT và trong center prior 1.5*stride cho mỗi GT."""
    x1, y1, x2, y2 = np.broadcast_arrays(
        *[
            np.asarray(value, dtype=np.float64)
            for value in (x1, y1, x2, y2)
        ]
    )
    height, width = input_hw
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    radius = CENTER_RADIUS * stride

    inside = (
        _axis_count(x1, x2, stride, width)
        * _axis_count(y1, y2, stride, height)
    )
    eligible = (
        _axis_count(cx - radius, cx + radius, stride, width)
        * _axis_count(cy - radius, cy + radius, stride, height)
    )
    return {"inside": inside, "eligible": eligible}


def candidate_mask_for_gt(xyxy, strides=STANDARD_STRIDES, input_hw=INPUT_HW):
    """Tạo mask center-prior của một GT, flatten qua các FPN levels."""
    x1, y1, x2, y2 = map(float, xyxy)
    height, width = input_hw
    eps = 1e-3
    if not (
        -eps <= x1 < x2 <= width + eps
        and -eps <= y1 < y2 <= height + eps
    ):
        raise ValueError(f"Bounding box trong input-space không hợp lệ: {xyxy}")

    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    masks = []
    for stride in strides:
        xs = _centers(stride, width)
        ys = _centers(stride, height)
        radius = CENTER_RADIUS * stride
        mask_x = (xs > cx - radius) & (xs < cx + radius)
        mask_y = (ys > cy - radius) & (ys < cy + radius)
        masks.append((mask_y[:, None] & mask_x[None, :]).ravel())
    return np.concatenate(masks)


def candidate_indices_for_gt(xyxy, strides=STANDARD_STRIDES, input_hw=INPUT_HW):
    """Trả về index các vị trí thuộc center prior của một GT."""
    return np.flatnonzero(
        candidate_mask_for_gt(xyxy, strides, input_hw)
    ).astype(np.int32)


def num_anchors(strides=STANDARD_STRIDES, input_hw=INPUT_HW):
    """Tính tổng số vị trí feature trên các stride được chỉ định."""
    height, width = input_hw
    return sum(
        len(_centers(stride, height)) * len(_centers(stride, width))
        for stride in strides
    )

def candidate_matrix(cx, cy, strides=STANDARD_STRIDES, input_hw=INPUT_HW):
    """Ma trận bool [G, A]: hàng g là center prior của GT g, flatten qua các level.

    Cùng quy ước với candidate_mask_for_gt nhưng tính cho nhiều GT một lần.
    Với ảnh rất dày (G~1700) và lưới mịn, ma trận ~90 MB; chia nhỏ theo GT nếu cần.
    """
    cx = np.asarray(cx, dtype=np.float64).reshape(-1, 1)
    cy = np.asarray(cy, dtype=np.float64).reshape(-1, 1)
    height, width = input_hw
    parts = []
    for stride in strides:
        xs = _centers(stride, width)[None, :]
        ys = _centers(stride, height)[None, :]
        radius = CENTER_RADIUS * stride
        mask_x = (xs > cx - radius) & (xs < cx + radius)   # [G, W/stride]
        mask_y = (ys > cy - radius) & (ys < cy + radius)   # [G, H/stride]
        parts.append((mask_y[:, :, None] & mask_x[:, None, :]).reshape(len(cx), -1))
    return np.concatenate(parts, axis=1)