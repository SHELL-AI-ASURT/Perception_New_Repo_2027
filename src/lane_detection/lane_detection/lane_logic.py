"""Pure-Python lane logic (no ROS imports) so it can be tested offline."""
import cv2
import numpy as np


def white_mask(bgr, s_max=80, v_min=150, roi_top=0.35):
    """Threshold white pixels in HSV and drop the top part of the image (sky)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, v_min), (180, s_max, 255))
    mask[: int(bgr.shape[0] * roi_top), :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return mask


def extract_horizontal(mask, width_frac=0.25, min_pixels=300):
    """Pull out near-horizontal structures (start/end line) BEFORE splitting lanes,
    because the line crosses the borders and would merge them into one component."""
    w = mask.shape[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(w * width_frac)), 1))
    horiz = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if np.count_nonzero(horiz) < min_pixels:
        return np.zeros_like(mask), mask
    horiz = cv2.dilate(horiz, np.ones((5, 5), np.uint8))
    return horiz, cv2.bitwise_and(mask, cv2.bitwise_not(horiz))


def split_components(mask, min_area=150):
    """Split mask into left lane, right lane, and (legacy) wide-component masks.

    Left/right = components by centroid x vs image center.
    """
    h, w = mask.shape
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    left = np.zeros_like(mask)
    right = np.zeros_like(mask)
    line = np.zeros_like(mask)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        comp = labels == i
        if bw > 0.5 * w and bh < 0.15 * h:
            line[comp] = 255
        elif cents[i][0] < w / 2:
            left[comp] = 255
        else:
            right[comp] = 255
    return left, right, line


def fit_line(mask, deg=1, min_points=30, n_samples=20, y_top=None, y_bottom=None):
    """Fit x = f(y). deg=1 is safe to extrapolate toward the horizon."""
    ys, xs = np.nonzero(mask)
    if len(ys) < min_points:
        return None
    coeffs = np.polyfit(ys, xs, deg)
    y0 = ys.min() if y_top is None else y_top
    y1 = ys.max() if y_bottom is None else y_bottom
    y_samples = np.linspace(y0, y1, n_samples)
    return list(zip(np.polyval(coeffs, y_samples).tolist(), y_samples.tolist()))


def confidence(mask, pts):
    """Crude 0..1 score: mask pixels relative to the fitted vertical span."""
    if pts is None:
        return 0.0
    span = abs(pts[-1][1] - pts[0][1]) + 1
    return float(min(1.0, np.count_nonzero(mask) / (span * 4.0)))


def process(bgr, **kw):
    mask = white_mask(bgr, **kw)
    line, lanes = extract_horizontal(mask)
    left, right, _ = split_components(lanes)

    h = bgr.shape[0]

    lp = fit_line(
        left,
        deg=1,
        y_top=int(h * 0.28),
        y_bottom=h - 1
    )

    rp = fit_line(
        right,
        deg=1,
        y_top=int(h * 0.28),
        y_bottom=h - 1
    )

    return {
        "mask": mask,
        "left_mask": left,
        "right_mask": right,
        "line_mask": line,
        "left": lp,
        "right": rp,
        "left_conf": confidence(left, lp),
        "right_conf": confidence(right, rp),
        "start_end": bool(np.count_nonzero(line) > 0),
    }


def draw_overlay(bgr, res):
    out = bgr.copy()
    out[res["left_mask"] > 0] = (255, 0, 0)
    out[res["right_mask"] > 0] = (0, 0, 255)
    out[res["line_mask"] > 0] = (0, 255, 255)
    for pts, col in ((res["left"], (255, 128, 0)), (res["right"], (0, 128, 255))):
        if pts:
            cv2.polylines(out, [np.array(pts, np.int32)], False, col, 3)
    if res["start_end"]:
        cv2.putText(out, "START/END LINE", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 255), 2)
    return out
