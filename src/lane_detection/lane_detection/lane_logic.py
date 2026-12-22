"""Modular yellow and orange color segmentation."""
import cv2
import numpy as np


def yellow_mask(hsv, lower=(20, 100, 120), upper=(35, 255, 255)):
    """Segment yellow pixels from an HSV image."""
    return cv2.inRange(hsv, lower, upper)


def orange_mask(hsv, lower=(5, 120, 120), upper=(19, 255, 255)):
    """Segment orange pixels from an HSV image."""
    return cv2.inRange(hsv, lower, upper)


def clean_mask(mask):
    """Remove small noise and fill small gaps."""
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    return mask


def process(
    bgr,
    yellow_lower=(20, 100, 120),
    yellow_upper=(35, 255, 255),
    orange_lower=(5, 120, 120),
    orange_upper=(19, 255, 255),
    roi_top=0.35
):
    """Return separate yellow/orange masks and their combined mask."""

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    yellow = yellow_mask(hsv, yellow_lower, yellow_upper)
    orange = orange_mask(hsv, orange_lower, orange_upper)

    # Remove sky and upper image region.
    cutoff = int(bgr.shape[0] * roi_top)
    yellow[:cutoff, :] = 0
    orange[:cutoff, :] = 0

    yellow = clean_mask(yellow)
    orange = clean_mask(orange)

    combined = cv2.bitwise_or(yellow, orange)

    return {
        "yellow_mask": yellow,
        "orange_mask": orange,
        "color_mask": combined,
    }


def draw_overlay(bgr, result):
    """Highlight yellow and orange detections on the original image."""

    overlay = bgr.copy()

    # Yellow detection: yellow highlight.
    overlay[result["yellow_mask"] > 0] = (0, 255, 255)

    # Orange detection: orange highlight.
    overlay[result["orange_mask"] > 0] = (0, 165, 255)

    return cv2.addWeighted(bgr, 0.45, overlay, 0.55, 0)
