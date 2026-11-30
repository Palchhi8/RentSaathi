"""Image alignment and difference highlighting using OpenCV ORB and homography."""
import os
from typing import Optional, Tuple
import cv2
import numpy as np


def _save_side_by_side(img1: np.ndarray, img2: np.ndarray, out_path: str) -> None:
    """Save side-by-side comparison image."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    target_h = max(h1, h2)
    img1_resized = cv2.resize(img1, (int(w1 * target_h / h1), target_h))
    img2_resized = cv2.resize(img2, (int(w2 * target_h / h2), target_h))
    side_by_side = cv2.hconcat([img1_resized, img2_resized])

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, side_by_side)


def highlight_diff(
    before_path: str,
    after_path: str,
    out_path: str,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Align pickup (before) and return (after) photos using ORB + RANSAC homography.
    Takes absolute difference, blurs and thresholds, draws a box around the largest
    changed region on the return photo, saves it, and returns the bounding box (x, y, w, h).

    If fewer than 25 good matches, returns None and saves a side-by-side image instead.
    """
    img1 = cv2.imread(before_path)
    img2 = cv2.imread(after_path)

    if img1 is None or img2 is None:
        raise ValueError(f"Could not load images: before='{before_path}', after='{after_path}'")

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Detect features with ORB
    orb = cv2.ORB_create(nfeatures=2500)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 25 or len(kp2) < 25:
        _save_side_by_side(img1, img2, out_path)
        return None

    # Match descriptors using BFMatcher with k-NN
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good_matches = []
    for match in matches:
        if len(match) == 2:
            m, n = match
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

    # Rule: If fewer than 25 good matches, return None and save side-by-side
    if len(good_matches) < 25:
        _save_side_by_side(img1, img2, out_path)
        return None

    # Estimate Homography using RANSAC
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        _save_side_by_side(img1, img2, out_path)
        return None

    h2, w2 = img2.shape[:2]
    h1, w1 = img1.shape[:2]

    # Warp before image into after image perspective
    aligned_before = cv2.warpPerspective(img1, H, (w2, h2))

    # Create mask for valid warped area to avoid boundary artifacts
    ones_mask = np.ones((h1, w1), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(ones_mask, H, (w2, h2))
    kernel = np.ones((5, 5), np.uint8)
    valid_mask = cv2.erode(warped_mask, kernel, iterations=2)

    # Grayscale difference with illumination offset adjustment
    gray_aligned = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY)
    if np.any(valid_mask > 0):
        mean_aligned = float(np.mean(gray_aligned[valid_mask > 0]))
        mean_target = float(np.mean(gray2[valid_mask > 0]))
        luminance_offset = mean_target - mean_aligned
        gray_aligned = np.clip(gray_aligned.astype(np.float32) + luminance_offset, 0, 255).astype(np.uint8)

    diff = cv2.absdiff(gray_aligned, gray2)
    diff[valid_mask == 0] = 0

    # Blur and threshold
    blurred = cv2.GaussianBlur(diff, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 38, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    significant_contours = [c for c in contours if cv2.contourArea(c) >= 100]

    if not significant_contours:
        # No significant difference detected, save return photo
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        cv2.imwrite(out_path, img2)
        return None

    # Find largest changed region
    largest_contour = max(significant_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    box = (int(x), int(y), int(w), int(h))

    # Draw box on the return photo
    marked_img = img2.copy()
    cv2.rectangle(marked_img, (x, y), (x + w, y + h), (0, 0, 255), 3)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, marked_img)
    return box
