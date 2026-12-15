"""Fast OpenCV image preprocessing pipeline tuned for scanned Bengali books."""

from __future__ import annotations

import cv2
import numpy as np

from pdf_to_epub.config import ConversionOptions

MIN_DESKEW_ANGLE = 0.3
MAX_DESKEW_ANGLE = 15.0
MIN_FOREGROUND_PIXELS = 80
DESKEW_MAX_DIM = 800
GAUSSIAN_BLUR_KERNEL = (3, 3)
ADAPTIVE_BLOCK_SIZE = 35
ADAPTIVE_CONSTANT = 12
ILLUMINATION_DOWNSCALE = 4
ILLUMINATION_KERNEL_SIZE = 31
MAX_SPECKLE_AREA_PX = 4
BORDER_SPAN_RATIO = 0.25
RULE_LINE_SPAN_RATIO = 0.55
RULE_LINE_MAX_THICKNESS_PX = 14
EDGE_MARGIN_RATIO = 0.015


def preprocess_for_ocr(image: np.ndarray, options: ConversionOptions) -> np.ndarray:
    """Apply margin cropping, shadow normalization, denoising, deskewing, thresholding, and border cleanup."""
    working = crop_vertical_margins(
        image,
        top_percent=options.crop_top_percent,
        bottom_percent=options.crop_bottom_percent,
    )
    gray = to_grayscale(working)
    if options.remove_borders:
        gray = normalize_illumination(gray)
    if options.denoise:
        gray = denoise_image(gray)
    if options.deskew:
        gray = deskew_image(gray)

    is_binary = options.threshold_method != "none"
    result = apply_threshold(gray, options.threshold_method)
    if options.remove_borders:
        result = remove_dark_borders_and_lines(result, is_binary=is_binary)
        if is_binary:
            result = remove_small_speckles(result)
    return result


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a BGR/BGRA image to single-channel grayscale."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def crop_vertical_margins(
    image: np.ndarray, top_percent: float = 0.0, bottom_percent: float = 0.0
) -> np.ndarray:
    """Trim optional top and bottom header/footer bands from a page image."""
    height = image.shape[0]
    top_px = int(height * (top_percent / 100.0))
    bottom_px = int(height * (bottom_percent / 100.0))
    if top_px + bottom_px >= height - 10:
        return image
    end_y = height - bottom_px if bottom_px > 0 else height
    return image[top_px:end_y, :]


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Flatten uneven scan lighting and book-spine shadows while keeping text crisp."""
    height, width = gray.shape[:2]
    if height < 64 or width < 64:
        return gray

    small_w = max(16, width // ILLUMINATION_DOWNSCALE)
    small_h = max(16, height // ILLUMINATION_DOWNSCALE)
    downscaled = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (ILLUMINATION_KERNEL_SIZE, ILLUMINATION_KERNEL_SIZE)
    )
    background_small = cv2.morphologyEx(downscaled, cv2.MORPH_CLOSE, kernel)
    background_small = cv2.GaussianBlur(background_small, (15, 15), 0)
    background = cv2.resize(background_small, (width, height), interpolation=cv2.INTER_LINEAR)
    background = np.maximum(background, 1)
    return cv2.divide(gray, background, scale=255)


def denoise_image(gray: np.ndarray) -> np.ndarray:
    """Apply fast light Gaussian smoothing to suppress scan grain without breaking thin matras."""
    return cv2.GaussianBlur(gray, GAUSSIAN_BLUR_KERNEL, 0)


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate page skew angle in degrees on a downscaled copy for ~15x faster deskew."""
    height, width = gray.shape[:2]
    max_dim = max(height, width)
    if max_dim > DESKEW_MAX_DIM:
        scale = DESKEW_MAX_DIM / float(max_dim)
        sample = cv2.resize(
            gray,
            (max(32, int(width * scale)), max(32, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        sample = gray

    _, binary_inv = cv2.threshold(
        sample, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    coords = np.column_stack(np.where(binary_inv > 0))
    if len(coords) < MIN_FOREGROUND_PIXELS:
        return 0.0

    # cv2.minAreaRect expects (x, y) coordinates; normalize deviation to (-45, 45]
    points_xy = coords[:, ::-1].astype(np.float32)
    _, _, raw_angle = cv2.minAreaRect(points_xy)
    return float(((raw_angle + 45.0) % 90.0) - 45.0)


def deskew_image(gray: np.ndarray) -> np.ndarray:
    """Rotate a slightly skewed grayscale page back to horizontal alignment."""
    angle = estimate_skew_angle(gray)
    if abs(angle) < MIN_DESKEW_ANGLE or abs(angle) > MAX_DESKEW_ANGLE:
        return gray

    height, width = gray.shape[:2]
    center = (width / 2.0, height / 2.0)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(
        gray,
        rotation_matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def apply_threshold(gray: np.ndarray, method: str) -> np.ndarray:
    """Binarize a grayscale image with Otsu, adaptive Gaussian, or no thresholding."""
    if method == "none":
        return gray
    if method == "adaptive":
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            ADAPTIVE_BLOCK_SIZE,
            ADAPTIVE_CONSTANT,
        )
    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binarized


def remove_dark_borders_and_lines(
    image: np.ndarray, is_binary: bool = False
) -> np.ndarray:
    """Paint over black scan edges, spine shadows, and long rule lines in a single vectorized pass."""
    height, width = image.shape[:2]
    if is_binary:
        ink_mask = (image == 0).astype(np.uint8)
    else:
        _, binary_inv = cv2.threshold(
            image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        ink_mask = (binary_inv > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    if num_labels <= 1:
        return image

    margin_x = max(2, int(width * EDGE_MARGIN_RATIO))
    margin_y = max(2, int(height * EDGE_MARGIN_RATIO))

    lefts = stats[1:, cv2.CC_STAT_LEFT]
    tops = stats[1:, cv2.CC_STAT_TOP]
    widths = stats[1:, cv2.CC_STAT_WIDTH]
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    rights = lefts + widths
    bottoms = tops + heights

    touches_edge = (lefts <= 1) | (tops <= 1) | (rights >= width - 1) | (bottoms >= height - 1)
    is_edge_band = touches_edge & (
        (heights > height * BORDER_SPAN_RATIO)
        | (widths > width * BORDER_SPAN_RATIO)
        | (rights <= margin_x)
        | (lefts >= width - margin_x)
        | (bottoms <= margin_y)
        | (tops >= height - margin_y)
    )
    is_long_h_rule = (widths > width * RULE_LINE_SPAN_RATIO) & (heights <= RULE_LINE_MAX_THICKNESS_PX)
    is_long_v_rule = (heights > height * RULE_LINE_SPAN_RATIO) & (widths <= RULE_LINE_MAX_THICKNESS_PX)

    to_remove = is_edge_band | is_long_h_rule | is_long_v_rule
    if not np.any(to_remove):
        return image

    remove_lut = np.zeros(num_labels, dtype=bool)
    remove_lut[1:] = to_remove
    cleaned = image.copy()
    cleaned[remove_lut[labels]] = 255
    return cleaned


def remove_small_speckles(
    binary_image: np.ndarray, max_area: int = MAX_SPECKLE_AREA_PX
) -> np.ndarray:
    """Erase tiny 1-4px dust speckles in a single vectorized lookup."""
    ink_mask = (binary_image == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask, connectivity=8)
    if num_labels <= 1:
        return binary_image

    areas = stats[1:, cv2.CC_STAT_AREA]
    tiny_mask = (areas > 0) & (areas <= max_area)
    if not np.any(tiny_mask):
        return binary_image

    remove_lut = np.zeros(num_labels, dtype=bool)
    remove_lut[1:] = tiny_mask
    cleaned = binary_image.copy()
    cleaned[remove_lut[labels]] = 255
    return cleaned
