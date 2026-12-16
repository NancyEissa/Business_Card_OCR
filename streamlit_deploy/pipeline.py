"""Business card reader pipeline (generated from the notebook)."""
import os, re, json, copy, time, shutil, unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ["OMP_THREAD_LIMIT"] = "1"  # one thread per Tesseract process; we parallelise ourselves

import cv2
import numpy as np
import pytesseract
import requests
from openai import OpenAI

_WIN_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if not shutil.which("tesseract") and os.path.exists(_WIN_TESS):
    pytesseract.pytesseract.tesseract_cmd = _WIN_TESS

installed = set(pytesseract.get_languages(config=""))
WORKERS = max(1, os.cpu_count() or 2)
OR_KEY = os.environ.get("OPENROUTER_API_KEY")
HAS_LLM = bool(OR_KEY)
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OR_KEY) if HAS_LLM else None

LANG_CODES = {
    "English": "eng", "Portuguese": "por", "French": "fra", "German": "deu",
    "Spanish": "spa", "Italian": "ita", "Arabic": "ara", "Vietnamese": "vie",
    "Korean": "kor", "Bengali": "ben", "Malay": "msa", "Indonesian": "ind",
    "Turkish": "tur", "Czech": "ces",
}
LANG_GROUPS = [
    "eng+fra+deu+spa+ita+por",   # Western European
    "eng+tur+ces+ind+msa+vie",   # Turkish, Czech, Indonesian, Malay, Vietnamese
    "ara+eng+fra",               # Arabic (+ English / French)
    "kor+eng",                   # Korean
    "ben+eng",                   # Bengali
]
PREFERRED_MODELS = [
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "deepseek/deepseek-v4.1-flash:free",
    "nvidia/nemotron-3.5-lightning:free",
    "meta/muse-ember-1.1:free",
    "recursive/flint-v1.1:free",
    "qwen/qwen3-next-80b-a3b-instruct:free",
]
_FREE_CACHE = None
LAST_MODEL = None
FIELDS = ["name", "job_title", "company", "phones", "emails", "websites", "address"]
EXTRACT_PROMPT = """You read OCR text from a business card (may be Arabic, Korean, Bengali, Vietnamese or a Latin-script language, often bilingual; OCR may contain errors).
Return ONLY a JSON object with keys: name, job_title, company (strings or null) and phones, emails, websites (lists of strings), address (string or null).
Rules: copy values exactly as written, keep the original script, never invent or translate anything, use null / [] when absent.

OCR text:
{text}"""
_E = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_U = re.compile(r"(?:https?://|www\.)[^\s,;]+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|edu|io|co|info|biz|eg|br|de|fr|es|it|vn|kr|my|id|tr|cz|ma|ae|sa)(?:/\S*)?\b", re.I)
_P = re.compile(r"(?<![\w@])(?:\+|00)?\(?[\d٠-٩۰-۹০-৯][\d٠-٩۰-۹০-৯ \t().-]{6,18}[\d٠-٩۰-۹০-৯]")
EMAIL_RE = re.compile(r"^[\w.+-]+@[\w-]+(\.[\w-]+)+$")
URL_RE   = re.compile(r"^(https?://)?(www\.)?[\w-]+(\.[\w-]+)+(/\S*)?$", re.I)
ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹০১২৩৪৫৬৭৮৯", "0123456789" * 3)

def load_and_inspect_image(image_path):
    """Stage 1: Load JPG/JPEG/PNG safely, verify decoding, and report dimensions + quality."""
    ext = Path(image_path).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png"}:
        print(f"Warning: unexpected extension '{ext}' (expected JPG/JPEG/PNG).")
    img = cv2.imread(str(image_path))
    if img is None or img.size == 0:
        raise ValueError(f"Could not read image: {image_path}")
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    return img, {"path": str(image_path), "width": w, "height": h, "channels": c, "aspect_ratio": round(w / max(h, 1), 2)}

def assess_image_quality(img_bgr):
    """Measure objective image conditions (resolution, blur, brightness, contrast, noise,
    lighting unevenness, and dark-background polarity) before choosing preprocessing steps."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()

    # Normalize scale to ~1000px width so blur/noise thresholds stay consistent across resolutions
    norm_w = 1000
    if w != norm_w:
        scale = norm_w / float(w)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
        norm_gray = cv2.resize(gray, (norm_w, max(1, int(round(h * scale)))), interpolation=interp)
    else:
        norm_gray = gray

    brightness = float(norm_gray.mean())
    median_brightness = float(np.median(norm_gray))
    contrast_std = float(norm_gray.std())
    p5, p95 = np.percentile(norm_gray, [5, 95])
    dynamic_range = float(p95 - p5)

    # Local illumination unevenness across a 4x4 grid (detects shadows / flash glare)
    nh, nw = norm_gray.shape
    grid_means = []
    for r in range(4):
        for c_idx in range(4):
            patch = norm_gray[r * nh // 4:(r + 1) * nh // 4, c_idx * nw // 4:(c_idx + 1) * nw // 4]
            if patch.size:
                grid_means.append(float(np.median(patch)))
    lighting_unevenness = float(np.std(grid_means)) if grid_means else 0.0

    # Blur (Laplacian variance on normalized scale; lower = blurrier)
    blur_score = float(cv2.Laplacian(norm_gray, cv2.CV_64F).var())

    # Immerkaer noise estimate (higher = grainier)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    noise_level = float(
        np.abs(cv2.filter2D(norm_gray.astype(np.float32), -1, k)[1:-1, 1:-1]).sum()
        * np.sqrt(np.pi / 2) / (6 * max(1, (nw - 2) * (nh - 2)))
    )

    # Dark-background polarity check (e.g. white/gold text on black/navy card)
    bw = max(4, min(nh, nw) // 25)
    border = np.concatenate([
        norm_gray[:bw, :].ravel(), norm_gray[-bw:, :].ravel(),
        norm_gray[:, :bw].ravel(), norm_gray[:, -bw:].ravel(),
    ])
    border_median = float(np.median(border))
    is_dark_bg = (border_median < 115 and median_brightness < 125) or (median_brightness < 95)

    # Check if colored channels separate text better than standard grayscale
    color_contrast_gain = 1.0
    if img_bgr.ndim == 3:
        chan_ranges = [float(np.percentile(img_bgr[:, :, ch], 95) - np.percentile(img_bgr[:, :, ch], 5)) for ch in range(3)]
        best_chan_range = max(chan_ranges)
        gray_range = float(np.percentile(gray, 95) - np.percentile(gray, 5))
        color_contrast_gain = best_chan_range / max(gray_range, 1.0)

    return {
        "width": w,
        "height": h,
        "brightness": round(brightness, 1),
        "median_brightness": round(median_brightness, 1),
        "contrast_std": round(contrast_std, 1),
        "dynamic_range": round(dynamic_range, 1),
        "lighting_unevenness": round(lighting_unevenness, 1),
        "blur_score": round(blur_score, 1),
        "noise_level": round(noise_level, 2),
        "is_dark_bg": bool(is_dark_bg),
        "color_contrast_gain": round(color_contrast_gain, 2),
    }

def order_points(pts):
    """Order 4 corners clockwise starting at top-left. Sorting by angle around the centre
    never produces a mirrored result, even for cards rotated by 30-45 degrees."""
    pts = np.asarray(pts, dtype="float32")
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]   # clockwise (y points down)
    return np.roll(pts, -int(pts.sum(axis=1).argmin()), axis=0)

def polygon_to_quad(poly):
    """Estimate 4 corners from a mask polygon using its convex hull and an adaptive
    approxPolyDP sweep before falling back to a minimum-area bounding box."""
    poly = np.asarray(poly, dtype="float32").reshape(-1, 1, 2)
    hull = cv2.convexHull(poly)
    peri = cv2.arcLength(hull, True)
    for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4, 2))
    return order_points(cv2.boxPoints(cv2.minAreaRect(hull)))

def is_valid_card_quad(quad, img_shape):
    """Check whether a 4-point quad represents a plausible business card."""
    h, w = img_shape[:2]
    img_area = float(h * w)
    area = float(cv2.contourArea(quad.reshape(-1, 1, 2)))
    if area < 0.05 * img_area or area > 0.995 * img_area:
        return False
    tl, tr, br, bl = quad
    qw = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    qh = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    if min(qw, qh) < 60:
        return False
    ar = max(qw, qh) / max(min(qw, qh), 1.0)
    return 1.1 <= ar <= 2.7

def quad_already_flat(quad, img_shape, margin_ratio=0.025):
    """Check if the card already fills the image flatly so perspective warp can be skipped."""
    h, w = img_shape[:2]
    img_area = float(h * w)
    area = float(cv2.contourArea(quad.reshape(-1, 1, 2)))
    if area < 0.94 * img_area:
        return False
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    tol = margin_ratio * max(w, h)
    return bool(np.all(np.linalg.norm(quad - corners, axis=1) <= tol))

def fallback_contour_quad(img):
    """OpenCV edge/contour fallback when YOLO finds no mask."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            quad = order_points(approx.reshape(4, 2))
            if is_valid_card_quad(quad, img.shape):
                return quad
    return None

def four_point_transform(img, quad):
    tl, tr, br, bl = quad
    w = int(round(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))))
    h = int(round(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype="float32")
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (w, h))

def _orientation_probe_lang():
    """Pick a lightweight multi-script probe string from installed Tesseract languages."""
    parts = [l for l in ("eng", "ara", "kor", "ben") if l in installed]
    return "+".join(parts[:2]) if parts else "eng"

def fix_orientation(card, allow_mirror=False):
    """Check 0/90/180/270 degree rotations (and optionally mirror) and only rotate away from 0°
    if another orientation clearly improves readability or horizontal text-line structure."""
    h, w = card.shape[:2]
    small = cv2.resize(card, (800, max(1, int(h * 800 / w))), interpolation=cv2.INTER_AREA) if w > 800 else card
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    if float(np.median(gray)) < 115.0:
        gray = 255 - gray  # temporary polarity flip so dark cards can still be oriented by OCR
    probe_lang = _orientation_probe_lang()

    rots = [None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE]
    cands = []
    for mirror in ([False, True] if allow_mirror else [False]):
        g = cv2.flip(gray, 1) if mirror else gray
        for rot in rots:
            im = g if rot is None else cv2.rotate(g, rot)
            d = pytesseract.image_to_data(im, lang=probe_lang, config="--psm 6",
                                          output_type=pytesseract.Output.DICT)
            ocr_score = sum(float(c) for c, t in zip(d["conf"], d["text"])
                            if len(t.strip()) > 1 and float(c) > 55)
            # Projection fallback score: horizontal text lines maximize row-sum variance
            _, bw = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            proj_score = float(np.var(bw.sum(axis=1, dtype=np.float32)))
            cands.append((ocr_score, proj_score, mirror, rot))

    zero_ocr = cands[0][0]
    best_ocr, _, best_mirror, best_rot = max(cands, key=lambda c: (c[0], c[1]))

    if best_ocr > 0:
        # Check whether rotation actually improves over the upright 0° orientation
        if best_rot is None and not best_mirror:
            return card
        if zero_ocr > 0 and best_ocr < zero_ocr * 1.15:
            return card
        out = cv2.flip(card, 1) if best_mirror else card
        return out if best_rot is None else cv2.rotate(out, best_rot)

    # If OCR probe found 0 words (e.g. unusual script/dark card), check horizontal vs 90°-rotated projection
    horiz_var = cands[0][1]
    rot90_var = cands[1][1]
    if rot90_var > horiz_var * 1.6 and card.shape[0] > card.shape[1]:
        return cv2.rotate(card, cv2.ROTATE_90_CLOCKWISE)
    return card

def extract_card(img, res, allow_mirror=False, return_info=False):
    """Extract the card only when a valid boundary is detected and perspective warp is needed."""
    info = {"source": "full_image", "warped": False, "rotated": False}
    card = img

    quad = None
    if res.masks is not None and len(res.masks.xy) > 0:
        best = int(res.boxes.conf.argmax())
        cand_quad = polygon_to_quad(res.masks.xy[best])
        if is_valid_card_quad(cand_quad, img.shape):
            quad = cand_quad
            info["source"] = "yolo_mask"

    if quad is None:
        cand_quad = fallback_contour_quad(img)
        if cand_quad is not None:
            quad = cand_quad
            info["source"] = "contour_fallback"

    if quad is not None:
        if quad_already_flat(quad, img.shape):
            info["warped"] = False
        else:
            card = four_point_transform(img, quad)
            info["warped"] = True
    else:
        print("No reliable card boundary detected: using full image.")

    oriented = fix_orientation(card, allow_mirror)
    info["rotated"] = (oriented is not card)
    if return_info:
        return oriented, info
    return oriented

def to_ocr_input(img):
    """Tesseract (via PIL) expects RGB; OpenCV colour images are BGR."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img

def check_and_resize(img, min_width=1400, min_height=700, target_width=1600, max_width=3000):
    """Check image dimensions and resize only when too small or overly large."""
    h, w = img.shape[:2]
    if w < min_width or h < min_height:
        scale = min(3.0, max(target_width / float(w), 900.0 / float(h)))
        out = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_CUBIC)
        return out, f"upscale x{scale:.2f} ({w}x{h} -> {out.shape[1]}x{out.shape[0]})"
    if w > max_width:
        scale = 2400.0 / float(w)
        out = cv2.resize(img, (2400, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return out, f"downscale x{scale:.2f} ({w}x{h} -> {out.shape[1]}x{out.shape[0]})"
    return img, f"skip resize ({w}x{h} optimal)"

def estimate_skew(gray, max_angle=12.0, step=0.5):
    """Rotation that makes text lines most horizontal (projection profile).
    Returns 0.0 unless the gain over 0° is clear, so straight cards are never touched."""
    h, w = gray.shape
    small = cv2.resize(gray, (600, max(1, int(round(h * 600 / w)))), interpolation=cv2.INTER_AREA) if w > 600 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    hh, ww = bw.shape

    def score(a):
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), float(a), 1.0)
        r = cv2.warpAffine(bw, M, (ww, hh), flags=cv2.INTER_NEAREST)
        return float(np.var(r.sum(axis=1, dtype=np.float32)))

    angles = np.arange(-max_angle, max_angle + step, step)
    scores = [score(a) for a in angles]
    best = float(angles[int(np.argmax(scores))])
    zero_score = score(0.0)
    if abs(best) < 0.5 or max(scores) < zero_score * 1.08:
        return 0.0
    # Fine refinement around best angle
    fine = np.arange(best - step, best + step + 0.25, 0.25)
    fine_scores = [score(a) for a in fine]
    return float(fine[int(np.argmax(fine_scores))])

def rotate_image(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

def check_and_deskew(img):
    """Check text skew first; rotate only if clearly tilted."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    angle = estimate_skew(gray)
    if angle != 0.0:
        return rotate_image(img, angle), f"deskew {angle:+.2f} deg"
    return img, "skip deskew (straight)"

def select_grayscale_channel(img_bgr, quality):
    """Convert to grayscale; if colored text on colored background collapsed luminance
    contrast, pick the RGB channel with the widest dynamic range."""
    if img_bgr.ndim == 2:
        return img_bgr, "already grayscale"
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if quality["dynamic_range"] < 95 and quality["color_contrast_gain"] >= 1.35:
        ranges = [float(np.percentile(img_bgr[:, :, ch], 95) - np.percentile(img_bgr[:, :, ch], 5)) for ch in range(3)]
        best_ch = int(np.argmax(ranges))
        return img_bgr[:, :, best_ch].copy(), f"best color channel {['B','G','R'][best_ch]} (gain x{quality['color_contrast_gain']})"
    return gray, "standard grayscale"

def check_and_denoise(gray, noise_level):
    """Check noise level first; skip if clean, use bilateral for mild noise, NLM for heavy grain."""
    if noise_level <= 1.5:
        return gray, f"skip denoise (clean, noise={noise_level:.2f})"
    if noise_level <= 4.0:
        sigma_c = int(min(90, 25 + noise_level * 12))
        out = cv2.bilateralFilter(gray, 7, sigma_c, 50)
        return out, f"bilateral filter (sigma={sigma_c}, noise={noise_level:.2f})"
    h_val = round(min(16.0, 4.0 + noise_level * 1.1), 1)
    out = cv2.fastNlMeansDenoising(gray, None, h=h_val, templateWindowSize=7, searchWindowSize=21)
    return out, f"fastNlMeans (h={h_val}, noise={noise_level:.2f})"

def check_and_sharpen(gray, blur_score, noise_level):
    """Check Laplacian blur score first; apply unsharp mask only if soft."""
    if blur_score >= 130.0:
        return gray, f"skip sharpen (sharp, blur={blur_score:.1f})"
    alpha = min(1.0, 0.35 + (130.0 - blur_score) / 160.0)
    if noise_level > 3.5:
        alpha = min(alpha, 0.45)  # avoid amplifying residual grain
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.4)
    out = cv2.addWeighted(gray, 1.0 + alpha, blurred, -alpha, 0)
    return out, f"unsharp mask (alpha={alpha:.2f}, blur={blur_score:.1f})"

def check_and_clahe(gray, quality):
    """Check contrast, brightness, and lighting unevenness; apply CLAHE only if needed."""
    needs = (
        quality["contrast_std"] < 48.0
        or quality["dynamic_range"] < 130.0
        or quality["brightness"] < 85.0
        or quality["brightness"] > 210.0
        or quality["lighting_unevenness"] > 20.0
    )
    if not needs:
        return gray, f"skip CLAHE (std={quality['contrast_std']}, uneven={quality['lighting_unevenness']})"
    severity = 0.0
    if quality["contrast_std"] < 48.0:
        severity += (48.0 - quality["contrast_std"]) / 24.0
    if quality["lighting_unevenness"] > 20.0:
        severity += (quality["lighting_unevenness"] - 20.0) / 25.0
    if quality["brightness"] < 85.0 or quality["brightness"] > 210.0:
        severity += 0.6
    clip = round(min(3.2, max(1.5, 1.5 + severity * 0.7)), 2)
    h, w = gray.shape[:2]
    tiles = (8, 6) if w >= h else (6, 8)
    out = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(gray)
    return out, f"CLAHE (clip={clip}, tiles={tiles})"

def check_and_threshold(gray, quality):
    """Select Otsu (uniform lighting) vs Adaptive Gaussian (uneven shadows) dynamically,
    and normalize polarity so text is dark on a light background."""
    h, w = gray.shape[:2]
    if quality["lighting_unevenness"] > 20.0:
        block = max(21, min(61, (min(h, w) // 24) | 1))
        c_val = max(8, min(18, int(round(quality["contrast_std"] * 0.25))))
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block, c_val)
        method = f"adaptive threshold (block={block}, C={c_val}, uneven={quality['lighting_unevenness']})"
    else:
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        method = f"otsu threshold (even lighting={quality['lighting_unevenness']})"

    # Ensure dark text on white background
    border = np.concatenate([bw[0, :], bw[-1, :], bw[:, 0], bw[:, -1]])
    if float(np.mean(border)) < 127.0 or float(np.mean(bw)) < 127.0:
        bw = cv2.bitwise_not(bw)
        method += "+invert"
    return bw, method

def check_and_morphology(bw):
    """Inspect connected components on binary image first; apply opening only for speckles
    or closing only for broken/fragmented strokes, otherwise skip."""
    inv = 255 - bw  # foreground text as white
    fg_ratio = float(np.mean(inv > 0))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 1:
        return bw, "skip morphology (no components)"
    areas = stats[1:, cv2.CC_STAT_AREA]
    speckle_ratio = float(np.mean(areas <= 4))
    median_area = float(np.median(areas))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    if speckle_ratio > 0.30 and fg_ratio > 0.025:
        cleaned = cv2.morphologyEx(inv, cv2.MORPH_OPEN, kernel)
        return 255 - cleaned, f"morph open (speckle_ratio={speckle_ratio:.2f})"
    if fg_ratio < 0.045 and median_area < 28:
        cleaned = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
        return 255 - cleaned, f"morph close (thin strokes, fg={fg_ratio:.3f})"
    return bw, f"skip morphology (clean strokes, speckle={speckle_ratio:.2f})"

def probe_words(img):
    """Script-aware legibility probe: checks English first, then other installed scripts
    (Arabic, Korean, Bengali) if English yields few words."""
    ocr_in = to_ocr_input(_shrink(img))
    probe_langs = ["eng"]
    for extra in ("ara", "kor", "ben"):
        if extra in installed:
            probe_langs.append(extra)
    best_count = 0
    for lang in probe_langs:
        if lang not in installed:
            continue
        d = pytesseract.image_to_data(ocr_in, lang=lang, config="--psm 6",
                                      output_type=pytesseract.Output.DICT)
        cnt = sum(1 for t, c in zip(d["text"], d["conf"]) if len(t.strip()) > 1 and float(c) > 55)
        if cnt > best_count:
            best_count = cnt
        if best_count >= 10:
            break
    return best_count

def preprocess(card_bgr, return_info=False, min_words=10):
    """Dynamic, check-before-doing preprocessing tailored to any business card condition.
    Measures image quality first, gates and adapts every operation, and stops early when the
    card is already cleanly readable."""
    steps, skipped, scores = [], [], {}

    # 1. Conditional resize
    img, msg = check_and_resize(card_bgr)
    (skipped if msg.startswith("skip") else steps).append(msg)

    # 2. Conditional deskew
    img, msg = check_and_deskew(img)
    (skipped if msg.startswith("skip") else steps).append(msg)

    # 3. Measure quality on working image
    quality = assess_image_quality(img)

    # Probe raw/resized/deskewed color image first: if already crisp & cleanly readable, don't hurt it
    candidates = {"original": img}
    scores["original"] = probe_words(img)

    clean_conditions = (
        not quality["is_dark_bg"]
        and quality["contrast_std"] >= 48.0
        and quality["lighting_unevenness"] <= 20.0
        and quality["blur_score"] >= 130.0
        and quality["noise_level"] <= 1.5
    )

    if scores["original"] >= min_words and clean_conditions:
        skipped.append("skip enhancement & thresholding (original already clean and readable)")
        if return_info:
            return img, img, {"quality": quality, "steps": steps, "skipped": skipped, "probe_words": scores, "used": ("original", "original")}
        return img, img

    # 4. Grayscale / best color channel + dark-background polarity check
    gray, msg = select_grayscale_channel(img, quality)
    (skipped if msg.startswith("standard") or msg.startswith("already") else steps).append(msg)

    if quality["is_dark_bg"]:
        gray = 255 - gray
        steps.append(f"invert dark background (median={quality['median_brightness']})")
    else:
        skipped.append("skip polarity invert (light background)")

    # 5. Conditional denoise
    enhanced, msg = check_and_denoise(gray, quality["noise_level"])
    (skipped if msg.startswith("skip") else steps).append(msg)

    # 6. Conditional sharpen
    enhanced, msg = check_and_sharpen(enhanced, quality["blur_score"], quality["noise_level"])
    (skipped if msg.startswith("skip") else steps).append(msg)

    # 7. Conditional CLAHE (re-assess on working gray in case polarity/channel changed)
    work_q = dict(quality)
    work_q["brightness"] = float(enhanced.mean())
    work_q["contrast_std"] = float(enhanced.std())
    p5, p95 = np.percentile(enhanced, [5, 95])
    work_q["dynamic_range"] = float(p95 - p5)
    enhanced, msg = check_and_clahe(enhanced, work_q)
    (skipped if msg.startswith("skip") else steps).append(msg)

    candidates["enhanced"] = enhanced
    scores["enhanced"] = probe_words(enhanced)

    # 8. Conditional thresholding + morphology (only if needed by lighting/contrast or low probe score)
    needs_binary = (
        max(scores.values()) < min_words
        or quality["lighting_unevenness"] > 20.0
        or quality["contrast_std"] < 45.0
        or quality["is_dark_bg"]
    )
    if needs_binary:
        bw, msg = check_and_threshold(enhanced, work_q)
        steps.append(msg)
        bw, morph_msg = check_and_morphology(bw)
        (skipped if morph_msg.startswith("skip") else steps).append(morph_msg)
        candidates["binary"] = bw
        scores["binary"] = probe_words(bw)
    else:
        skipped.append("skip thresholding & morphology (grayscale/color already clean)")

    # Pick top 2 distinct views by probe score (or keep enhanced + binary/original if probe inconclusive)
    order = sorted(scores, key=lambda k: -scores[k])
    primary_key = order[0]
    if scores[primary_key] >= min_words and primary_key != "binary":
        secondary_key = primary_key
    else:
        secondary_key = order[1] if len(order) > 1 else primary_key

    info = {
        "quality": quality,
        "steps": steps,
        "skipped": skipped,
        "probe_words": scores,
        "used": (primary_key, secondary_key),
    }
    if return_info:
        return candidates[primary_key], candidates[secondary_key], info
    return candidates[primary_key], candidates[secondary_key]

def ocr_with_conf(img, lang, psm=6):
    d = pytesseract.image_to_data(to_ocr_input(img), lang=lang, config=f"--oem 3 --psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    confs = [float(c) for c, t in zip(d["conf"], d["text"]) if t.strip() and float(c) >= 0]
    return (sum(confs) / len(confs) if confs else 0.0), len(confs)

def _shrink(img, width=1000):
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)

def _score(conf, n):
    return conf * min(n, 20) / 20

def best_ocr(primary_img, secondary_img, psm=6):
    """Fast version: screen language groups on a small image, then run full size on the winner only."""
    groups = [g for g in LANG_GROUPS if all(l in installed for l in g.split("+"))]
    if not groups:
        raise RuntimeError("No language group is fully installed.")

    small = _shrink(primary_img)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        screen = list(ex.map(lambda g: _score(*ocr_with_conf(small, g, psm)), groups))
    ranked = sorted(zip(screen, groups), reverse=True)
    top = [g for s, g in ranked[:2] if s >= ranked[0][0] * 0.9]

    views = [("primary", primary_img)]
    if secondary_img is not primary_img:
        views.append(("secondary", secondary_img))

    def run(job):
        lang, (name, im), p = job
        conf, n = ocr_with_conf(im, lang, p)
        return (_score(conf, n), conf, n, p, lang, name, im)

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        cands = list(ex.map(run, [(g, v, psm) for g in top for v in views]))
        best = max(cands, key=lambda c: c[0])
        # Weak result only: try other layouts, on the winning language and view
        if best[1] < 70.0 or best[2] < 6:
            alts = ex.map(run, [(best[4], (best[5], best[6]), p) for p in (11, 4)])
            best = max([best, *alts], key=lambda c: c[0])

    _, conf, n, p, lang, name, im = best
    text = pytesseract.image_to_string(to_ocr_input(im), lang=lang, config=f"--oem 3 --psm {p}")
    return text, {"lang": lang, "image": name, "psm": p, "words": n, "mean_conf": round(conf, 1)}

def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", line).strip()
        # drop lines with no letters or digits in any script
        if line and any(ch.isalnum() for ch in line) and len(line) > 1:
            lines.append(line)
    return "\n".join(lines)

def get_free_models(refresh=False, max_models=8):
    global _FREE_CACHE
    if _FREE_CACHE and not refresh:
        return _FREE_CACHE
    live = []
    try:
        data = requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]
        for m in data:
            mid, pr = m["id"], m.get("pricing", {})
            is_free = mid.endswith(":free") or (str(pr.get("prompt")) == "0" and str(pr.get("completion")) == "0")
            if is_free and not any(x in mid for x in ("embed", "whisper", "tts", "image", "music", "lyria")):
                live.append(mid)
    except Exception as e:
        print("Could not read the live model list:", str(e)[:200])
    ordered = [m for m in PREFERRED_MODELS if m in live] + [m for m in live if m not in PREFERRED_MODELS]
    ordered = (ordered or list(PREFERRED_MODELS))[:max_models]
    if "openrouter/free" not in ordered:
        ordered.append("openrouter/free")              # last resort: OpenRouter picks any free model
    _FREE_CACHE = ordered
    return ordered

def llm_json(prompt, max_tokens=3000):
    """Try the free models one by one (retry once on 429); return the first valid JSON object."""
    global LAST_MODEL
    errors = []
    for model in get_free_models():
        for attempt in range(2):
            try:
                r = client.chat.completions.create(
                    model=model, temperature=0, max_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}])
                out = r.choices[0].message.content or ""
                m = re.search(r"\{.*\}", out, re.S)    # models may wrap the JSON in text or ``` fences
                if not m:
                    raise ValueError(f"no JSON in answer (finish_reason={r.choices[0].finish_reason}): {out[:100]!r}")
                data = json.loads(m.group(0))
                if not isinstance(data, dict) or not ({"emails", "phones"} & set(data)):
                    raise ValueError(f"JSON without the expected keys: {str(data)[:100]}")
                LAST_MODEL = model
                return data
            except Exception as e:
                msg = str(e)
                if "429" in msg and attempt == 0:      # temporary rate limit: wait and retry once
                    time.sleep(4); continue
                errors.append(f"{model}: {msg[:300]}")
                break                                  # next model
    raise RuntimeError("All free models failed:\n" + "\n".join(errors))

def extract_info_rules(text):
    """Offline fallback: only fields that regex can find reliably."""
    emails = list(dict.fromkeys(_E.findall(text)))
    no_mail = _E.sub(" ", text)
    sites = [u.rstrip(".,)") for u in _U.findall(no_mail)]
    phones = [m.strip() for m in _P.findall(no_mail)]
    return {"name": None, "job_title": None, "company": None,
            "phones": list(dict.fromkeys(phones)), "emails": emails,
            "websites": list(dict.fromkeys(sites)), "address": None}

def extract_info(text):
    if HAS_LLM:
        try:
            return llm_json(EXTRACT_PROMPT.format(text=text))
        except Exception as e:
            print("LLM failed, using regex fallback:\n", str(e)[:1500])
    return extract_info_rules(text)

def valid_phone(p):
    digits = re.sub(r"\D", "", str(p).translate(ARABIC_DIGITS))
    return 7 <= len(digits) <= 15

def validate(info, source_text):
    report = {"valid": {}, "issues": []}
    for e in info.get("emails") or []:
        ok = bool(EMAIL_RE.match(e.strip()))
        report["valid"][e] = ok
        if not ok: report["issues"].append(f"Invalid email: {e}")
    for p in info.get("phones") or []:
        ok = valid_phone(p)
        report["valid"][p] = ok
        if not ok: report["issues"].append(f"Invalid phone: {p}")
    for u in info.get("websites") or []:
        ok = bool(URL_RE.match(u.strip()))
        report["valid"][u] = ok
        if not ok: report["issues"].append(f"Invalid website: {u}")
    # Hallucination guard: each extracted value should appear in the OCR text
    flat = re.sub(r"\s+", "", source_text.translate(ARABIC_DIGITS)).lower()
    for key in ("name", "company"):
        v = info.get(key)
        if v and re.sub(r"\s+", "", v).lower() not in flat:
            report["issues"].append(f"'{key}' not found verbatim in OCR text: {v}")
    return report

def translate_info(info, target="English"):
    if not HAS_LLM:
        return None          # translation needs the LLM; original data is returned untouched
    prompt = (f"Translate the text VALUES of this JSON into {target}. Keep keys. "
              "Do NOT translate or change names of people, company names, phone numbers, emails or URLs. "
              "Return ONLY JSON.\n" + json.dumps(info, ensure_ascii=False))
    return llm_json(prompt)

def run_pipeline(img_bgr, model, translate_to=None):
    res = model(img_bgr, conf=0.25, verbose=False)[0]
    card = extract_card(img_bgr, res)
    gray, binary = preprocess(card)
    raw, ocr_meta = best_ocr(gray, binary)
    cleaned = clean_text(raw)
    data = extract_info(cleaned)
    out = {"card": card, "raw_ocr_text": raw, "cleaned_text": cleaned, "ocr": ocr_meta,
           "original": data, "validation": validate(data, cleaned), "translated": None}
    if translate_to:
        out["translated"] = translate_info(data, translate_to)
    return out
