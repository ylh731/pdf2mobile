#!/usr/bin/env python3
"""
Universal Scanned & OCR-Layered PDF Reflow Engine for pdf2mobile.
- Equalizes local paper background and local ink black-point + auto-deskews.
- Auto-splits two-column scanned pages (with optional full-width top banners).
- Language-aware tile slicing: English word-box slicing (+ hyphen rejoining) and
  Chinese CJK character/clause slicing (+ punctuation non-break gluing).
- Extracts figures/diagrams preserving original RGB color when colorful (smart color),
  while keeping text pages in compact 16-level grayscale.
- Supports bounded-thread parallel chunk processing, checkpoint resume, and TOC remapping.
"""

import concurrent.futures
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import pymupdf
from PIL import Image as PILImage
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as rl_canvas

from .common import (
    FONT_REGISTRY,
    PAGE_H,
    PAGE_W,
    is_colorful_rgb,
    quantize_16_gray,
    register_all_fonts,
    remap_toc,
    stamp_footers_and_toc,
)
from .profiler import BookProfile

OUT_DPI = 216.0
PX_PER_PT = OUT_DPI / 72.0
BUF_W = int(round(PAGE_W * PX_PER_PT))   # 1170 px
BUF_H = int(round(PAGE_H * PX_PER_PT))   # 2040 px
MX = int(round(22.0 * PX_PER_PT))        # 66 px
M_TOP = int(round(24.0 * PX_PER_PT))     # 72 px
M_BOT = int(round(28.0 * PX_PER_PT))     # 84 px
CW = BUF_W - 2 * MX                      # 1038 px
UH = BUF_H - M_TOP - M_BOT               # 1884 px

SRC_DPI = 240
OCR_DPI = 130
TILE_SCALE = 1.35 * (OUT_DPI / float(SRC_DPI))  # 1.215

FIG_CAP_RE = re.compile(r"^(?:FIG(?:URE)?\.?|Figure|Fig\.|图)\s*([A-Z]?\d+(?:[.\-]\s*\d+)*)(?:([a-z])(?![A-Za-z]))?(?:[.:]|\s|(?=[\u4e00-\u9fff])|$)")
FIG_PROSE_AFTER_RE = re.compile(r"^(?:shows?|illustrates?|gives?|presents?|is|are|was|were|has|have|contains?|compares?|explains?|plots?|lists?|depicts?|also|can|may|will)\b", re.IGNORECASE)
FIG_REF_RE = re.compile(
    r"(?:\b(?:Figures?|Figs?\.?|FIG\.?)\s*|图\s*)([A-Z]?\d+(?:[.\-]\s*\d+)*[a-z]?)",
    re.IGNORECASE,
)
ANY_EQ_NUM_RE = re.compile(r"[\(（]((?:[A-Z]|\d+)[.\-]\d+[a-z']?)[\)）][.,;:]?\s*$")
REF_PREFIX_RE = re.compile(r"(?:\b(?:Eqs?|Figs?|Equations?|Figures?|Sections?|Sec|Cf)\.?\s*|式|图)$", re.IGNORECASE)
SEC_HEAD_RE = re.compile(r"^((?:[A-Z]|\d+)\.\d+(?:\.\d+)?)\s*([A-Z\u4e00-\u9fff].*)")
ZH_HEAD_RE = re.compile(r"^(?:第\s*[一二三四五六七八九十0-9]+\s*[章节]|\d+\.\d+(?:\.\d+)?)\s*\S+")
HEADER_TEXT_RE = re.compile(
    r"(?:^(?:\d{1,4}\s+)?(?:Chapter\s*\d+|Appendix\s*[A-Z])\b|^(?:\d+\s+)?(?:[A-Z]|\d+)\.\d+\s*[A-Za-z\u4e00-\u9fff]|"
    r"^(?:Derivations|Exercises|Selected\s+Bibliography|参考文献|习题|第\s*[一二三四五六七八九十0-9]+\s*章)\b|^\d{1,3}\s+[A-Z])",
    re.IGNORECASE,
)


def _create_bounded_ocr(threads: int = 2):
    from rapidocr_onnxruntime import RapidOCR
    import rapidocr_onnxruntime.utils as _ro_utils

    _orig_so = _ro_utils.SessionOptions

    def _bounded_so():
        so = _orig_so()
        so.intra_op_num_threads = max(1, int(threads))
        so.inter_op_num_threads = 1
        return so

    _ro_utils.SessionOptions = _bounded_so
    return RapidOCR(use_angle_cls=False)


def _deskew_pair(gray: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = gray.shape
    sw, sh = max(1, W // 4), max(1, H // 4)
    binary = (gray < 205).astype(np.uint8) * 255
    small = cv2.resize(binary, (sw, sh), interpolation=cv2.INTER_AREA)
    best_angle, best_var = 0.0, -1.0
    center_s = (sw / 2.0, sh / 2.0)
    for ang in np.linspace(-2.5, 2.5, 51):
        M = cv2.getRotationMatrix2D(center_s, float(ang), 1.0)
        rot = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        v = float(np.var(rot.sum(axis=1)))
        if v > best_var:
            best_var = v
            best_angle = float(ang)
    if abs(best_angle) >= 0.1:
        M_hi = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), best_angle, 1.0)
        gray = cv2.warpAffine(gray, M_hi, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        rgb = cv2.warpAffine(rgb, M_hi, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return gray, rgb


def _clean_scan_pair(rgb_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(rgb_raw, cv2.COLOR_RGB2GRAY)
    bg = cv2.GaussianBlur(cv2.dilate(gray, np.ones((23, 23), np.uint8)), (23, 23), 0)
    norm = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0, 255)

    local_min = cv2.GaussianBlur(cv2.erode(norm.astype(np.uint8), np.ones((17, 17), np.uint8)), (25, 25), 0).astype(np.float32)
    local_min = np.clip(local_min, 18.0, 130.0)
    white_cut = 192.0
    stretched = np.clip((norm - local_min) / np.maximum(white_cut - local_min, 25.0), 0.0, 1.0)
    out = (np.power(stretched, 1.38) * 255.0).astype(np.uint8)
    out[norm >= white_cut] = 255

    # Clean outer scanner borders on both gray and rgb
    H, W = out.shape
    out[:, : int(0.01 * W)] = 255
    out[:, int(0.992 * W) :] = 255
    out[: int(0.02 * H), :] = 255
    out[int(0.985 * H) :, :] = 255

    rgb = rgb_raw.copy()
    rgb[:, : int(0.01 * W)] = 255
    rgb[:, int(0.992 * W) :] = 255
    rgb[: int(0.02 * H), :] = 255
    rgb[int(0.985 * H) :, :] = 255
    return _deskew_pair(out, rgb)


def _detect_ink_bands(gray: np.ndarray, y_lo: int | None = None, y_hi: int | None = None, x_lo: int | None = None, x_hi: int | None = None) -> list[tuple[int, int, int, int]]:
    H, W = gray.shape
    x_left = max(0, x_lo if x_lo is not None else int(0.012 * W))
    x_right = min(W, x_hi if x_hi is not None else int(0.990 * W))
    y_start = max(0, y_lo if y_lo is not None else int(0.025 * H))
    y_end = min(H, y_hi if y_hi is not None else int(0.975 * H))
    if x_right <= x_left + 10 or y_end <= y_start + 10:
        return []

    mask = (gray[:, x_left:x_right] < 185).astype(np.uint8)
    row_ink = mask.sum(axis=1)

    bands: list[tuple[int, int, int, int]] = []
    in_b, b0, gap = False, 0, 0
    for y in range(y_start, y_end):
        if row_ink[y] >= 4:
            if not in_b:
                in_b, b0 = True, y
            gap = 0
        elif in_b:
            gap += 1
            if gap > 2:
                by1 = y - gap
                col_ink = mask[b0 : by1 + 1, :].sum(axis=0)
                xs = np.where(col_ink >= 2)[0]
                if len(xs) == 0:
                    xs = np.where(col_ink >= 1)[0]
                if len(xs) > 0:
                    bands.append((b0, by1, x_left + int(xs[0]), x_left + int(xs[-1])))
                in_b = False
    if in_b:
        by1 = y_end - 1
        col_ink = mask[b0 : by1 + 1, :].sum(axis=0)
        xs = np.where(col_ink >= 2)[0]
        if len(xs) == 0:
            xs = np.where(col_ink >= 1)[0]
        if len(xs) > 0:
            bands.append((b0, by1, x_left + int(xs[0]), x_left + int(xs[-1])))
    return bands


def _crop_tight_ink(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int, pad: int = 10, min_area: int = 4) -> tuple[int, int, int, int] | None:
    H, W = gray.shape
    x0 = max(int(0.012 * W), x0)
    y0 = max(0, y0)
    x1 = min(int(0.990 * W), x1)
    y1 = min(H, y1)
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    sub = gray[y0:y1, x0:x1]
    mask = (sub < 210).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    xs0, ys0, xs1, ys1 = [], [], [], []
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            lx, ly, lw, lh = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            xs0.append(lx); ys0.append(ly); xs1.append(lx + lw); ys1.append(ly + lh)
    if not xs0:
        return None
    return max(0, x0 + min(xs0) - pad), max(0, y0 + min(ys0) - pad), min(W, x0 + max(xs1) + pad), min(H, y0 + max(ys1) + pad)


def _compact_eq(eq_gray: np.ndarray, gap_thresh: int = 75, keep_gap: int = 48) -> np.ndarray:
    col_ink = (eq_gray < 205).sum(axis=0)
    H, W = eq_gray.shape
    keep: list[np.ndarray] = []
    x = 0
    while x < W:
        if col_ink[x] == 0:
            x1 = x + 1
            while x1 < W and col_ink[x1] == 0:
                x1 += 1
            if x > 0 and x1 < W and (x1 - x) > gap_thresh:
                keep.append(np.full((H, keep_gap), 255, dtype=np.uint8))
            else:
                keep.append(eq_gray[:, x:x1])
            x = x1
        else:
            x1 = x + 1
            while x1 < W and col_ink[x1] > 0:
                x1 += 1
            keep.append(eq_gray[:, x:x1])
            x = x1
    return np.concatenate(keep, axis=1) if keep else eq_gray


def _split_tall_prose(gray: np.ndarray, by0: int, by1: int, bx0: int, bx1: int) -> list[tuple[int, int, int, int]]:
    if (by1 - by0) < 52:
        return [(by0, by1, bx0, bx1)]
    sub_mask = (gray[:, bx0 : bx1 + 1] < 185).astype(np.uint8)
    y_lo, y_hi = by0 + 24, by1 - 24
    if y_hi < y_lo:
        return [(by0, by1, bx0, bx1)]
    row_ink = sub_mask[y_lo : y_hi + 1, :].sum(axis=1)
    min_pos = int(np.argmin(row_ink))
    y_split = y_lo + min_pos
    thresh = max(14, int(0.02 * max(1, bx1 - bx0)))
    if int(row_ink[min_pos]) > thresh:
        return [(by0, by1, bx0, bx1)]

    out: list[tuple[int, int, int, int]] = []
    for sy0, sy1 in ((by0, y_split - 1), (y_split + 1, by1)):
        if sy1 - sy0 < 10:
            continue
        col_ink = sub_mask[sy0 : sy1 + 1, :].sum(axis=0)
        xs = np.where(col_ink >= 2)[0]
        if len(xs) == 0:
            xs = np.where(col_ink >= 1)[0]
        if len(xs) == 0:
            continue
        sbx0, sbx1 = bx0 + int(xs[0]), bx0 + int(xs[-1])
        r_ink = sub_mask[sy0 : sy1 + 1, int(xs[0]) : int(xs[-1]) + 1].sum(axis=1)
        ys = np.where(r_ink >= 2)[0]
        if len(ys) == 0:
            continue
        out.extend(_split_tall_prose(gray, sy0 + int(ys[0]), sy0 + int(ys[-1]), sbx0, sbx1))
    return out if out else [(by0, by1, bx0, bx1)]


def _estimate_baseline(band_gray: np.ndarray) -> float:
    row_ink = (band_gray < 185).sum(axis=1)
    if len(row_ink) == 0:
        return band_gray.shape[0] * 0.75
    pk = int(np.argmax(row_ink))
    pv = float(row_ink[pk])
    if pv < 4:
        return band_gray.shape[0] * 0.75
    thresh = 0.22 * pv
    last_y = pk
    for y in range(pk, len(row_ink)):
        if row_ink[y] >= thresh:
            last_y = y
    return float(last_y + 1)


def _split_runs(col_ink: np.ndarray, gap_thresh: int, x_offset: int = 0) -> list[tuple[int, int]]:
    cols = np.where(col_ink > 0)[0]
    if len(cols) == 0:
        return []
    runs: list[tuple[int, int]] = []
    w0, in_w, zr, last_x = int(cols[0]), True, 0, int(cols[0])
    for x in range(w0, int(cols[-1]) + 1):
        if col_ink[x] > 0:
            if not in_w:
                w0, in_w = x, True
            last_x, zr = x, 0
        elif in_w:
            zr += 1
            if zr >= gap_thresh:
                runs.append((x_offset + w0, x_offset + last_x + 1))
                in_w = False
    if in_w:
        runs.append((x_offset + w0, x_offset + last_x + 1))
    return runs


def _slice_tiles_en(
    clean_gray: np.ndarray,
    by0: int,
    by1: int,
    bx0: int,
    bx1: int,
    prev_by1: int = 0,
    next_by0: int | None = None,
) -> tuple[list[np.ndarray], float]:
    H, W = clean_gray.shape
    if next_by0 is None:
        next_by0 = H
    ry0 = max(0, by0 - 6, (prev_by1 + by0 + 1) // 2)
    ry1 = min(H, by1 + 6, (by1 + next_by0) // 2)
    if ry1 <= ry0 + 4:
        ry0, ry1 = max(0, by0 - 1), min(H, by1 + 1)
    rx0, rx1 = max(0, bx0 - 4), min(W, bx1 + 4)
    band = clean_gray[ry0:ry1, rx0:rx1]
    baseline = _estimate_baseline(band)
    bh = by1 - by0
    eff_gap = max(8 if bh <= 31 else 11, int(round(bh * 0.28)))
    col_ink = (band < 190).astype(np.uint8).sum(axis=0)
    raw_runs = _split_runs(col_ink, eff_gap, 0)

    final_runs: list[tuple[int, int]] = []
    for s, e in raw_runs:
        if (e - s) > 320:
            for ss, se in _split_runs(col_ink[s:e], 6, s):
                if (se - ss) > 480:
                    final_runs.extend(_split_runs(col_ink[ss:se], 4, ss))
                else:
                    final_runs.append((ss, se))
        else:
            final_runs.append((s, e))

    tiles = [band[:, max(0, s - 1) : min(band.shape[1], e + 1)].copy() for s, e in final_runs if e > s]
    return tiles, baseline


def _slice_tiles_zh(
    clean_gray: np.ndarray,
    by0: int,
    by1: int,
    bx0: int,
    bx1: int,
    prev_by1: int = 0,
    next_by0: int | None = None,
) -> tuple[list[np.ndarray], float]:
    """Slice CJK lines into individual character/clause tiles while keeping punctuation glued."""
    H, W = clean_gray.shape
    if next_by0 is None:
        next_by0 = H
    ry0 = max(0, by0 - 5, (prev_by1 + by0 + 1) // 2)
    ry1 = min(H, by1 + 5, (by1 + next_by0) // 2)
    if ry1 <= ry0 + 4:
        ry0, ry1 = max(0, by0 - 1), min(H, by1 + 1)
    rx0, rx1 = max(0, bx0 - 4), min(W, bx1 + 4)
    band = clean_gray[ry0:ry1, rx0:rx1]
    baseline = _estimate_baseline(band)
    bh = max(20, by1 - by0)

    col_ink = (band < 190).astype(np.uint8).sum(axis=0)
    # 1. Split cleanly at >= 2px (or ~0.06*bh) gap so left-right CJK radicals ('很','明') stay unified
    zh_gap = max(2, int(round(bh * 0.06)))
    raw_runs = _split_runs(col_ink, zh_gap, 0)

    # 2. Split touching wide CJK glyph pairs (width > 1.65 * bh) at shallowest ink valley near center
    split_runs: list[tuple[int, int]] = []
    for s, e in raw_runs:
        w = e - s
        if w > int(1.65 * bh) and w < int(3.2 * bh):
            lo, hi = s + int(0.32 * w), s + int(0.68 * w)
            if hi > lo:
                v_idx = lo + int(np.argmin(col_ink[lo:hi]))
                if int(col_ink[v_idx]) <= 2:
                    split_runs.append((s, v_idx))
                    split_runs.append((v_idx + 1, e))
                    continue
        if w > 380:
            # Long connected Latin/phrase run -> split at >= 3 px gap
            sub = _split_runs(col_ink[s:e], 3, s)
            split_runs.extend(sub if sub else [(s, e)])
        else:
            split_runs.append((s, e))

    # 2b. Coalesce consecutive narrow Latin/number letter runs (e.g., 'Gerry', 'Bellman', 'Markov', '1993')
    latin_runs: list[tuple[int, int]] = []
    word_gap = max(6, int(round(0.20 * bh)))
    cur_is_latin = False
    max_lw = int(0.84 * bh)
    for s, e in split_runs:
        w = e - s
        is_narrow = w <= max_lw
        if (
            latin_runs
            and cur_is_latin
            and is_narrow
            and (s - latin_runs[-1][1]) <= word_gap
            and (e - latin_runs[-1][0]) <= int(7.5 * bh)
        ):
            latin_runs[-1] = (latin_runs[-1][0], e)
        else:
            latin_runs.append((s, e))
            cur_is_latin = is_narrow

    # 3. Glue punctuation to adjacent glyph/word so periods/commas/?/! never start a line and '(' never ends a line
    merged_runs: list[tuple[int, int]] = []
    idx = 0
    while idx < len(latin_runs):
        s, e = latin_runs[idx]
        w = e - s
        sub_mask = band[:, s:e] < 190
        ys = np.where(sub_mask.sum(axis=1) > 0)[0]
        gap_prev = (s - merged_runs[-1][1]) if merged_runs else 9999
        gap_next = (latin_runs[idx + 1][0] - e) if idx + 1 < len(latin_runs) else 9999

        is_low_punct = (
            merged_runs
            and w <= int(0.58 * bh)
            and gap_prev <= int(0.82 * bh)
            and (merged_runs[-1][1] - merged_runs[-1][0]) < int(7.5 * bh)
            and len(ys) > 0
            and int(ys.min()) >= int(0.32 * band.shape[0])
        )
        is_close_upper = (
            merged_runs
            and w <= int(0.45 * bh)
            and gap_prev <= int(0.50 * bh)
            and gap_next > gap_prev
            and len(ys) > 0
            and int(ys.max()) <= int(0.55 * band.shape[0])
        )
        # Tall narrow bracket/quote: '(' attaches to next, ')' / '?' / '!' attaches to prev based on asymmetry/gap
        is_open_bracket = (
            (idx + 1 < len(latin_runs))
            and w <= int(0.45 * bh)
            and gap_next <= int(0.40 * bh)
            and (not merged_runs or gap_prev > gap_next * 1.25)
        )
        is_close_tall = (
            merged_runs
            and (not is_open_bracket)
            and w <= int(0.55 * bh)
            and gap_prev <= int(0.65 * bh)
            and (idx + 1 == len(latin_runs) or gap_next >= gap_prev)
        )

        if is_low_punct or is_close_upper or is_close_tall:
            merged_runs[-1] = (merged_runs[-1][0], e)
            idx += 1
            continue
        if is_open_bracket:
            ns, ne = latin_runs[idx + 1]
            merged_runs.append((s, ne))
            idx += 2
            continue
        merged_runs.append((s, e))
        idx += 1

    tiles = [band[:, max(0, s - 1) : min(band.shape[1], e + 1)].copy() for s, e in merged_runs if e > s]
    return tiles, baseline


def _is_true_eq_end(txt: str) -> bool:
    m = ANY_EQ_NUM_RE.search(txt)
    if not m:
        return False
    return not REF_PREFIX_RE.search(txt[: m.start()].rstrip())


def _find_refs(text: str) -> list[str]:
    refs: list[str] = []
    for m in FIG_REF_RE.finditer(text):
        fid = re.sub(r"\s+", "", m.group(1))
        k = f"FIG:{fid}"
        if k not in refs:
            refs.append(k)
    return refs


def _detect_page_col_zones(clean_gray: np.ndarray, layout: str) -> list[tuple[int, int, int, int]]:
    """
    Returns ordered (y_lo, y_hi, x_lo, x_hi) reading zones for one scanned page.
    Detects two-column prose bands from text-height ink bands (never pixel-chopping across lines
    or splitting figure-only pages), grouping contiguous two-column vs full-width bands cleanly.
    """
    H, W = clean_gray.shape
    y_top = int(0.025 * H)
    y_bot = int(0.975 * H)
    x_l = int(0.012 * W)
    x_r = int(0.990 * W)

    if layout != "two_col":
        return [(y_top, y_bot, x_l, x_r)]

    bands = _detect_ink_bands(clean_gray, y_top, y_bot, x_l, x_r)
    if not bands:
        return [(y_top, y_bot, x_l, x_r)]

    mask = (clean_gray < 185).astype(np.uint8)
    c0, c1 = int(0.42 * W), int(0.58 * W)

    # 1. Locate true prose gutter from text-height lines that cleanly split near center
    gap_centers: list[int] = []
    for by0, by1, bx0, bx1 in bands:
        bh = by1 - by0
        if not (16 <= bh <= 58) or by0 < int(0.08 * H) or by1 > int(0.92 * H):
            continue
        if bx0 < int(0.40 * W) and bx1 > int(0.60 * W):
            col_ink = mask[by0 : by1 + 1, :].sum(axis=0)
            mid = col_ink[c0:c1]
            # Find widest contiguous zero-ink run inside [c0, c1]
            best_len, best_mid = 0, 0
            cur_len, cur_start = 0, 0
            for idx_x, v in enumerate(mid):
                if v == 0:
                    if cur_len == 0:
                        cur_start = idx_x
                    cur_len += 1
                    if cur_len > best_len:
                        best_len = cur_len
                        best_mid = c0 + cur_start + cur_len // 2
                else:
                    cur_len = 0
            if best_len >= max(14, int(0.010 * W)):
                # Confirm genuine text on both sides
                if col_ink[x_l : best_mid - 8].sum() >= 30 and col_ink[best_mid + 8 : x_r].sum() >= 30:
                    gap_centers.append(best_mid)

    # Fewer than 5 two-column text lines -> treat whole page as single full-width zone (e.g. full-page figures)
    if len(gap_centers) < 5:
        return [(y_top, y_bot, x_l, x_r)]

    gutter_x = int(np.median(gap_centers))

    # 2. Classify each band as full-width (crosses gutter_x) vs column-friendly, snapping boundaries between bands
    band_is_full: list[bool] = []
    for by0, by1, bx0, bx1 in bands:
        if by0 < int(0.085 * H):
            band_is_full.append(False)
            continue
        if bx1 <= gutter_x + 4 or bx0 >= gutter_x - 4:
            band_is_full.append(False)
            continue
        corridor_ink = int(mask[by0 : by1 + 1, max(0, gutter_x - 6) : min(W, gutter_x + 7)].sum())
        band_is_full.append(corridor_ink >= 3)

    # Group contiguous bands with same full-width flag (bridging small < 2-band internal whitespace gaps in figures)
    n_b = len(bands)
    for k in range(1, n_b - 1):
        if not band_is_full[k] and band_is_full[k - 1] and band_is_full[k + 1]:
            if bands[k + 1][0] - bands[k - 1][1] < 160:
                band_is_full[k] = True

    zones_raw: list[tuple[int, int, bool]] = []
    cur_y0 = y_top
    cur_f = band_is_full[0]
    for k in range(1, n_b):
        if band_is_full[k] != cur_f:
            mid_y = (bands[k - 1][1] + bands[k][0]) // 2
            zones_raw.append((cur_y0, mid_y, cur_f))
            cur_y0 = mid_y + 1
            cur_f = band_is_full[k]
    zones_raw.append((cur_y0, y_bot, cur_f))

    zones: list[tuple[int, int, int, int]] = []
    for zy0, zy1, is_f in zones_raw:
        if is_f:
            zones.append((zy0, zy1, x_l, x_r))
        else:
            l_ink = int(mask[zy0:zy1, x_l : gutter_x - 4].sum())
            r_ink = int(mask[zy0:zy1, gutter_x + 4 : x_r].sum())
            tot = max(1, l_ink + r_ink)
            if l_ink >= 0.10 * tot and r_ink >= 0.10 * tot:
                zones.append((zy0, zy1, x_l, gutter_x - 2))
                zones.append((zy0, zy1, gutter_x + 2, x_r))
            else:
                zones.append((zy0, zy1, x_l, x_r))
    return zones if zones else [(y_top, y_bot, x_l, x_r)]


def _extract_scan_page_blocks(
    page: pymupdf.Page,
    pno: int,
    ocr,
    profile: BookProfile,
    color_mode: str,
) -> tuple[dict[str, list[tuple[np.ndarray, bool]]], list[dict], dict[str, tuple[int, float]]]:
    pix_hi = page.get_pixmap(dpi=SRC_DPI, alpha=False)
    rgb_raw = np.frombuffer(pix_hi.samples, dtype=np.uint8).reshape(pix_hi.height, pix_hi.width, 3)
    clean_gray, clean_rgb = _clean_scan_pair(rgb_raw)
    H, W = clean_gray.shape
    is_zh = (profile.language == "zh")

    scale = SRC_DPI / float(OCR_DPI)
    img_ocr = cv2.resize(
        cv2.cvtColor(clean_gray, cv2.COLOR_GRAY2RGB),
        (max(1, int(round(W / scale))), max(1, int(round(H / scale)))),
        interpolation=cv2.INTER_AREA,
    )
    res, _ = ocr(img_ocr)
    all_ocr_lines = []
    if res:
        for box, txt, _ in res:
            xs = [pt[0] * scale for pt in box]
            ys = [pt[1] * scale for pt in box]
            t = txt.strip()
            if not t or max(xs) < 0.012 * W or min(xs) > 0.990 * W:
                continue
            all_ocr_lines.append({
                "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys),
                "w": max(1.0, max(xs) - min(xs)),
                "h": max(1.0, max(ys) - min(ys)),
                "txt": t,
            })
        all_ocr_lines.sort(key=lambda l: (l["y0"], l["x0"]))

    zones = _detect_page_col_zones(clean_gray, profile.layout)
    fig_map: dict[str, list[tuple[np.ndarray, bool]]] = {}
    fig_pos: dict[str, tuple[int, float]] = {}
    all_items: list[dict] = []

    for z_idx, (zy0, zy1, zx0, zx1) in enumerate(zones):
        zone_w = max(120, zx1 - zx0)
        bands = _detect_ink_bands(clean_gray, zy0, zy1, zx0, zx1)
        substantive_bands = [
            b for b in bands
            if (b[3] - b[2]) >= 20
            and (b[1] - b[0]) >= 10
            and int((clean_gray[b[0] : b[1] + 1, b[2] : b[3] + 1] < 185).sum()) >= 40
        ]
        if not substantive_bands:
            continue

        ocr_lines = [
            l for l in all_ocr_lines
            if l["y1"] >= zy0 - 4 and l["y0"] <= zy1 + 4 and l["x1"] >= zx0 - 8 and l["x0"] <= zx1 + 8
        ]

        header_cutoff_y = max(zy0, int(0.03 * H))
        init_header_y = header_cutoff_y
        if zy0 <= int(0.05 * H):
            is_opener = any(
                l["txt"].strip() in ("CHAPTER", "APPENDIX")
                or (l["txt"].startswith(("CHAPTER", "APPENDIX")) and l["h"] >= 46)
                or (bool(re.match(r"^第\s*[一二三四五六七八九十0-9]+\s*章", l["txt"].strip())) and l["h"] >= 48)
                for l in ocr_lines if l["y0"] < 0.18 * H
            )
            if not is_opener:
                for bi, (by0, by1, bx0, bx1) in enumerate(substantive_bands):
                    if by0 >= 0.115 * H:
                        break
                    if header_cutoff_y > init_header_y and (by0 - (header_cutoff_y - 10)) > 24:
                        break
                    if (by1 - by0) > 52:
                        continue
                    ov_txt = " ".join(l["txt"] for l in ocr_lines if (min(by1, l["y1"]) - max(by0, l["y0"])) >= 0.35 * min(by1 - by0, l["h"]))
                    is_full_prose_hdr = (
                        (bx1 - bx0) > 0.65 * zone_w
                        and (
                            ov_txt.strip().endswith(("。", "，", "；", "：", ",", ";"))
                            or sum(1 for c in ov_txt if "\u4e00" <= c <= "\u9fff") >= 14
                            or len(re.findall(r"[A-Za-z]{3,}", ov_txt)) >= 6
                        )
                        and not (bool(HEADER_TEXT_RE.search(ov_txt)) and by0 < 0.075 * H)
                    )
                    if is_full_prose_hdr:
                        break
                    nxt_y0 = substantive_bands[bi + 1][0] if bi + 1 < len(substantive_bands) else H
                    if (nxt_y0 - by1) >= 28 or bool(HEADER_TEXT_RE.search(ov_txt)) or bool(re.fullmatch(r"\d{1,3}", ov_txt.strip())):
                        header_cutoff_y = max(header_cutoff_y, by1 + 10)

        bottom_cutoff_y = int(0.925 * H)
        ocr_lines = [
            l for l in ocr_lines
            if l["y1"] > header_cutoff_y and not (l["y0"] > bottom_cutoff_y and (l["w"] < 120 or re.fullmatch(r"\d{1,3}", l["txt"])))
        ]
        bands = []
        for b in substantive_bands:
            by0, by1, bx0, bx1 = b
            if by1 <= header_cutoff_y:
                continue
            if by0 > bottom_cutoff_y and (bx1 - bx0) < 120:
                continue
            has_ov_ocr = any(
                (min(by1, l["y1"]) - max(by0, l["y0"])) >= 0.30 * min(by1 - by0, l["h"])
                and (min(bx1, l["x1"]) - max(bx0, l["x0"])) > 0
                for l in ocr_lines
            )
            if not has_ov_ocr and (bx1 - bx0) < 130 and (by1 - by0) < 48:
                ink_px = int((clean_gray[by0 : by1 + 1, bx0 : bx1 + 1] < 185).sum())
                if ink_px < 100:
                    continue
            bands.append(b)
        if not bands:
            continue

        normal_bands = [b for b in bands if 24 <= (b[1] - b[0]) <= 52 and (b[3] - b[2]) > 0.30 * zone_w]
        if normal_bands:
            col_x0 = float(np.percentile([b[2] for b in normal_bands], 15))
            col_x1 = float(np.percentile([b[3] for b in normal_bands], 90))
        else:
            col_x0, col_x1 = zx0 + 0.04 * zone_w, zx1 - 0.04 * zone_w
        col_w = max(100.0, col_x1 - col_x0)

        # 1. Extract Figure regions inside this zone
        fig_intervals: list[tuple[int, int]] = []
        for idx, l in enumerate(ocr_lines):
            m = FIG_CAP_RE.match(l["txt"])
            if not m:
                continue
            after_txt = l["txt"][m.end() :].strip()
            if after_txt and FIG_PROSE_AFTER_RE.match(after_txt):
                continue
            fig_id = re.sub(r"\s+", "", m.group(1) + (m.group(2) or ""))
            cap_y0, cap_y1 = l["y0"], l["y1"]
            nxt = idx + 1
            while nxt < len(ocr_lines) and (ocr_lines[nxt]["y0"] - cap_y1) <= 24.0:
                if FIG_CAP_RE.match(ocr_lines[nxt]["txt"]) or _is_true_eq_end(ocr_lines[nxt]["txt"]) or len(ocr_lines[nxt]["txt"]) > 95:
                    break
                cap_y1 = max(cap_y1, ocr_lines[nxt]["y1"])
                nxt += 1

            med_ocr_h = float(np.median([ol["h"] for ol in ocr_lines if ol["w"] > 0.50 * col_w])) if any(ol["w"] > 0.50 * col_w for ol in ocr_lines) else 32.0
            def _is_wide_prose_line(ol: dict) -> bool:
                en_w = len(re.findall(r"[A-Za-z]{3,}", ol["txt"]))
                zh_c = sum(1 for c in ol["txt"] if "\u4e00" <= c <= "\u9fff")
                return ol["w"] > 0.60 * col_w and ol["h"] >= 0.72 * med_ocr_h and (en_w >= 5 or zh_c >= 10)

            y_min = header_cutoff_y + 2
            for p_idx in range(idx - 1, -1, -1):
                pl = ocr_lines[p_idx]
                if pl["y1"] >= cap_y0:
                    continue
                if any(fy0 <= pl["y0"] <= fy1 for fy0, fy1 in fig_intervals):
                    y_min = max(y_min, int(pl["y1"] + 12))
                    break
                is_wide_prose = _is_wide_prose_line(pl)
                has_wide_above = p_idx > 0 and _is_wide_prose_line(ocr_lines[p_idx - 1]) and (pl["y0"] - ocr_lines[p_idx - 1]["y1"]) < 26.0
                is_flush_tail = has_wide_above and abs(pl["x0"] - col_x0) < 48.0 and len(pl["txt"].strip()) >= 3
                is_eq_above = _is_true_eq_end(pl["txt"])
                if is_wide_prose or is_flush_tail or is_eq_above:
                    y_min = max(y_min, int(pl["y1"] + 12))
                    break

            box = _crop_tight_ink(clean_gray, zx0, y_min, zx1, int(cap_y1 + 12), pad=12, min_area=4)
            if box and (box[3] - box[1]) >= 45 and (box[2] - box[0]) >= 55:
                fx0, fy0, fx1, fy1 = box
                fig_intervals.append((fy0, fy1))
                fkey = f"FIG:{fig_id}"
                fig_rgb = clean_rgb[fy0:fy1, fx0:fx1]
                use_col = (color_mode == "color") or (color_mode == "auto" and is_colorful_rgb(fig_rgb))
                arr_fig = fig_rgb.copy() if use_col else clean_gray[fy0:fy1, fx0:fx1].copy()
                fig_map.setdefault(fkey, []).append((arr_fig, use_col))
                fig_pos.setdefault(fkey, (pno + 1, z_idx, float(fy0)))

        def in_fig(y0: float, y1: float) -> bool:
            h = max(1.0, y1 - y0)
            return any((min(y1, fy1) - max(y0, fy0)) >= 0.30 * h for fy0, fy1 in fig_intervals)

        raw_rem = [b for b in bands if not in_fig(b[0], b[1])]

        def band_ocrs(by0: int, by1: int) -> list[dict]:
            h = max(1, by1 - by0)
            return [l for l in ocr_lines if (min(by1, l["y1"]) - max(by0, l["y0"])) >= 0.35 * min(h, l["h"])]

        rem_bands: list[tuple[int, int, int, int]] = []
        for by0, by1, bx0, bx1 in raw_rem:
            bh = by1 - by0
            if bh >= 52 and (bx0 - col_x0) < 95.0:
                bo = band_ocrs(by0, by1)
                jt = " ".join(l["txt"] for l in bo)
                has_eq = any(_is_true_eq_end(l["txt"]) for l in bo)
                if not has_eq:
                    if is_zh:
                        zh_cnt = sum(1 for c in jt if "\u4e00" <= c <= "\u9fff")
                        if zh_cnt >= max(6, 5 * int(round(bh / 40.0))):
                            rem_bands.extend(_split_tall_prose(clean_gray, by0, by1, bx0, bx1))
                            continue
                    else:
                        long_en = re.findall(r"[A-Za-z]{4,}", jt)
                        if len(long_en) >= max(4, 3 * int(round(bh / 40.0))):
                            rem_bands.extend(_split_tall_prose(clean_gray, by0, by1, bx0, bx1))
                            continue
            rem_bands.append((by0, by1, bx0, bx1))

        # 2. Separate Equations vs Prose
        eq_flags = []
        for by0, by1, bx0, bx1 in rem_bands:
            bh, bw = by1 - by0, bx1 - bx0
            bo = band_ocrs(by0, by1)
            jt = " ".join(l["txt"] for l in bo)
            has_eq = any(_is_true_eq_end(l["txt"]) for l in bo)
            if is_zh:
                zh_cnt = sum(1 for c in jt if "\u4e00" <= c <= "\u9fff")
                is_prose = ((bx0 - col_x0) < 95.0 and not has_eq and bh < 56 and (zh_cnt >= 3 or (bw > 0.55 * col_w and zh_cnt >= 2)))
                is_eq = (not is_prose) and ((bx0 - col_x0) >= 105.0 or bh >= 56 or has_eq or zh_cnt <= 1)
            else:
                long_en = re.findall(r"[A-Za-z]{4,}", jt)
                has_garbled = any(bool(re.search(r"[\u4e00-\u9fff]", l["txt"])) for l in bo)
                is_prose = ((bx0 - col_x0) < 95.0 and len(long_en) >= 4 and not has_eq) or (
                    (bx0 - col_x0) < 95.0 and bw > 0.58 * col_w and bh < 54 and len(long_en) >= 4 and not has_eq
                )
                is_eq = (not is_prose) and ((bx0 - col_x0) >= 105.0 or bh >= 54 or has_eq or (has_garbled and len(long_en) < 3))
            eq_flags.append(is_eq)

        zone_items: list[dict] = []
        i = 0
        prose_bands = []
        while i < len(rem_bands):
            if eq_flags[i]:
                ey0, ey1, _, _ = rem_bands[i]
                j = i + 1
                while j < len(rem_bands) and eq_flags[j] and (rem_bands[j][0] - ey1) <= 42:
                    ey1 = rem_bands[j][1]
                    j += 1
                y_top = max(header_cutoff_y + 2, ey0 - 8)
                y_bot = min(int(0.975 * H), ey1 + 8)
                if i > 0 and not eq_flags[i - 1]:
                    y_top = max(y_top, rem_bands[i - 1][1] + 4)
                if j < len(rem_bands) and not eq_flags[j]:
                    y_bot = min(y_bot, rem_bands[j][0] - 4)
                box = _crop_tight_ink(clean_gray, zx0, y_top, zx1, y_bot, pad=10, min_area=4)
                if box and (box[3] - box[1]) >= 16 and (box[2] - box[0]) >= 28:
                    fx0, fy0, fx1, fy1 = box
                    eq_crop = _compact_eq(clean_gray[fy0:fy1, fx0:fx1], gap_thresh=75, keep_gap=48)
                    zone_items.append({
                        "kind": "equation",
                        "gray": eq_crop,
                        "page": pno + 1,
                        "zone": z_idx,
                        "y": float(fy0),
                    })
                i = j
            else:
                by0, by1, bx0, bx1 = rem_bands[i]
                prev_by1 = rem_bands[i - 1][1] if i > 0 else zy0
                next_by0 = rem_bands[i + 1][0] if i + 1 < len(rem_bands) else zy1
                bo = band_ocrs(by0, by1)
                refs = []
                for l in bo:
                    refs.extend(_find_refs(l["txt"]))
                jt = " ".join(l["txt"] for l in bo).strip()
                prose_bands.append((by0, by1, bx0, bx1, refs, jt, prev_by1, next_by0))
                i += 1

        if prose_bands:
            hs = [b[1] - b[0] for b in prose_bands if 20 <= (b[1] - b[0]) <= 55]
            med_h = float(np.median(hs)) if hs else 37.0
            vgaps = [prose_bands[k][0] - prose_bands[k - 1][1] for k in range(1, len(prose_bands)) if 0 < (prose_bands[k][0] - prose_bands[k - 1][1]) < 1.6 * med_h]
            med_vg = float(np.median(vgaps)) if vgaps else 0.45 * med_h
            vgap_lim = max(24.0, 1.45 * med_vg, (0.85 * med_h if is_zh else 0.65 * med_h))
            para_groups = [[prose_bands[0]]]

            def is_prob(t: str) -> bool:
                return bool(re.match(r"^(?:\d{1,2}\.\s|\([a-e]\)\s)", t))

            in_hang = is_prob(prose_bands[0][5]) and (prose_bands[0][2] - col_x0) < 45.0
            tall_head_h = max(38.0, 1.22 * med_h)
            for pb in prose_bands[1:]:
                prev = para_groups[-1][-1]
                vgap = pb[0] - prev[1]
                dx = pb[2] - col_x0
                eq_between = any(it["kind"] == "equation" and prev[1] - 4 <= it["y"] <= pb[0] + 4 for it in zone_items)
                is_sec = bool(SEC_HEAD_RE.match(pb[5]) or (is_zh and ZH_HEAD_RE.match(pb[5])) or pb[5].upper().startswith(("CHAPTER ", "APPENDIX ")))
                prev_sec = bool(SEC_HEAD_RE.match(prev[5]) or (is_zh and ZH_HEAD_RE.match(prev[5])) or prev[5].upper().startswith(("CHAPTER ", "APPENDIX ")))
                is_tall_head = (pb[1] - pb[0]) >= tall_head_h and (pb[3] - pb[2]) < 0.85 * col_w
                prev_tall_head = (prev[1] - prev[0]) >= tall_head_h and (prev[3] - prev[2]) < 0.85 * col_w
                prob_st = is_prob(pb[5]) and dx < 50.0
                para_ind = (not in_hang) and (28.0 <= dx <= 110.0)
                if eq_between or vgap > vgap_lim or para_ind or prob_st or is_sec or prev_sec or is_tall_head or prev_tall_head:
                    para_groups.append([pb])
                    in_hang = prob_st
                else:
                    para_groups[-1].append(pb)
                    if in_hang and not (22.0 <= dx <= 82.0) and dx < 20.0:
                        in_hang = False

            slicer = _slice_tiles_zh if is_zh else _slice_tiles_en
            for pg in para_groups:
                line_entries = []
                refs, txt_parts = [], []
                for by0, by1, bx0, bx1, r_list, jtxt, p_by1, n_by0 in pg:
                    tiles, base_off = slicer(clean_gray, by0, by1, bx0, bx1, prev_by1=p_by1, next_by0=n_by0)
                    if tiles:
                        line_entries.append(([(t, base_off) for t in tiles], bx0, bx1, jtxt, col_x1, col_w))
                    for r in r_list:
                        if r not in refs:
                            refs.append(r)
                    if jtxt:
                        txt_parts.append(jtxt)
                if not line_entries:
                    continue
                full_txt = (" ".join(txt_parts) if not is_zh else "".join(txt_parts)).strip()
                first_dx = line_entries[0][1] - col_x0
                last_bx1 = line_entries[-1][2]
                is_single_tall_head = (len(pg) == 1) and ((pg[0][1] - pg[0][0]) >= tall_head_h) and ((pg[0][3] - pg[0][2]) < 0.85 * col_w)
                is_heading = bool(
                    SEC_HEAD_RE.match(full_txt)
                    or (is_zh and ZH_HEAD_RE.match(full_txt) and len(full_txt) < 40)
                    or is_single_tall_head
                    or full_txt.upper().startswith(("CHAPTER ", "APPENDIX "))
                    or full_txt.upper() in ("DERIVATIONS", "EXERCISES", "PROBLEMS", "SUGGESTED REFERENCES", "SELECTED BIBLIOGRAPHY")
                )
                zone_items.append({
                    "kind": "heading" if is_heading else "para",
                    "lines": line_entries,
                    "refs": refs,
                    "hint_txt": full_txt,
                    "is_indented": 28.0 <= first_dx <= 110.0,
                    "ends_near_right": (col_x1 - last_bx1) < 0.14 * col_w,
                    "starts_flush_left": abs(first_dx) < 28.0,
                    "is_incomplete_lead": (not is_heading) and (not refs) and ((col_x1 - last_bx1) < 0.14 * col_w or full_txt.endswith((":", "："))),
                    "page": pno + 1,
                    "zone": z_idx,
                    "y": float(pg[0][0]),
                })

        zone_items.sort(key=lambda x: x["y"])
        all_items.extend(zone_items)

    return fig_map, all_items, fig_pos


def _trim_white_cols(arr: np.ndarray, left: bool = True, right: bool = True, thresh: int = 215) -> np.ndarray:
    cols = np.where((arr < thresh).sum(axis=0) > 0)[0]
    if len(cols) == 0:
        return arr
    return arr[:, (int(cols[0]) if left else 0) : (int(cols[-1]) + 1 if right else arr.shape[1])]


def _rejoin_hyphens(line_entries: list) -> list:
    k = 0
    while k + 1 < len(line_entries):
        tiles_k, bx0_k, bx1_k, txt_k, c_x1, c_w = line_entries[k]
        tiles_n, _, _, txt_n, _, _ = line_entries[k + 1]
        if not tiles_k or not tiles_n or (c_x1 - bx1_k) >= 0.16 * c_w:
            k += 1
            continue
        if re.match(r"^(?:and|or|to|nor)\b", txt_n.lstrip(), re.IGNORECASE):
            k += 1
            continue
        last_tile, base_k = tiles_k[-1]
        mask = (last_tile < 190).astype(np.uint8)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_labels <= 1:
            k += 1
            continue
        r_idx = max(range(1, n_labels), key=lambda idx: int(stats[idx, cv2.CC_STAT_LEFT]) + int(stats[idx, cv2.CC_STAT_WIDTH]))
        hx, hy, hw, hh = int(stats[r_idx, cv2.CC_STAT_LEFT]), int(stats[r_idx, cv2.CC_STAT_TOP]), int(stats[r_idx, cv2.CC_STAT_WIDTH]), int(stats[r_idx, cv2.CC_STAT_HEIGHT])
        cy = hy + 0.5 * hh
        if not (6 <= hw <= 20 and 2 <= hh <= 8 and hw >= 1.8 * hh and hx >= 10 and 0.30 * base_k <= cy <= 0.85 * base_k):
            k += 1
            continue
        left_p = _trim_white_cols(last_tile[:, :hx], left=False, right=True)
        next_tile, base_n = tiles_n[0]
        right_p = _trim_white_cols(next_tile, left=True, right=False)
        if left_p.shape[1] < 3 or right_p.shape[1] < 3:
            k += 1
            continue
        new_base = max(base_k, base_n)
        below = max(left_p.shape[0] - base_k, right_p.shape[0] - base_n)
        new_h = max(1, int(np.ceil(new_base + below)))
        new_w = left_p.shape[1] + 2 + right_p.shape[1]
        joined = np.full((new_h, new_w), 255, dtype=np.uint8)
        ly0 = max(0, int(round(new_base - base_k)))
        lh_c = min(left_p.shape[0], new_h - ly0)
        joined[ly0 : ly0 + lh_c, : left_p.shape[1]] = np.minimum(joined[ly0 : ly0 + lh_c, : left_p.shape[1]], left_p[:lh_c, :])
        ry0 = max(0, int(round(new_base - base_n)))
        rh_c = min(right_p.shape[0], new_h - ry0)
        rx_off = left_p.shape[1] + 2
        joined[ry0 : ry0 + rh_c, rx_off : rx_off + right_p.shape[1]] = np.minimum(joined[ry0 : ry0 + rh_c, rx_off : rx_off + right_p.shape[1]], right_p[:rh_c, :])
        tiles_k[-1] = (joined, new_base)
        tiles_n.pop(0)
        k += 1
    return line_entries


def _lanczos_resize(arr: np.ndarray, nw: int, nh: int) -> np.ndarray:
    if nw == arr.shape[1] and nh == arr.shape[0]:
        return arr
    mode = "RGB" if arr.ndim == 3 else "L"
    return np.array(PILImage.fromarray(arr, mode=mode).resize((nw, nh), PILImage.Resampling.LANCZOS))


def _layout_para_rows(item: dict, scale: float, space_px: int) -> tuple[list[list[tuple[np.ndarray, float]]], int]:
    all_tiles: list[tuple[np.ndarray, float]] = []
    for tile_pairs, _, _, _, _, _ in item["lines"]:
        for t, base_off in tile_pairs:
            nh = max(1, int(round(t.shape[0] * scale)))
            nw = max(1, int(round(t.shape[1] * scale)))
            adj_base = base_off * scale
            if nw > CW:
                sc = CW / float(nw)
                nw, nh, adj_base = CW, max(1, int(round(nh * sc))), adj_base * sc
            all_tiles.append((_lanczos_resize(t, nw, nh), adj_base))
    if not all_tiles:
        return [], 0

    indent_px = 42 if item.get("is_indented") else 0
    rows: list[list[tuple[np.ndarray, float]]] = []
    cur_row: list[tuple[np.ndarray, float]] = []
    cur_w = indent_px
    for tile, bo in all_tiles:
        tw = tile.shape[1]
        need = tw if not cur_row else (space_px + tw)
        if cur_row and cur_w + need > CW:
            rows.append(cur_row)
            cur_row, cur_w = [(tile, bo)], tw
        else:
            cur_row.append((tile, bo))
            cur_w += need
    if cur_row:
        rows.append(cur_row)

    total_h = 0
    for ri, row in enumerate(rows):
        max_ab = max(bo for _, bo in row)
        max_bl = max(max(0.0, t.shape[0] - bo) for t, bo in row)
        total_h += max(int(np.ceil(max_ab + max_bl)), 44) + (14 if ri + 1 < len(rows) else 0)
    return rows, total_h


def render_scan_chunk(
    input_pdf: str,
    output_pdf: str,
    meta_json_path: str,
    profile: BookProfile,
    start_page: int,
    end_page: int,
    color_mode: str = "auto",
    threads: int = 2,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    cv2.setNumThreads(max(1, int(threads)))
    register_all_fonts()
    is_zh = (profile.language == "zh")
    sans_font = FONT_REGISTRY["sans_zh"] if is_zh else FONT_REGISTRY["sans_en"]
    bold_sans = f"{sans_font}-Bold" if sans_font in ("ArialUni", "CJKSans") else "Helvetica-Bold"
    space_px = 4 if is_zh else 14

    doc = pymupdf.open(input_pdf)
    sp = max(1, start_page)
    ep = min(len(doc), end_page) if end_page > 0 else len(doc)
    n_scan = ep - sp + 1
    ocr = _create_bounded_ocr(threads=threads)

    fig_index: dict[str, list[tuple[np.ndarray, bool]]] = {}
    fig_pos: dict[str, tuple[int, float]] = {}
    all_items: list[dict] = []

    for offset, pno in enumerate(range(sp - 1, ep), start=1):
        if cancel_event and cancel_event.is_set():
            doc.close()
            raise RuntimeError("Cancelled by user")
        fmap, pitems, fpos = _extract_scan_page_blocks(doc[pno], pno, ocr, profile, color_mode)
        for k, imgs in fmap.items():
            fig_index.setdefault(k, []).extend(imgs)
            if k not in fig_pos and k in fpos:
                fig_pos[k] = fpos[k]
        all_items.extend(pitems)
        if on_progress and (offset % 2 == 0 or offset == n_scan):
            on_progress(offset / float(n_scan) * 0.80, f"切片识别 {offset}/{n_scan} 页 (PDF p.{pno + 1})")
    doc.close()

    # Merge cross-page paragraphs
    merged: list[dict] = []
    for curr in all_items:
        if merged:
            prev = merged[-1]
            if (
                prev["kind"] == "para" and curr["kind"] == "para"
                and (curr["page"] == prev["page"] + 1 or (curr["page"] == prev["page"] and curr.get("zone", 0) > prev.get("zone", 0)))
                and prev.get("ends_near_right", False) and curr.get("starts_flush_left", False) and not curr.get("is_indented", False)
            ):
                prev["lines"].extend(curr["lines"])
                for r in curr["refs"]:
                    if r not in prev["refs"]:
                        prev["refs"].append(r)
                prev["ends_near_right"] = curr["ends_near_right"]
                prev["is_incomplete_lead"] = curr["is_incomplete_lead"]
                prev["hint_txt"] = (prev["hint_txt"] + ("" if is_zh else " ") + curr["hint_txt"]).strip()
                continue
        merged.append(curr)
    all_items = merged

    globally_ref = {r for it in all_items for r in it.get("refs", []) if r in fig_index}
    for fid in fig_index:
        if fid not in globally_ref:
            fp, fz, fy = fig_pos.get(fid, (sp, 0, 99999.0))
            all_items.append({"kind": "standalone_fig", "fid": fid, "page": fp, "zone": fz, "y": fy})
    all_items.sort(key=lambda x: (x["page"], x.get("zone", 0), x.get("y", 0.0)))

    # Scale tiles
    in_back = False
    for it in all_items:
        if it["kind"] == "heading":
            if it["hint_txt"].upper() in ("DERIVATIONS", "EXERCISES", "PROBLEMS"):
                in_back = True
            elif it["hint_txt"].upper().startswith("CHAPTER"):
                in_back = False
            if not is_zh:
                it["lines"] = _rejoin_hyphens(it["lines"])
            it["rows"], it["px_h"] = _layout_para_rows(it, TILE_SCALE, space_px)
        elif it["kind"] == "para":
            if not is_zh:
                it["lines"] = _rejoin_hyphens(it["lines"])
            pscale = TILE_SCALE * (1.28 if it["hint_txt"].lstrip().startswith("*") else (1.13 if in_back else 1.0))
            it["rows"], it["px_h"] = _layout_para_rows(it, pscale, space_px)
        elif it["kind"] == "equation":
            g = it["gray"]
            eh, ew = g.shape
            dw, dh = int(round(ew * TILE_SCALE)), int(round(eh * TILE_SCALE))
            if dw > CW:
                s = CW / float(dw)
                dw, dh = CW, max(1, int(round(dh * s)))
            if dh > int(UH * 0.35):
                s = int(UH * 0.35) / float(dh)
                dw, dh = max(1, int(round(dw * s))), int(UH * 0.35)
            it["scaled_eq"] = _lanczos_resize(g, dw, dh)
            it["px_h"] = dh

    os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
    c = rl_canvas.Canvas(output_pdf, pagesize=(PAGE_W, PAGE_H))

    page_buf_gray = np.full((BUF_H, BUF_W), 255, dtype=np.uint8)
    page_buf_rgb: np.ndarray | None = None
    cur_y = M_TOP
    cur_figs_on_page: set[str] = set()
    emitted_figs: set[str] = set()
    vec_annotations: list[tuple[str, int, str]] = []
    synth_toc: list[list] = []
    orig_to_mobile: dict[int, int] = {}
    out_page_num = 0
    last_orig_p = None

    def ensure_rgb_buf():
        nonlocal page_buf_rgb
        if page_buf_rgb is None:
            page_buf_rgb = np.repeat(page_buf_gray[:, :, None], 3, axis=2)

    def flush_page():
        nonlocal page_buf_gray, page_buf_rgb, cur_y, cur_figs_on_page, vec_annotations, out_page_num
        has_ink = int((page_buf_gray < 210).sum()) >= 150
        if not has_ink and not vec_annotations:
            page_buf_gray = np.full((BUF_H, BUF_W), 255, dtype=np.uint8)
            page_buf_rgb = None
            cur_y = M_TOP
            cur_figs_on_page = set()
            vec_annotations = []
            return
        out_page_num += 1
        bio = io.BytesIO()
        if page_buf_rgb is not None:
            PILImage.fromarray(page_buf_rgb, mode="RGB").save(bio, format="PNG", optimize=True)
        else:
            PILImage.fromarray(quantize_16_gray(page_buf_gray), mode="L").save(bio, format="PNG", optimize=True)
        bio.seek(0)
        c.drawImage(ImageReader(bio), 0, 0, width=PAGE_W, height=PAGE_H)

        for kind_a, y_px, text_a in vec_annotations:
            y_pt = PAGE_H - (y_px / PX_PER_PT)
            if kind_a == "meta":
                c.setFont(sans_font, 8.5)
                c.setFillColor(HexColor("#64748B"))
                c.drawString(22.0, y_pt, text_a)
            elif kind_a == "figtag":
                c.setFont(bold_sans, 9.5)
                c.setFillColor(HexColor("#2563EB"))
                c.drawString(22.0, y_pt, text_a)

        c.showPage()
        page_buf_gray = np.full((BUF_H, BUF_W), 255, dtype=np.uint8)
        page_buf_rgb = None
        cur_y = M_TOP
        cur_figs_on_page = set()
        vec_annotations = []

    def draw_para_rows(item: dict):
        nonlocal cur_y
        indent_px = 42 if item.get("is_indented") else 0
        for ri, row in enumerate(item["rows"]):
            max_ab = max(bo for _, bo in row)
            max_bl = max(max(0.0, t.shape[0] - bo) for t, bo in row)
            row_h = max(int(np.ceil(max_ab + max_bl)), 44)
            if cur_y + row_h > BUF_H - M_BOT and cur_y > M_TOP + 20:
                flush_page()
            x_cur = MX + (indent_px if ri == 0 else 0)
            baseline_y = cur_y + max_ab
            for tile, bo in row:
                th, tw = tile.shape
                ty0 = max(0, int(round(baseline_y - bo)))
                ty1 = min(BUF_H, ty0 + th)
                sx1 = min(BUF_W, x_cur + tw)
                hc, wc = ty1 - ty0, sx1 - x_cur
                if hc > 0 and wc > 0:
                    page_buf_gray[ty0:ty1, x_cur:sx1] = np.minimum(page_buf_gray[ty0:ty1, x_cur:sx1], tile[:hc, :wc])
                    if page_buf_rgb is not None:
                        t_rgb = np.repeat(tile[:hc, :wc, None], 3, axis=2)
                        page_buf_rgb[ty0:ty1, x_cur:sx1] = np.minimum(page_buf_rgb[ty0:ty1, x_cur:sx1], t_rgb)
                x_cur += tw + space_px
            cur_y += row_h + 14
        cur_y += 10

    def prep_figs(fids: list[str], prefix_label: str):
        out = []
        base_sc = TILE_SCALE
        for fid in fids:
            for pi, (farr, is_col) in enumerate(fig_index[fid]):
                fh, fw = farr.shape[:2]
                dw = min(CW, int(round(fw * base_sc)))
                dh = max(1, int(round(dw * (fh / float(fw)))))
                if dh > int(UH * 0.55):
                    s = int(UH * 0.55) / float(dh)
                    dw, dh = max(1, int(round(dw * s))), int(UH * 0.55)
                if is_zh:
                    num_id = fid.replace("FIG:", "")
                    cont = " (续)" if len(fig_index[fid]) > 1 and pi > 0 else ""
                    tag = f"[{'关联图' if prefix_label else '图'} {num_id}{cont}]"
                else:
                    disp = fid.replace("FIG:", "Fig. ")
                    cont = " (Cont.)" if len(fig_index[fid]) > 1 and pi > 0 else ""
                    tag = f"[{prefix_label}Figure: {disp}{cont}]"
                out.append((fid, tag, farr, is_col, dw, dh))
        return out

    def draw_fig(fid: str, tag_txt: str, farr: np.ndarray, is_col: bool, dw: int, dh: int):
        nonlocal cur_y
        if cur_y + 34 + dh + 18 > BUF_H - M_BOT and cur_y > M_TOP + 20:
            flush_page()
        vec_annotations.append(("figtag", cur_y + 24, tag_txt))
        cur_y += 34
        scaled = _lanczos_resize(farr, dw, dh)
        xs = MX + max(0, (CW - dw) // 2)
        if is_col:
            ensure_rgb_buf()
            s_rgb = scaled if scaled.ndim == 3 else np.repeat(scaled[:, :, None], 3, axis=2)
            page_buf_rgb[cur_y : cur_y + dh, xs : xs + dw] = np.minimum(page_buf_rgb[cur_y : cur_y + dh, xs : xs + dw], s_rgb)
        else:
            s_g = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY) if scaled.ndim == 3 else scaled
            page_buf_gray[cur_y : cur_y + dh, xs : xs + dw] = np.minimum(page_buf_gray[cur_y : cur_y + dh, xs : xs + dw], s_g)
            if page_buf_rgb is not None:
                s_rgb = np.repeat(s_g[:, :, None], 3, axis=2)
                page_buf_rgb[cur_y : cur_y + dh, xs : xs + dw] = np.minimum(page_buf_rgb[cur_y : cur_y + dh, xs : xs + dw], s_rgb)
        cur_y += dh + 18
        cur_figs_on_page.add(fid)
        emitted_figs.add(fid)

    def mark_orig(orig_p: int):
        nonlocal cur_y, last_orig_p
        if orig_p != last_orig_p:
            vec_annotations.append(("meta", cur_y + 22, f"Scan PDF p.{orig_p}"))
            cur_y += 34
            last_orig_p = orig_p
            if orig_p not in orig_to_mobile:
                orig_to_mobile[orig_p] = out_page_num + 1

    i = 0
    while i < len(all_items):
        item = all_items[i]
        kind, orig_p = item["kind"], item["page"]
        meta_h = 34 if orig_p != last_orig_p else 0

        if kind == "heading":
            nxt_h = all_items[i + 1].get("px_h", 120) if i + 1 < len(all_items) else 0
            if cur_y + meta_h + item["px_h"] + 24 + min(nxt_h, int(UH * 0.45)) > BUF_H - M_BOT and cur_y > M_TOP + 20:
                flush_page()
            mark_orig(orig_p)
            ht = item["hint_txt"]
            if SEC_HEAD_RE.match(ht) or ZH_HEAD_RE.match(ht) or ht.upper() in ("DERIVATIONS", "EXERCISES", "PROBLEMS") or ht.upper().startswith(("CHAPTER", "APPENDIX")):
                lvl = 1 if ht.upper().startswith(("CHAPTER", "APPENDIX")) or ht.startswith("第") else 2
                synth_toc.append([lvl, ht[:90], out_page_num + 1])
            draw_para_rows(item)
            i += 1
            continue

        if kind == "standalone_fig":
            if item["fid"] in emitted_figs:
                i += 1
                continue
            figs = prep_figs([item["fid"]], "")
            if figs:
                if cur_y + meta_h + figs[0][5] + 52 > BUF_H - M_BOT and cur_y > M_TOP + 20:
                    flush_page()
                mark_orig(orig_p)
                for fid, tt, fimg, is_col, fd_w, fd_h in figs:
                    draw_fig(fid, tt, fimg, is_col, fd_w, fd_h)
            i += 1
            continue

        if kind == "equation":
            eq_img = item["scaled_eq"]
            eh, ew = eq_img.shape
            if cur_y + meta_h + eh + 24 > BUF_H - M_BOT and cur_y > M_TOP + 20:
                flush_page()
            mark_orig(orig_p)
            xs = MX + max(0, (CW - ew) // 2)
            cur_y += 8
            page_buf_gray[cur_y : cur_y + eh, xs : xs + ew] = np.minimum(page_buf_gray[cur_y : cur_y + eh, xs : xs + ew], eq_img)
            if page_buf_rgb is not None:
                page_buf_rgb[cur_y : cur_y + eh, xs : xs + ew] = np.minimum(page_buf_rgb[cur_y : cur_y + eh, xs : xs + ew], np.repeat(eq_img[:, :, None], 3, axis=2))
            cur_y += eh + 18
            i += 1
            continue

        need_h = meta_h + item["px_h"] + 24
        if item.get("is_incomplete_lead") and item["px_h"] < int(UH * 0.40) and i + 1 < len(all_items):
            nxt_it = all_items[i + 1]
            if nxt_it["kind"] in ("para", "equation") and nxt_it.get("px_h", 0) < int(UH * 0.50):
                need_h += nxt_it["px_h"] + 24
        if cur_y + need_h > BUF_H - M_BOT and cur_y > M_TOP + 20 and item["px_h"] <= int(UH * 0.90):
            flush_page()
        mark_orig(orig_p)
        draw_para_rows(item)

        refs = [r for r in item.get("refs", []) if r in fig_index and r not in emitted_figs]
        if refs:
            figs = prep_figs(refs, "Referenced ")
            tot_fh = sum(34 + x[5] + 18 for x in figs)
            avail_h = (BUF_H - M_BOT) - cur_y
            if len(figs) == 1 and tot_fh > avail_h >= int(0.65 * tot_fh):
                fid, tt, fimg, is_col, dw, dh = figs[0]
                sh = (avail_h - 56) / float(dh)
                if sh >= 0.65:
                    draw_fig(fid, tt, fimg, is_col, max(1, int(round(dw * sh))), max(1, int(round(dh * sh))))
                else:
                    draw_fig(fid, tt, fimg, is_col, dw, dh)
            else:
                for fid, tt, fimg, is_col, dw, dh in figs:
                    draw_fig(fid, tt, fimg, is_col, dw, dh)
        i += 1

    if cur_y > M_TOP + 10 or vec_annotations:
        flush_page()

    c.save()
    meta = {
        "pages": out_page_num,
        "orig_to_mobile": orig_to_mobile,
        "synth_toc": synth_toc,
        "figures": len(fig_index),
        "equations": sum(1 for it in all_items if it["kind"] == "equation"),
    }
    if meta_json_path:
        with open(meta_json_path, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False)
    if on_progress:
        on_progress(1.0, f"块完成 ({out_page_num} 页)")
    return meta


def convert_scan_pdf(
    input_pdf: str,
    output_pdf: str,
    profile: BookProfile,
    start_page: int = 1,
    end_page: int = 0,
    color_mode: str = "auto",
    workers: int = 0,
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    sp = max(1, start_page)
    ep = min(profile.total_pages, end_page) if end_page > 0 else profile.total_pages
    n_pages = ep - sp + 1

    doc = pymupdf.open(input_pdf)
    orig_toc = doc.get_toc()
    doc.close()

    if workers <= 0:
        workers = min(6, max(1, (os.cpu_count() or 4) // 4))

    # Small range or single worker -> direct execution with clean footer + TOC stamping
    if n_pages <= 32 or workers == 1:
        tmp_pdf = output_pdf + ".chunk.pdf"
        tmp_meta = output_pdf + ".chunk.json"
        meta = render_scan_chunk(
            input_pdf, tmp_pdf, tmp_meta, profile, sp, ep,
            color_mode=color_mode, threads=2, on_progress=on_progress, cancel_event=cancel_event,
        )
        os.replace(tmp_pdf, output_pdf)
        if os.path.exists(tmp_meta):
            os.remove(tmp_meta)
        orig_map = {int(k): int(v) for k, v in meta["orig_to_mobile"].items()}
        toc_final = remap_toc(orig_toc, orig_map, sp, ep) if len(orig_toc) >= 3 else meta["synth_toc"]
        book_name = os.path.splitext(os.path.basename(input_pdf))[0]
        stamp_footers_and_toc(output_pdf, toc_final, title=f"{book_name} (Mobile)")
        return {
            "engine": "scan",
            "output": output_pdf,
            "pages": meta["pages"],
            "size_mb": round(os.path.getsize(output_pdf) / (1024 * 1024), 2),
            "bookmarks": len(toc_final),
            "figures": meta["figures"],
            "equations": meta["equations"],
            "missing_glyphs": [],
        }

    # Parallel chunked build for large books with atomic checkpoints
    book_hash = hashlib.md5(f"{os.path.abspath(input_pdf)}:{sp}:{ep}:{color_mode}".encode("utf-8")).hexdigest()[:12]
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(output_pdf)), ".pdf2mobile_cache", book_hash)
    os.makedirs(cache_dir, exist_ok=True)

    # Split into ~30-36 page chunks
    chunk_size = 32
    chunks: list[tuple[int, int, int]] = []
    cur = sp
    cidx = 0
    while cur <= ep:
        c_end = min(ep, cur + chunk_size - 1)
        chunks.append((cidx, cur, c_end))
        cur = c_end + 1
        cidx += 1

    profile_path = os.path.join(cache_dir, "profile.json")
    with open(profile_path, "w", encoding="utf-8") as pf:
        json.dump(profile.__dict__, pf, ensure_ascii=False)

    done_chunks = 0
    lock = threading.Lock()

    def run_chunk_sub(c_id: int, cs: int, ce: int):
        nonlocal done_chunks
        if cancel_event and cancel_event.is_set():
            raise RuntimeError("Cancelled by user")
        out_c = os.path.join(cache_dir, f"chunk_{c_id:03d}.pdf")
        meta_c = os.path.join(cache_dir, f"chunk_{c_id:03d}.json")
        if os.path.exists(out_c) and os.path.exists(meta_c) and os.path.getsize(out_c) > 512:
            with lock:
                done_chunks += 1
                if on_progress:
                    on_progress(0.88 * (done_chunks / len(chunks)), f"复用缓存分片 {done_chunks}/{len(chunks)} (p.{cs}-{ce})")
            return

        tmp_c = out_c + ".tmp.pdf"
        tmp_m = meta_c + ".tmp.json"
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["NUMEXPR_NUM_THREADS"] = "2"
        cmd = [
            sys.executable, "-m", "pdf2mobile.cli",
            "--scan-chunk-worker",
            "--input", input_pdf,
            "--output", tmp_c,
            "--meta-json", tmp_m,
            "--profile-json", profile_path,
            "--start", str(cs),
            "--end", str(ce),
            "--color", color_mode,
        ]
        # Run from parent of pdf2mobile package so `-m pdf2mobile.cli` resolves cleanly
        pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        proc = subprocess.run(cmd, env=env, cwd=pkg_parent, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Chunk {c_id} (p.{cs}-{ce}) failed:\n{proc.stderr[-1500:]}")
        os.replace(tmp_c, out_c)
        os.replace(tmp_m, meta_c)
        with lock:
            done_chunks += 1
            if on_progress:
                on_progress(0.88 * (done_chunks / len(chunks)), f"完成分片 {done_chunks}/{len(chunks)} (p.{cs}-{ce})")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_chunk_sub, cid, cs, ce) for cid, cs, ce in chunks]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    if on_progress:
        on_progress(0.92, "正在合并全部章节与重映射目录...")

    merged = pymupdf.open()
    global_map: dict[int, int] = {}
    global_synth_toc: list[list] = []
    tot_figs, tot_eqs = 0, 0
    for cid, _, _ in chunks:
        c_pdf = os.path.join(cache_dir, f"chunk_{cid:03d}.pdf")
        c_meta = os.path.join(cache_dir, f"chunk_{cid:03d}.json")
        with open(c_meta, "r", encoding="utf-8") as mf:
            md = json.load(mf)
        offset = len(merged)
        cdoc = pymupdf.open(c_pdf)
        merged.insert_pdf(cdoc)
        cdoc.close()
        for k, v in md["orig_to_mobile"].items():
            global_map[int(k)] = int(v) + offset
        for lvl, tt, pno in md["synth_toc"]:
            global_synth_toc.append([lvl, tt, int(pno) + offset])
        tot_figs += int(md["figures"])
        tot_eqs += int(md["equations"])

    os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
    tmp_out = output_pdf + ".tmp"
    merged.save(tmp_out, garbage=4, deflate=True)
    total_mob = len(merged)
    merged.close()
    os.replace(tmp_out, output_pdf)

    toc_final = remap_toc(orig_toc, global_map, sp, ep) if len(orig_toc) >= 3 else global_synth_toc
    book_name = os.path.splitext(os.path.basename(input_pdf))[0]
    stamp_footers_and_toc(output_pdf, toc_final, title=f"{book_name} (Mobile)")

    try:
        shutil.rmtree(cache_dir, ignore_errors=True)
    except Exception:
        pass

    if on_progress:
        on_progress(1.0, f"全书完成 ({total_mob} 页)")

    return {
        "engine": "scan",
        "output": output_pdf,
        "pages": total_mob,
        "size_mb": round(os.path.getsize(output_pdf) / (1024 * 1024), 2),
        "bookmarks": len(toc_final),
        "figures": tot_figs,
        "equations": tot_eqs,
        "missing_glyphs": [],
    }
