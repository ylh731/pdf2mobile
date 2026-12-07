#!/usr/bin/env python3
"""
Automatic Book Profiler for pdf2mobile.
Inspects a handful of interior pages to determine:
- pdf_type: 'native' vs 'scan' (correctly treating OCR-layered full-page image scans as 'scan')
- language: 'en' vs 'zh'
- layout: 'single' vs 'two_col' vs 'sidenote' (with odd/even gutter coordinates)
- has_color: whether interior pages contain non-grayscale illustrations/photos
- toc_count: number of existing PDF outline entries
"""

from dataclasses import dataclass
import os
import re

import cv2
import numpy as np
import pymupdf


@dataclass
class BookProfile:
    path: str
    total_pages: int
    pdf_type: str        # "native" | "scan"
    has_hidden_ocr: bool
    language: str        # "en" | "zh"
    layout: str          # "single" | "two_col" | "sidenote"
    odd_gutter_ratio: float   # x / W on odd book pages (1,3,5...)
    even_gutter_ratio: float  # x / W on even book pages (2,4,6...)
    odd_parity_mod: int       # (pdf_page_1based % 2) for odd-numbered book pages
    body_font_size: float
    has_color: bool
    toc_count: int
    content_start_page: int


def _cjk_latin_counts(text: str) -> tuple[int, int]:
    zh = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    en = sum(1 for c in text if c.isascii() and c.isalpha())
    return zh, en


def _detect_native_layout(doc: pymupdf.Document, sample_indices: list[int]) -> tuple[str, float, float, int, float]:
    """
    Analyze native text line x-distributions across odd & even pages to distinguish
    'single', 'two_col', and alternating 'sidenote' (Oxford Master Series style).
    """
    odd_lines: list[tuple[float, float]] = []   # (x0/W, x1/W) for pno%2==1 (1-based odd? check both parities)
    even_lines: list[tuple[float, float]] = []
    two_col_votes = 0
    sidenote_par_votes = {0: 0, 1: 0}
    font_sizes: list[float] = []

    for pno in sample_indices:
        p = doc[pno]
        W, H = p.rect.width, p.rect.height
        if W <= 0 or H <= 0:
            continue
        d = p.get_text("dict")
        # Collect body-area text spans (skip running header/footer)
        page_spans: list[tuple[float, float]] = []
        for b in d["blocks"]:
            if b["type"] != 0:
                continue
            for ln in b["lines"]:
                for s in ln["spans"]:
                    if not s["text"].strip():
                        continue
                    y0 = s["bbox"][1]
                    if y0 < 0.065 * H or y0 > 0.94 * H:
                        continue
                    x0r = max(0.0, min(1.0, s["bbox"][0] / W))
                    x1r = max(0.0, min(1.0, s["bbox"][2] / W))
                    if x1r > x0r:
                        page_spans.append((x0r, x1r))
                    if 7.5 <= s["size"] <= 20.0:
                        w_cnt = min(15, max(1, len(s["text"].strip())))
                        font_sizes.extend([round(s["size"], 1)] * w_cnt)
        if len(page_spans) < 12:
            continue

        bins = np.zeros(100, dtype=np.int32)
        for x0r, x1r in page_spans:
            b0 = max(0, min(99, int(x0r * 100)))
            b1 = max(0, min(99, int(x1r * 100)))
            bins[b0 : b1 + 1] += 1

        # 1. Check symmetric two-column gutter near center [44..56]
        left_mass = int(bins[8:42].sum())
        right_mass = int(bins[58:92].sum())
        mid_min = int(bins[45:55].min())
        total_mass = max(1, int(bins.sum()))
        if left_mass >= 0.22 * total_mass and right_mass >= 0.22 * total_mass and mid_min <= max(1, 0.03 * bins.max()):
            # Verify few spans actually cross x=0.50
            crossing = sum(1 for x0r, x1r in page_spans if x0r < 0.45 and x1r > 0.55)
            if crossing <= 0.12 * len(page_spans):
                two_col_votes += 1

        # 2. Check sidenote gutter on right [62..74] or left [26..38]
        p1_mod = (pno + 1) % 2
        if p1_mod == 1:
            odd_lines.extend(page_spans)
        else:
            even_lines.extend(page_spans)

        # Right-margin sidenote check (main left, margin right)
        cross_right = sum(1 for x0r, x1r in page_spans if x0r < 0.62 and x1r > 0.68)
        has_right_mar = sum(1 for x0r, _ in page_spans if x0r >= 0.66) >= 3
        has_left_main = sum(1 for x0r, x1r in page_spans if x0r < 0.60 and x1r <= 0.67) >= 8
        # Left-margin sidenote check (margin left, main right)
        cross_left = sum(1 for x0r, x1r in page_spans if x0r < 0.32 and x1r > 0.38)
        has_left_mar = sum(1 for _, x1r in page_spans if x1r <= 0.35) >= 3
        has_right_main = sum(1 for x0r, x1r in page_spans if x0r >= 0.33 and x1r > 0.40) >= 8

        if has_right_mar and has_left_main and cross_right <= 0.12 * len(page_spans):
            sidenote_par_votes[p1_mod] += 1
        elif has_left_mar and has_right_main and cross_left <= 0.12 * len(page_spans):
            # Track mirror match
            sidenote_par_votes[p1_mod] += 1

    med_font = float(np.median(font_sizes)) if font_sizes else 10.0

    if two_col_votes >= max(2, int(0.45 * len(sample_indices))):
        return "two_col", 0.50, 0.50, 0, med_font

    # Check mirror sidenote pattern between p1%2==0 and p1%2==1
    def best_gutter(spans_list: list[tuple[float, float]], lo: float, hi: float) -> tuple[float, float]:
        if len(spans_list) < 20:
            return 0.0, 999.0
        best_r, best_cross = (lo + hi) * 0.5, 999.0
        for r in np.linspace(lo, hi, 25):
            c = sum(1 for x0r, x1r in spans_list if x0r < r - 0.015 and x1r > r + 0.015) / float(len(spans_list))
            left_n = sum(1 for x0r, x1r in spans_list if x1r <= r + 0.01)
            right_n = sum(1 for x0r, x1r in spans_list if x0r >= r - 0.01)
            if left_n >= 0.08 * len(spans_list) and right_n >= 0.08 * len(spans_list) and c < best_cross:
                best_cross = c
                best_r = float(r)
        return best_r, best_cross

    g_even_r, c_even_r = best_gutter(even_lines, 0.58, 0.74)
    g_odd_l, c_odd_l = best_gutter(odd_lines, 0.26, 0.42)
    g_odd_r, c_odd_r = best_gutter(odd_lines, 0.58, 0.74)
    g_even_l, c_even_l = best_gutter(even_lines, 0.26, 0.42)

    if c_even_r < 0.12 and c_odd_l < 0.12:
        # e.g. Foot: pdf_p%2==0 has main on left (gutter ~0.66), pdf_p%2==1 has main on right (gutter ~0.34)
        return "sidenote", g_even_r, g_odd_l, 0, med_font
    if c_odd_r < 0.12 and c_even_l < 0.12:
        return "sidenote", g_odd_r, g_even_l, 1, med_font

    return "single", 0.50, 0.50, 0, med_font


def _detect_scan_layout(doc: pymupdf.Document, sample_indices: list[int]) -> str:
    """Detect whether scanned book pages are predominantly two-column or single-column."""
    two_col_votes = 0
    valid = 0
    for pno in sample_indices:
        p = doc[pno]
        clip = pymupdf.Rect(0, p.rect.height * 0.15, p.rect.width, p.rect.height * 0.85)
        pix = p.get_pixmap(clip=clip, dpi=72, alpha=False)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).mean(axis=2)
        dark = (gray < 185).astype(np.int32)
        col_sum = dark.sum(axis=0)
        W = len(col_sum)
        if W < 80 or col_sum.sum() < 200:
            continue
        valid += 1
        left_ink = int(col_sum[int(0.06 * W) : int(0.44 * W)].sum())
        right_ink = int(col_sum[int(0.56 * W) : int(0.94 * W)].sum())
        center = col_sum[int(0.45 * W) : int(0.55 * W)]
        # Count contiguous near-empty center columns (<= 1.5% of strip height)
        empty_thresh = max(2, int(0.015 * pix.height))
        zero_run = 0
        max_run = 0
        for v in center:
            if v <= empty_thresh:
                zero_run += 1
                max_run = max(max_run, zero_run)
            else:
                zero_run = 0
        if left_ink >= 0.22 * col_sum.sum() and right_ink >= 0.22 * col_sum.sum() and max_run >= max(4, int(0.015 * W)):
            two_col_votes += 1

    if valid >= 3 and two_col_votes >= max(2, int(0.45 * valid)):
        return "two_col"
    return "single"


def _detect_language_from_ocr(doc: pymupdf.Document, sample_indices: list[int], filename: str) -> str:
    # Fast filename check only as tie-breaker after quick 2-page OCR
    try:
        from rapidocr_onnxruntime import RapidOCR
        import rapidocr_onnxruntime.utils as _ro_utils
        _orig_so = _ro_utils.SessionOptions
        def _fast_so():
            so = _orig_so()
            so.intra_op_num_threads = 2
            so.inter_op_num_threads = 1
            return so
        _ro_utils.SessionOptions = _fast_so
        ocr = RapidOCR(use_angle_cls=False)
        zh_tot, en_tot = 0, 0
        for pno in sample_indices[:2]:
            pix = doc[pno].get_pixmap(dpi=65, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
            res, _ = ocr(img)
            if res:
                txt = " ".join(r[1] for r in res)
                zh, en = _cjk_latin_counts(txt)
                zh_tot += zh
                en_tot += en
        if zh_tot >= 15 and zh_tot >= en_tot * 0.15:
            return "zh"
        if en_tot >= 30:
            return "en"
    except Exception:
        pass
    zh_fn, _ = _cjk_latin_counts(os.path.basename(filename))
    return "zh" if zh_fn >= 2 else "en"


def _estimate_content_start(doc: pymupdf.Document, toc: list[list], total_pages: int) -> int:
    if toc:
        for lvl, title, pno in toc:
            if int(lvl) == 1 and re.search(r"(?:chapter|part|第\s*[一二三四五六七八九十0-9]+\s*章|^1[\s.:])", str(title), re.I):
                if 1 <= int(pno) <= total_pages:
                    return int(pno)
    return 1


def profile_pdf(pdf_path: str, sample_count: int = 12) -> BookProfile:
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    toc = doc.get_toc()
    toc_count = len(toc)

    lo = min(total_pages - 1, max(1, int(total_pages * 0.10)))
    hi = min(total_pages - 1, max(lo + 1, int(total_pages * 0.85)))
    raw_idxs = sorted({int(x) for x in np.linspace(lo, hi, min(sample_count, max(1, hi - lo + 1)))})
    # Ensure mix of both parities
    sample_indices = raw_idxs[:sample_count]

    txt_lens: list[int] = []
    raster_covs: list[float] = []
    zh_total = 0
    en_total = 0
    color_votes = 0

    for pno in sample_indices:
        p = doc[pno]
        area = max(1.0, p.rect.width * p.rect.height)
        t = p.get_text("text").strip()
        txt_lens.append(len(t))
        zh, en = _cjk_latin_counts(t)
        zh_total += zh
        en_total += en

        imgs = p.get_image_info()
        cov = sum((pymupdf.Rect(im["bbox"]) & p.rect).get_area() for im in imgs) / area
        raster_covs.append(min(1.5, cov))

        # Quick low-res color check
        pix = p.get_pixmap(dpi=48, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        c_ratio = float(np.count_nonzero((hsv[:, :, 1] > 40) & (hsv[:, :, 2] > 40))) / max(1, hsv.shape[0] * hsv.shape[1])
        if c_ratio >= 0.005:
            color_votes += 1

    med_txt = float(np.median(txt_lens)) if txt_lens else 0.0
    med_cov = float(np.median(raster_covs)) if raster_covs else 0.0

    # Critical distinction: PDFs with full-page raster images + hidden OCR layer MUST go to scan engine!
    is_scan = (med_txt < 100.0) or (med_cov >= 0.65)
    pdf_type = "scan" if is_scan else "native"
    has_hidden_ocr = is_scan and (med_txt >= 100.0)

    if med_txt >= 80.0 and (zh_total + en_total) >= 50:
        language = "zh" if (zh_total / max(1, zh_total + en_total)) >= 0.15 else "en"
    else:
        language = _detect_language_from_ocr(doc, sample_indices, pdf_path)

    if pdf_type == "native":
        layout, odd_g, even_g, odd_mod, med_fs = _detect_native_layout(doc, sample_indices)
    else:
        layout = _detect_scan_layout(doc, sample_indices)
        odd_g, even_g, odd_mod, med_fs = 0.50, 0.50, 0, 10.0

    has_color = color_votes >= 1
    content_start = _estimate_content_start(doc, toc, total_pages)
    doc.close()

    return BookProfile(
        path=pdf_path,
        total_pages=total_pages,
        pdf_type=pdf_type,
        has_hidden_ocr=has_hidden_ocr,
        language=language,
        layout=layout,
        odd_gutter_ratio=odd_g,
        even_gutter_ratio=even_g,
        odd_parity_mod=odd_mod,
        body_font_size=med_fs,
        has_color=has_color,
        toc_count=toc_count,
        content_start_page=content_start,
    )
