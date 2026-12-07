#!/usr/bin/env python3
"""
Shared utilities for pdf2mobile:
- Unicode & CJK font registration + exact glyph cmap lookup + zero-missing-glyph fallback
- Smart color detection (HSV saturation) and 16-level grayscale / RGB PNG encoding
- High-DPI equation & diagram cropping + horizontal whitespace compaction
- Universal LaTeX/CJK text normalization & TOC bookmark remapping
"""

import io
import os
import re
import xml.sax.saxutils as saxutils

import cv2
import numpy as np
import pymupdf
from PIL import Image as PILImage
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable

PAGE_W = 390.0
PAGE_H = 680.0
MARGIN_X = 22.0
MARGIN_TOP = 22.0
MARGIN_BOTTOM = 26.0
CONTENT_W = PAGE_W - 2 * MARGIN_X  # 346.0 pt

FIG_DPI = 260
EQ_DPI = 260

_FONTS_INITIALIZED = False
FONT_REGISTRY: dict[str, str] = {
    "body_en": "Times-Roman",
    "sans_en": "Helvetica",
    "body_zh": "Times-Roman",
    "sans_zh": "Helvetica",
    "sym": "",
}
CMAPS: dict[str, set[int]] = {}
MISSING_GLYPHS: set[str] = set()


def _try_register_ttf(name: str, path: str, subfont: int | None = None) -> bool:
    if not os.path.exists(path):
        return False
    try:
        if subfont is not None:
            pdfmetrics.registerFont(TTFont(name, path, subfontIndex=subfont))
        else:
            pdfmetrics.registerFont(TTFont(name, path))
        CMAPS[name] = set(pdfmetrics.getFont(name).face.charToGlyph.keys())
        return True
    except Exception:
        return False


def register_all_fonts() -> dict[str, str]:
    """Register English serif/sans, CJK serif/sans, and symbol fallback fonts once."""
    global _FONTS_INITIALIZED
    if _FONTS_INITIALIZED:
        return dict(FONT_REGISTRY)

    fdir = r"C:\Windows\Fonts"

    # 1. English Serif (Times New Roman)
    if all(
        _try_register_ttf(n, os.path.join(fdir, fn))
        for n, fn in [
            ("TimesUni", "times.ttf"),
            ("TimesUni-Bold", "timesbd.ttf"),
            ("TimesUni-Italic", "timesi.ttf"),
            ("TimesUni-BoldItalic", "timesbi.ttf"),
        ]
    ):
        registerFontFamily(
            "TimesUni",
            normal="TimesUni",
            bold="TimesUni-Bold",
            italic="TimesUni-Italic",
            boldItalic="TimesUni-BoldItalic",
        )
        FONT_REGISTRY["body_en"] = "TimesUni"

    # 2. English Sans (Arial)
    if all(
        _try_register_ttf(n, os.path.join(fdir, fn))
        for n, fn in [
            ("ArialUni", "arial.ttf"),
            ("ArialUni-Bold", "arialbd.ttf"),
            ("ArialUni-Italic", "ariali.ttf"),
            ("ArialUni-BoldItalic", "arialbi.ttf"),
        ]
    ):
        registerFontFamily(
            "ArialUni",
            normal="ArialUni",
            bold="ArialUni-Bold",
            italic="ArialUni-Italic",
            boldItalic="ArialUni-BoldItalic",
        )
        FONT_REGISTRY["sans_en"] = "ArialUni"

    # 3. Symbol fallback (Segoe UI Symbol)
    if _try_register_ttf("SegoeSym", os.path.join(fdir, "seguisym.ttf")):
        registerFontFamily("SegoeSym", normal="SegoeSym", bold="SegoeSym", italic="SegoeSym", boldItalic="SegoeSym")
        FONT_REGISTRY["sym"] = "SegoeSym"

    # 4. Chinese Serif/Body (SimSun / fallback YaHei) + Chinese Sans/Headings (Microsoft YaHei / SimHei)
    cjk_sans_ok = _try_register_ttf("CJKSans", os.path.join(fdir, "msyh.ttc"), subfont=0)
    if cjk_sans_ok:
        bold_ok = _try_register_ttf("CJKSans-Bold", os.path.join(fdir, "msyhbd.ttc"), subfont=0)
        if not bold_ok:
            bold_ok = _try_register_ttf("CJKSans-Bold", os.path.join(fdir, "simhei.ttf"))
        registerFontFamily(
            "CJKSans",
            normal="CJKSans",
            bold="CJKSans-Bold" if bold_ok else "CJKSans",
            italic="CJKSans",
            boldItalic="CJKSans-Bold" if bold_ok else "CJKSans",
        )
        FONT_REGISTRY["sans_zh"] = "CJKSans"
    elif _try_register_ttf("CJKSans", os.path.join(fdir, "simhei.ttf")):
        registerFontFamily("CJKSans", normal="CJKSans", bold="CJKSans", italic="CJKSans", boldItalic="CJKSans")
        FONT_REGISTRY["sans_zh"] = "CJKSans"

    cjk_body_ok = _try_register_ttf("CJKBody", os.path.join(fdir, "simsun.ttc"), subfont=0)
    if cjk_body_ok:
        bold_b = _try_register_ttf("CJKBody-Bold", os.path.join(fdir, "simhei.ttf"))
        italic_b = _try_register_ttf("CJKBody-Italic", os.path.join(fdir, "simkai.ttf"))
        registerFontFamily(
            "CJKBody",
            normal="CJKBody",
            bold="CJKBody-Bold" if bold_b else "CJKBody",
            italic="CJKBody-Italic" if italic_b else "CJKBody",
            boldItalic="CJKBody-Bold" if bold_b else "CJKBody",
        )
        FONT_REGISTRY["body_zh"] = "CJKBody"
    elif FONT_REGISTRY["sans_zh"] != "Helvetica":
        FONT_REGISTRY["body_zh"] = FONT_REGISTRY["sans_zh"]

    _FONTS_INITIALIZED = True
    return dict(FONT_REGISTRY)


def normalize_latex_str(text: str) -> str:
    rep = {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ϵ": "ε",
        "∆": "Δ",
        "Ω": "Ω",
        "\u00a0": " ",
        "\uf020": " ",
    }
    for k, v in rep.items():
        if k in text:
            text = text.replace(k, v)
    text = re.sub(r"\u0338\s*=", "≠", text)
    text = re.sub(r"=\s*\u0338", "≠", text)
    umlaut = {"o": "ö", "a": "ä", "u": "ü", "O": "Ö", "A": "Ä", "U": "Ü", "e": "ë", "i": "ï"}
    acute = {"e": "é", "a": "á", "o": "ó", "u": "ú", "i": "í", "E": "É"}
    grave = {"e": "è", "a": "à", "o": "ò", "u": "ù", "i": "ì"}
    for k, v in umlaut.items():
        text = text.replace("¨" + k, v)
    for k, v in acute.items():
        text = text.replace("´" + k, v)
    for k, v in grave.items():
        text = text.replace("`" + k, v)
    text = re.sub(r"˜([A-Za-zα-ωΑ-Ω])", lambda m: m.group(1) + "\u0303", text)
    text = re.sub(r"ˆ([A-Za-z])", lambda m: m.group(1) + "\u0302", text)
    return text


def escape_with_fallback(text: str, prefer_cjk: bool = False) -> str:
    """Escape XML chars and dynamically wrap unsupported glyphs with fallback font tags."""
    if not text:
        return ""
    register_all_fonts()
    primary = FONT_REGISTRY["body_zh"] if prefer_cjk else FONT_REGISTRY["body_en"]
    primary_cmap = CMAPS.get(primary, set())
    cjk_name = FONT_REGISTRY["body_zh"]
    cjk_cmap = CMAPS.get(cjk_name, set())
    en_name = FONT_REGISTRY["body_en"]
    en_cmap = CMAPS.get(en_name, set())
    sym_name = FONT_REGISTRY["sym"]
    sym_cmap = CMAPS.get(sym_name, set())

    out: list[str] = []
    cur_fb: str | None = None
    buf: list[str] = []

    def flush():
        nonlocal cur_fb
        if not buf:
            return
        s = saxutils.escape("".join(buf))
        if cur_fb:
            out.append(f'<font name="{cur_fb}">{s}</font>')
        else:
            out.append(s)
        buf.clear()
        cur_fb = None

    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\t"):
            continue
        target_fb: str | None = None
        if not primary_cmap or code in primary_cmap:
            target_fb = None
        elif prefer_cjk and en_cmap and code in en_cmap:
            target_fb = en_name
        elif (not prefer_cjk) and cjk_cmap and code in cjk_cmap:
            target_fb = cjk_name
        elif sym_cmap and code in sym_cmap:
            target_fb = sym_name
        else:
            MISSING_GLYPHS.add(f"{ch!r}(U+{code:04X})")
            target_fb = None

        if target_fb != cur_fb:
            flush()
            cur_fb = target_fb
        buf.append(ch)
    flush()
    return "".join(out)


def is_colorful_rgb(rgb_arr: np.ndarray) -> bool:
    """Detect genuine color pixels vs scanned paper tint / grayscale monochrome."""
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] < 3:
        return False
    h, w = rgb_arr.shape[:2]
    # Fast downsample if huge
    if max(h, w) > 500:
        s = 500.0 / max(h, w)
        rgb_small = cv2.resize(rgb_arr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    else:
        rgb_small = rgb_arr
    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
    # Meaningful colored ink: saturation > 35 and brightness > 40 and not near-white
    colored = (hsv[:, :, 1] > 35) & (hsv[:, :, 2] > 40)
    ratio = float(np.count_nonzero(colored)) / max(1, hsv.shape[0] * hsv.shape[1])
    return ratio >= 0.0035


def quantize_16_gray(gray: np.ndarray) -> np.ndarray:
    return (((gray.astype(np.uint16) * 15 + 127) // 255) * 17).astype(np.uint8)


def encode_smart_png(rgb_arr: np.ndarray, color_mode: str = "auto") -> tuple[bytes, bool]:
    """
    Encode figure/image as full RGB when colorful (and color_mode != 'gray'),
    or compact 16-level grayscale PNG when monochrome.
    """
    use_color = (color_mode == "color") or (color_mode == "auto" and is_colorful_rgb(rgb_arr))
    bio = io.BytesIO()
    if use_color:
        PILImage.fromarray(rgb_arr, mode="RGB").save(bio, format="PNG", optimize=True)
        return bio.getvalue(), True
    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY) if rgb_arr.ndim == 3 else rgb_arr
    q = quantize_16_gray(gray)
    PILImage.fromarray(q, mode="L").save(bio, format="PNG", optimize=True)
    return bio.getvalue(), False


def trim_white_rgb(
    pix: pymupdf.Pixmap,
    clip: pymupdf.Rect | None = None,
    mask_rects: list[pymupdf.Rect] | None = None,
    dpi: int = FIG_DPI,
    pad: int = 8,
    min_dim: int = 16,
    color_mode: str = "auto",
) -> tuple[bytes, int, int, bool] | None:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    if clip is not None and mask_rects:
        scale = dpi / 72.0
        for mr in mask_rects:
            inter = mr & clip
            if not inter.is_empty:
                mx0 = max(0, int(np.floor((inter.x0 - clip.x0) * scale)) - 1)
                my0 = max(0, int(np.floor((inter.y0 - clip.y0) * scale)) - 1)
                mx1 = min(pix.width, int(np.ceil((inter.x1 - clip.x0) * scale)) + 1)
                my1 = min(pix.height, int(np.ceil((inter.y1 - clip.y0) * scale)) + 1)
                arr[my0:my1, mx0:mx1, :] = 255

    mask = np.any(arr < 245, axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(pix.height, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(pix.width, int(xs.max()) + pad + 1)
    crop = arr[y0:y1, x0:x1]
    if crop.shape[0] < min_dim or crop.shape[1] < min_dim:
        return None
    img_bytes, is_col = encode_smart_png(crop, color_mode=color_mode)
    return img_bytes, crop.shape[1], crop.shape[0], is_col


def compact_eq_rgb(
    pix: pymupdf.Pixmap,
    clip: pymupdf.Rect | None = None,
    mask_rects: list[pymupdf.Rect] | None = None,
    gap_thresh: int = 95,
    keep_gap: int = 44,
    color_mode: str = "auto",
) -> tuple[bytes, int, int] | None:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    if clip is not None and mask_rects:
        scale = EQ_DPI / 72.0
        for mr in mask_rects:
            inter = mr & clip
            if not inter.is_empty:
                mx0 = max(0, int(np.floor((inter.x0 - clip.x0) * scale)) - 1)
                my0 = max(0, int(np.floor((inter.y0 - clip.y0) * scale)) - 1)
                mx1 = min(pix.width, int(np.ceil((inter.x1 - clip.x0) * scale)) + 1)
                my1 = min(pix.height, int(np.ceil((inter.y1 - clip.y0) * scale)) + 1)
                arr[my0:my1, mx0:mx1, :] = 255

    mask = np.any(arr < 242, axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None
    y0 = max(0, int(ys.min()) - 6)
    y1 = min(pix.height, int(ys.max()) + 7)
    x0 = max(0, int(xs.min()) - 6)
    x1 = min(pix.width, int(xs.max()) + 7)
    sub = arr[y0:y1, x0:x1]

    col_ink = np.any(sub < 242, axis=2).sum(axis=0)
    H, W, _ = sub.shape
    chunks: list[np.ndarray] = []
    x = 0
    while x < W:
        if col_ink[x] == 0:
            x_end = x + 1
            while x_end < W and col_ink[x_end] == 0:
                x_end += 1
            if x > 0 and x_end < W and (x_end - x) > gap_thresh:
                chunks.append(np.full((H, keep_gap, 3), 255, dtype=np.uint8))
            else:
                chunks.append(sub[:, x:x_end])
            x = x_end
        else:
            x_end = x + 1
            while x_end < W and col_ink[x_end] > 0:
                x_end += 1
            chunks.append(sub[:, x:x_end])
            x = x_end
    final = np.concatenate(chunks, axis=1) if chunks else sub
    img_bytes, _ = encode_smart_png(final, color_mode=color_mode)
    return img_bytes, final.shape[1], final.shape[0]


def stamp_footers_and_toc(pdf_path: str, toc_entries: list[list], title: str = "") -> None:
    """Stamp clean centered global page footers and attach remapped PDF outline entries."""
    doc = pymupdf.open(pdf_path)
    arial_path = r"C:\Windows\Fonts\arial.ttf"
    use_arial = os.path.exists(arial_path)
    font_name = "arial" if use_arial else "helv"
    font_file = arial_path if use_arial else None

    for idx in range(len(doc)):
        page = doc[idx]
        label = f"— {idx + 1} —" if use_arial else f"- {idx + 1} -"
        page.insert_textbox(
            pymupdf.Rect(0, PAGE_H - 22.0, PAGE_W, PAGE_H - 3.0),
            label,
            fontsize=8.5,
            fontname=font_name,
            fontfile=font_file,
            color=(0.48, 0.53, 0.60),
            align=pymupdf.TEXT_ALIGN_CENTER,
        )

    if toc_entries:
        # Clamp levels so PyMuPDF never raises on skipped hierarchy levels (must start at 1, max step +1)
        clean_toc: list[list] = []
        prev_lvl = 0
        total_p = len(doc)
        for lvl, bm_title, pno in toc_entries:
            l_clamped = max(1, min(int(lvl), prev_lvl + 1 if prev_lvl > 0 else 1))
            p_clamped = max(1, min(total_p, int(pno)))
            t_clean = re.sub(r"\s+", " ", str(bm_title)).strip()[:120] or f"Section p.{p_clamped}"
            clean_toc.append([l_clamped, t_clean, p_clamped])
            prev_lvl = l_clamped
        doc.set_toc(clean_toc)

    if title:
        doc.set_metadata({"title": title})

    tmp = pdf_path + ".tmp"
    doc.save(tmp, garbage=4, deflate=True)
    doc.close()
    os.replace(tmp, pdf_path)


def remap_toc(orig_toc: list[list], orig_to_mobile: dict[int, int], start_page: int, end_page: int) -> list[list]:
    """Remap original PDF TOC bookmarks onto output mobile page numbers."""
    if not orig_toc or not orig_to_mobile:
        return []
    known_orig = sorted(orig_to_mobile.keys())
    out: list[list] = []
    for item in orig_toc:
        lvl, title, pno = int(item[0]), item[1], int(item[2])
        if pno < start_page or pno > end_page:
            continue
        if pno in orig_to_mobile:
            mob_p = orig_to_mobile[pno]
        else:
            # Nearest following mapped page, or last preceding mapped page
            later = [k for k in known_orig if k >= pno]
            if later:
                mob_p = orig_to_mobile[later[0]]
            else:
                earlier = [k for k in known_orig if k < pno]
                mob_p = orig_to_mobile[earlier[-1]] if earlier else 1
        out.append([lvl, title, mob_p])
    return out


class BookmarkFlowable(Flowable):
    def __init__(self, key: str, title: str, level: int, seen: set[str]):
        super().__init__()
        self.key = key
        self.title = title
        self.level = level
        self.seen = seen
        self.width = 0
        self.height = 0

    def draw(self):
        if self.key not in self.seen:
            self.seen.add(self.key)
            self.canv.bookmarkPage(self.key)
            self.canv.addOutlineEntry(self.title, self.key, level=self.level, closed=(self.level == 0))


class PageMapFlowable(Flowable):
    """Records the first mobile page number each original PDF page lands on."""
    def __init__(self, orig_page: int, mapping: dict[int, int]):
        super().__init__()
        self.orig_page = orig_page
        self.mapping = mapping
        self.width = 0
        self.height = 0

    def draw(self):
        if self.orig_page not in self.mapping:
            self.mapping[self.orig_page] = int(self.canv.getPageNumber())
