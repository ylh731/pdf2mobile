#!/usr/bin/env python3
"""
Universal Native Vector Reflow Engine for pdf2mobile.
Handles English & Chinese native PDFs across single-column, two-column, and
alternating sidenote layouts, with automatic 260-DPI vector cropping for display
equations, figures, tables, and any unseen non-Unicode custom math font lines.
"""

import io
import os
import re
import threading
import xml.sax.saxutils as saxutils

import numpy as np
import pymupdf
import reportlab.lib.textsplit as _rl_ts
import reportlab.platypus.paragraph as _rl_para
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image as RLImage,
    KeepTogether,
    PageTemplate,
    Paragraph,
    Spacer,
)

ZH_NO_START_CHARS = "，。；：、！？）】》”’〉〕〗〙〛.,;:!?)"
ZH_NO_END_CHARS = "（【《“‘〈〔〖〘〚(["
for _ch in ZH_NO_START_CHARS:
    if hasattr(_rl_ts, "ALL_CANNOT_START") and _ch not in _rl_ts.ALL_CANNOT_START:
        _rl_ts.ALL_CANNOT_START += _ch
    if hasattr(_rl_para, "ALL_CANNOT_START") and _ch not in _rl_para.ALL_CANNOT_START:
        _rl_para.ALL_CANNOT_START += _ch
for _ch in ZH_NO_END_CHARS:
    if hasattr(_rl_ts, "ALL_CANNOT_END") and _ch not in _rl_ts.ALL_CANNOT_END:
        _rl_ts.ALL_CANNOT_END += _ch
    if hasattr(_rl_para, "ALL_CANNOT_END") and _ch not in _rl_para.ALL_CANNOT_END:
        _rl_para.ALL_CANNOT_END += _ch

_ZH_NO_START_SET = set(ZH_NO_START_CHARS)
_ZH_NO_END_SET = set(ZH_NO_END_CHARS)


def _kinsoku_cjk_split(frags, maxWidths, calcBounds, encoding="utf8"):
    U = []
    for f in frags:
        text = f.text
        if _rl_para.isBytes(text):
            text = text.decode(encoding)
        if text:
            U.extend([_rl_para.cjkU(t, f, encoding) for t in text])
        else:
            U.append(_rl_para.cjkU(text, f, encoding))
    lines = []
    i = widthUsed = lineStartPos = 0
    maxWidth = maxWidths[0]
    nU = len(U)
    while i < nU:
        u = U[i]
        i += 1
        w = u.width
        if hasattr(w, "normalizedValue"):
            w._normalizer = maxWidth
            w = w.normalizedValue(maxWidth)
        widthUsed += w
        lineBreak = hasattr(u.frag, "lineBreak")
        endLine = (widthUsed > maxWidth + _rl_para._FUZZ and widthUsed > 0) or lineBreak
        if endLine:
            extraSpace = maxWidth - widthUsed
            if not lineBreak:
                if ord(u) < 0x3000:
                    limitCheck = (lineStartPos + i) >> 1
                    for j in range(i - 1, limitCheck, -1):
                        uj = U[j]
                        if (uj and _rl_para.category(uj) == "Zs") or ord(uj) >= 0x3000:
                            k = j + 1
                            if k < i:
                                j = k + 1
                                extraSpace += sum(U[ii].width for ii in range(j, i))
                                w = U[k].width
                                u = U[k]
                                i = j
                                break
                if str(u) not in _ZH_NO_START_SET and str(u) not in _rl_para.ALL_CANNOT_START and i > lineStartPos + 1:
                    i -= 1
                    extraSpace += w
                # Also prevent punctuation chains (e.g. '）。') or dangling opening brackets from violating kinsoku
                while i < nU and str(U[i]) in _ZH_NO_START_SET and i > lineStartPos + 2:
                    i -= 1
                    extraSpace += U[i].width
                while i > lineStartPos + 2 and str(U[i - 1]) in _ZH_NO_END_SET:
                    i -= 1
                    extraSpace += U[i].width
                while (
                    i > lineStartPos + 3
                    and i < nU
                    and ord(U[i]) < 0x3000
                    and ord(U[i - 1]) < 0x3000
                    and str(U[i]).isalnum()
                    and str(U[i - 1]).isalnum()
                ):
                    i -= 1
                    extraSpace += U[i].width
            lines.append(_rl_para.makeCJKParaLine(U[lineStartPos:i], maxWidth, widthUsed, extraSpace, lineBreak, calcBounds))
            try:
                maxWidth = maxWidths[len(lines)]
            except IndexError:
                maxWidth = maxWidths[-1]
            lineStartPos = i
            widthUsed = 0
    if widthUsed > 0:
        lines.append(_rl_para.makeCJKParaLine(U[lineStartPos:], maxWidth, widthUsed, maxWidth - widthUsed, False, calcBounds))
    return _rl_para.ParaLines(kind=1, lines=lines)


class SmartCJKParagraph(Paragraph):
    def breakLinesCJK(self, maxWidths):
        if not isinstance(maxWidths, (list, tuple)):
            maxWidths = [maxWidths]
        style = self.style
        self.height = 0
        _rl_para._handleBulletWidth(self.bulletText, style, maxWidths)
        frags = self.frags
        if len(frags) <= 0:
            return _rl_para.ParaLines(
                kind=0, fontSize=style.fontSize, fontName=style.fontName,
                textColor=style.textColor, lines=[], ascent=style.fontSize, descent=-0.2 * style.fontSize,
            )
        if hasattr(self, "blPara") and getattr(self, "_splitpara", 0):
            return self.blPara
        autoLeading = getattr(self, "autoLeading", getattr(style, "autoLeading", ""))
        calcBounds = autoLeading not in ("", "off")
        return _kinsoku_cjk_split(frags, maxWidths, calcBounds)

from .common import (
    CONTENT_W,
    EQ_DPI,
    FIG_DPI,
    FONT_REGISTRY,
    MARGIN_BOTTOM,
    MARGIN_TOP,
    MARGIN_X,
    MISSING_GLYPHS,
    PAGE_H,
    PAGE_W,
    BookmarkFlowable,
    PageMapFlowable,
    compact_eq_rgb,
    escape_with_fallback,
    normalize_latex_str,
    register_all_fonts,
    remap_toc,
    stamp_footers_and_toc,
    trim_white_rgb,
)
from .profiler import BookProfile

FIG_CAP_RE = re.compile(r"^(?:FIG(?:URE)?\.?|Fig\.?|图)\s*([A-Z]?\d+(?:[.\-]\d+)*[a-z]?)\b")
TABLE_CAP_RE = re.compile(r"^(?:TABLE|Table|表)\s*([A-Z]?\d+(?:[.\-]\d+)*[a-z]?)\b")
FIG_REF_RE = re.compile(
    r"(?:\b(?:Figures?|Figs?\.?|FIG\.?)\s*|图\s*)([A-Z]?\d+(?:[.\-]\d+)*[a-z]?)",
    re.IGNORECASE,
)
TABLE_REF_RE = re.compile(
    r"(?:\b(?:Tables?|TABLE)\s*|表\s*)([A-Z]?\d+(?:[.\-]\d+)*[a-z]?)",
    re.IGNORECASE,
)
EQ_END_RE = re.compile(r"[\(（](?:[A-Z]|\d+)[.\-]\d+[a-z']?[\)）][.,;:]?\s*$")
SEC_HEAD_RE = re.compile(
    r"^(?:(?:Chapter|CHAPTER)\s+\d+|Appendix\s+[A-Z]|第\s*[一二三四五六七八九十0-9]+\s*[章节]|\d+(?:\.\d+){1,3})\b"
)
EX_ITEM_RE = re.compile(r"^\((\d+\.\d+)\)\s+(.+)$")
NOTE_START_RE = re.compile(r"^(\d{1,3})\s*([A-Za-z‘“\"(\u4e00-\u9fff].*)$")

BAD_MATH_FONTS = (
    "MathematicalPi",
    "MathPi",
    "PearsonMATH",
    "MT-Extra",
    "MTExtra",
    "Mathematica",
    "AdvP",
    "AdvPi",
)

KEEP_HYPHEN_PREFIXES = {
    "x", "s", "p", "d", "f", "k", "l", "m", "n", "z", "two", "one", "three", "four",
    "half", "full", "well", "self", "non", "anti", "semi", "quasi", "high", "low",
    "long", "short", "single", "multi", "spin", "fine", "large", "small", "right", "left",
    "cross", "line", "first", "second", "third", "zero", "far", "near", "narrow", "broad",
    "balmer", "lyman", "paschen", "rydberg", "zeeman", "bohr", "doppler", "lambda", "alpha",
    "beta", "gamma", "pi", "sigma", "upper", "lower", "inner", "outer", "closed", "open",
    "closely", "highly", "widely", "commonly", "electron", "proton", "photon", "ion", "laser",
    "co", "pre", "sub", "super", "inter", "intra", "hyper", "ultra", "infra",
    "counter", "electro", "magneto", "opto", "thermo", "mono", "poly",
    "off", "on", "singly", "doubly", "triply", "pseudo", "micro", "macro", "eigen", "photo",
}


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in text)


def _is_cjk_char(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff" or ch in "，。；：、！？（）【】《》“”‘’—…"


def _has_unmapped_glyph(spans: list[dict]) -> bool:
    for s in spans:
        fn = s["font"].split("+")[-1]
        if any(bad in fn for bad in BAD_MATH_FONTS):
            return True
        if fn == "CMEX10" and any(c in s["text"] for c in "\x01\x02\x03\x04\x05\x06\x07\x13\x14\x15\uf8eb\uf8ed\uf8f1\uf8f2\uf8f3\uf8f6\uf8f8\uf8fc\uf8fd\uf8fe"):
            return True
        if fn.lower().startswith("wasy"):
            for ch in s["text"]:
                if ch not in ("\x01", "\x02", "2", " "):
                    return True
            continue
        for ch in s["text"]:
            o = ord(ch)
            if fn == "CMEX10" and ch == "\x0f":
                continue
            if (o < 32 and ch not in ("\t", "\n", "\x08")) or o == 0xFFFD or (0xE000 <= o <= 0xF8FF):
                return True
    return False


def _preprocess_line_spans(spans: list[dict]) -> list[dict]:
    if not spans:
        return []
    cleaned = [dict(s) for s in spans]
    out: list[dict] = []
    i = 0
    umlaut = {"o": "ö", "a": "ä", "u": "ü", "O": "Ö", "A": "Ä", "U": "Ü", "e": "ë", "i": "ï"}
    acute = {"e": "é", "a": "á", "o": "ó", "u": "ú", "i": "í", "E": "É"}
    cmex_map = {
        "\x01": "(", "\x02": ")", "\x03": "[", "\x04": "]",
        "\x05": "(", "\x06": "[", "\x07": "]", "\x0f": "~", "\x14": "{", "\x15": "}",
        "\uf8eb": "(", "\uf8ed": ")", "\uf8f6": ")", "\uf8f8": ")",
        "\uf8f1": "{", "\uf8f2": "{", "\uf8f3": "{",
        "\uf8fc": "}", "\uf8fd": "}", "\uf8fe": "}",
    }
    wasy_map = {"\x02": "▷", "\x01": "◁", "2": "□"}

    while i < len(cleaned):
        s = cleaned[i]
        fn = s["font"].split("+")[-1]
        t = normalize_latex_str(s["text"])
        s["text"] = t

        if fn.lower().startswith("wasy"):
            mapped = "".join(wasy_map.get(c, c) for c in t)
            s["text"] = mapped
            out.append(s)
            i += 1
            continue

        if fn == "CMEX10" and t.strip() == "\x08" and i + 1 < len(cleaned):
            nxt = cleaned[i + 1]
            nxt_t = normalize_latex_str(nxt["text"])
            if nxt_t and abs(s["bbox"][0] - nxt["bbox"][0]) < 4.5:
                if nxt_t[0] == "e":
                    nxt["text"] = "ê" + nxt_t[1:]
                elif nxt_t[0] in ("i", "j", "k", "x", "y", "z", "n", "r"):
                    nxt["text"] = nxt_t[0] + "\u0302" + nxt_t[1:]
                i += 1
                continue

        if fn == "CMEX10":
            mapped = "".join(cmex_map.get(c, "" if ord(c) < 32 else c) for c in t)
            s["text"] = mapped
            if not mapped:
                i += 1
                continue

        ts = t.strip()
        if ts in ("¨", "´", "˜", "`", "\u0338", "ˆ", "^") and i + 1 < len(cleaned):
            nxt = cleaned[i + 1]
            nxt_t = normalize_latex_str(nxt["text"])
            if nxt_t:
                lead_ws = len(nxt_t) - len(nxt_t.lstrip())
                core = nxt_t.lstrip()
                if core:
                    ch0 = core[0]
                    rep = None
                    if ts == "¨" and ch0 in umlaut:
                        rep = umlaut[ch0] + core[1:]
                    elif ts == "´" and ch0 in acute:
                        rep = acute[ch0] + core[1:]
                    elif ts == "˜":
                        rep = ch0 + "\u0303" + core[1:]
                    elif ts in ("ˆ", "^") and ch0.isalpha():
                        rep = ch0 + "\u0302" + core[1:]
                    elif ts == "\u0338" and ch0 == "=":
                        rep = "≠" + core[1:]
                    if rep is not None:
                        nxt["text"] = nxt_t[:lead_ws] + rep
                        i += 1
                        continue

        if t.endswith(("¨", "´", "˜", "ˆ")) and i + 1 < len(cleaned):
            acc = t[-1]
            nxt = cleaned[i + 1]
            nxt_t = normalize_latex_str(nxt["text"])
            if nxt_t:
                ch0 = nxt_t[0]
                if acc == "¨" and ch0 in umlaut:
                    s["text"] = t[:-1]
                    nxt["text"] = umlaut[ch0] + nxt_t[1:]
                elif acc == "´" and ch0 in acute:
                    s["text"] = t[:-1]
                    nxt["text"] = acute[ch0] + nxt_t[1:]
                elif acc == "˜" and ch0.isalpha():
                    s["text"] = t[:-1]
                    nxt["text"] = ch0 + "\u0303" + nxt_t[1:]
                elif acc == "ˆ" and ch0.isalpha():
                    s["text"] = t[:-1]
                    nxt["text"] = ch0 + "\u0302" + nxt_t[1:]

        out.append(s)
        i += 1
    return out


def _line_plain_text(spans: list[dict]) -> str:
    return "".join(s["text"] for s in _preprocess_line_spans(spans)).strip()


def _format_spans_html(
    spans: list[dict],
    base_size: float,
    prefer_cjk: bool,
    allow_note_refs: set[str] | None = None,
) -> tuple[str, str, list[str]]:
    ps = _preprocess_line_spans(spans)
    if not ps:
        return "", "", []

    normal_ys = [s["origin"][1] for s in ps if s["size"] >= base_size - 1.6 and s["text"].strip()]
    base_y = float(np.median(normal_ys)) if normal_ys else ps[0]["origin"][1]

    html_parts: list[str] = []
    plain_parts: list[str] = []
    cited_notes: list[str] = []

    for s in ps:
        raw = s["text"]
        if not raw:
            continue
        fn = s["font"].split("+")[-1]
        sz = s["size"]
        dy = s["origin"][1] - base_y

        script_tag = ""
        if sz <= base_size - 1.6:
            if dy < -0.15 * base_size:
                script_tag = "sup"
            elif dy > 0.09 * base_size:
                script_tag = "sub"

        if script_tag == "sup" and raw.strip() in ("′", "″", "‴"):
            script_tag = ""

        if script_tag == "sup" and allow_note_refs is not None:
            cand = raw.strip()
            if re.fullmatch(r"\d+(?:,\d+)*", cand):
                nums = [n for n in cand.split(",") if n in allow_note_refs]
                if nums:
                    prev_plain = "".join(plain_parts).rstrip()
                    is_math_exp = bool(prev_plain) and (
                        prev_plain[-1] in ("=", "+", "−", "-", "×", "/", "(", "[", "m", "n", "r", "v", "e", "x", "y", "z", "Z", "l", "ω", "α")
                        and not prev_plain.endswith((".", ",", ";", ")", "level", "atom"))
                    )
                    is_word_end = bool(re.search(r"(?:[A-Za-z]{2,}|[.,;:?!’”)]|[\u4e00-\u9fff])$", prev_plain))
                    if is_word_end and not is_math_exp:
                        for n in nums:
                            if n not in cited_notes:
                                cited_notes.append(n)

        esc = escape_with_fallback(raw, prefer_cjk=prefer_cjk)
        plain_parts.append(raw)

        fn_u = fn.upper()
        is_bold_italic = ("CMMIB" in fn_u or "CMBI" in fn_u or "BOLDITALIC" in fn_u or "BOLD-OBLIQUE" in fn_u)
        is_bold = ("CMBX" in fn_u or "BOLD" in fn_u or "-BD" in fn_u or "SIMHEI" in fn_u or "MSYHBD" in fn_u) and not is_bold_italic
        is_italic = ("CMMI" in fn_u or "CMTI" in fn_u or "ITALIC" in fn_u or "OBLIQUE" in fn_u) and not is_bold_italic
        is_sans = "CMSS" in fn_u

        frag = esc
        if is_bold_italic:
            frag = f"<b><i>{frag}</i></b>"
        else:
            if is_bold:
                frag = f"<b>{frag}</b>"
            if is_italic:
                frag = f"<i>{frag}</i>"
        if is_sans and not is_bold and not prefer_cjk:
            frag = f"<b>{frag}</b>"
        if script_tag == "sup":
            frag = f"<super>{frag}</super>"
        elif script_tag == "sub":
            frag = f"<sub>{frag}</sub>"
        html_parts.append(frag)

    res_h = "".join(html_parts).strip()
    res_p = "".join(plain_parts).strip()
    if prefer_cjk:
        res_h = re.sub(r"\s+((?:<[^>]+>)*[，。；：、！？）】》”’])", r"\1", res_h)
        res_p = re.sub(r"\s+([，。；：、！？）】》”’])", r"\1", res_p)
    return res_h, res_p, cited_notes


def _join_lines_html(lines_info: list[tuple[str, str, list[str]]], is_zh: bool = False) -> tuple[str, str, list[str]]:
    out_h = ""
    out_p = ""
    notes: list[str] = []

    for h, p, ns in lines_info:
        for n in ns:
            if n not in notes:
                notes.append(n)
        if not p:
            continue
        if not out_p:
            out_h, out_p = h, p
            continue

        # End-of-line hyphen rejoining (English)
        if out_p.endswith("-") and not out_p.endswith("--") and p and p[0].islower():
            m_prev = re.search(r"([A-Za-z]+)-$", out_p)
            m_next = re.match(r"^([a-z]+)", p)
            if m_prev and m_next:
                pref_lo = m_prev.group(1).lower()
                keep_re = (pref_lo == "re" and m_next.group(1)[0] in "aeiou")
                if not keep_re and pref_lo not in KEEP_HYPHEN_PREFIXES and len(m_prev.group(1)) >= 2:
                    out_p = out_p[:-1] + p
                    out_h = re.sub(r"-(?:</(?:i|b|font)>)*$", lambda mm: mm.group(0)[1:], out_h, count=1) + h
                    continue

        # Chinese / CJK lines join without bogus space unless joining two ASCII words
        out_r = out_p.rstrip()
        p_l = p.lstrip()
        prev_c = out_r[-1]
        next_c = p_l[0]
        both_ascii_word = (
            ord(prev_c) < 128
            and ord(next_c) < 128
            and (prev_c.isalnum() or prev_c in ".,;:)")
            and (next_c.isalnum() or next_c in "([")
        )
        if (is_zh or (_is_cjk_char(prev_c) and _is_cjk_char(next_c))) and not both_ascii_word:
            out_p = out_r + p_l
            out_h = out_h.rstrip() + h.lstrip()
        else:
            out_p = out_r + " " + p_l
            out_h = out_h.rstrip() + " " + h.lstrip()

    if is_zh:
        out_p = re.sub(r"\s+([，。；：、！？）】》”’])", r"\1", out_p)
        out_h = re.sub(r"\s+((?:<[^>]+>)*[，。；：、！？）】》”’])", r"\1", out_h)

    return out_h.strip(), out_p.strip(), notes


def _rect_overlap_ratio(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    return inter.get_area() / max(1e-3, a.get_area())


def _extract_lines(page: pymupdf.Page, gutter_fn=None) -> list[dict]:
    d = page.get_text("dict")
    raw_lines: list[dict] = []
    for b in d["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            spans = [s for s in ln["spans"] if s["text"]]
            if not spans:
                continue
            ym_ln = 0.5 * (min(s["bbox"][1] for s in spans) + max(s["bbox"][3] for s in spans))
            gx = gutter_fn(ym_ln) if callable(gutter_fn) else gutter_fn
            if gx is not None:
                left_s = [s for s in spans if (s["bbox"][0] + s["bbox"][2]) * 0.5 < gx]
                right_s = [s for s in spans if (s["bbox"][0] + s["bbox"][2]) * 0.5 >= gx]
                if left_s and right_s and (right_s[0]["bbox"][0] - left_s[-1]["bbox"][2]) >= 6.0:
                    groups = [left_s, right_s]
                else:
                    groups = [spans]
            else:
                groups = [spans]

            for g in groups:
                x0 = min(s["bbox"][0] for s in g)
                y0 = min(s["bbox"][1] for s in g)
                x1 = max(s["bbox"][2] for s in g)
                y1 = max(s["bbox"][3] for s in g)
                raw_lines.append({
                    "bbox": pymupdf.Rect(x0, y0, x1, y1),
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "w": x1 - x0, "h": y1 - y0,
                    "max_sz": max(s["size"] for s in g),
                    "min_sz": min(s["size"] for s in g),
                    "fonts": {s["font"].split("+")[-1] for s in g},
                    "spans": g,
                    "txt": _line_plain_text(g),
                    "bad_glyph": _has_unmapped_glyph(g),
                })

    # Drop tiny prose CMEX10 under-tilde lines (\x0f) strictly matched to symbol strictly above them
    clean_raw: list[dict] = []
    for l in raw_lines:
        is_tiny_tilde = (
            len(l["spans"]) == 1
            and l["spans"][0]["font"].split("+")[-1] == "CMEX10"
            and l["spans"][0]["text"].strip() in ("\x0f", "~")
            and l["w"] <= 14.0
        )
        if not is_tiny_tilde:
            clean_raw.append(l)
        else:
            txm = 0.5 * (l["x0"] + l["x1"])
            tym = 0.5 * (l["y0"] + l["y1"])
            # Keep only if NOT sitting directly under a short prose symbol (display eq handled by image crop if paired)
            has_prose_above = any(
                0.0 <= (tym - 0.5 * (c["y0"] + c["y1"])) <= 11.5
                and c["x0"] - 4.0 <= txm <= c["x1"] + 4.0
                and len(c["txt"]) >= 4
                for c in raw_lines if c is not l
            )
            if not has_prose_above:
                clean_raw.append(l)

    clean_raw.sort(key=lambda l: (0.5 * (l["y0"] + l["y1"]), l["x0"]))
    rows: list[list[dict]] = []
    row_yms: list[float] = []
    for l in clean_raw:
        ym = 0.5 * (l["y0"] + l["y1"])
        tol = 4.8 if l["max_sz"] <= 7.2 else 3.2
        if rows and abs(ym - row_yms[-1]) <= tol:
            rows[-1].append(l)
            if l["max_sz"] > 7.2:
                big = [x for x in rows[-1] if x["max_sz"] > 7.2]
                if big:
                    row_yms[-1] = sum(0.5 * (x["y0"] + x["y1"]) for x in big) / len(big)
        else:
            rows.append([l])
            row_yms.append(ym)

    merged: list[dict] = []
    for row in rows:
        row.sort(key=lambda l: l["x0"])
        row_merged: list[dict] = []
        for l in row:
            if row_merged:
                prev = row_merged[-1]
                ym_row = 0.5 * (prev["y0"] + prev["y1"])
                gx = gutter_fn(ym_row) if callable(gutter_fn) else gutter_fn
                same_side = True
                if gx is not None:
                    same_side = (prev["x1"] <= gx and l["x1"] <= gx) or (prev["x0"] >= gx and l["x0"] >= gx)
                h_gap = l["x0"] - prev["x1"]
                is_ov_sub = (l["max_sz"] <= 7.2 and -32.0 <= h_gap < -3.0)
                if same_side and (-3.0 <= h_gap or is_ov_sub):
                    both_head = prev["max_sz"] >= 11.2 and l["max_sz"] >= 11.2 and h_gap <= 55.0
                    same_sz = abs(prev["max_sz"] - l["max_sz"]) <= 1.5
                    both_num = bool(re.fullmatch(r"[\d.,eE×−+\-]+", prev["txt"]) and re.fullmatch(r"[\d.,eE×−+\-]+", l["txt"]))
                    is_inline_cite = any("ITALIC" in f.upper() or f.startswith("CMMI") for f in (prev["fonts"] | l["fonts"])) or len(l["txt"].strip()) <= 10
                    close_prose = (h_gap <= 22.0) or (same_sz and not both_num and is_inline_cite and h_gap <= 52.0)
                    eq_tag = bool(EQ_END_RE.match(l["txt"])) and h_gap <= 180.0
                    if both_head or close_prose or eq_tag or is_ov_sub:
                        gap_sp = [{"text": " ", "font": prev["spans"][-1]["font"], "size": prev["spans"][-1]["size"], "origin": prev["spans"][-1]["origin"], "bbox": [prev["x1"], prev["y0"], l["x0"], prev["y1"]]}] if h_gap > 1.5 else []
                        comb = prev["spans"] + gap_sp + l["spans"]
                        prev["spans"] = comb
                        prev["bbox"] |= l["bbox"]
                        prev["x0"], prev["y0"], prev["x1"], prev["y1"] = prev["bbox"].x0, prev["bbox"].y0, prev["bbox"].x1, prev["bbox"].y1
                        prev["w"] = prev["x1"] - prev["x0"]
                        prev["h"] = prev["y1"] - prev["y0"]
                        prev["max_sz"] = max(prev["max_sz"], l["max_sz"])
                        prev["min_sz"] = min(prev["min_sz"], l["min_sz"])
                        prev["fonts"] |= l["fonts"]
                        prev["txt"] = _line_plain_text(comb)
                        prev["bad_glyph"] = prev["bad_glyph"] or l["bad_glyph"]
                        continue
            row_merged.append(l)
        merged.extend(row_merged)
    return merged


def _find_refs(plain_text: str) -> list[str]:
    refs: list[str] = []
    for m in FIG_REF_RE.finditer(plain_text):
        k = f"FIG:{m.group(1)}"
        if k not in refs:
            refs.append(k)
    for m in TABLE_REF_RE.finditer(plain_text):
        k = f"TABLE:{m.group(1)}"
        if k not in refs:
            refs.append(k)
    return refs


def _process_native_page(
    page: pymupdf.Page,
    pno: int,
    profile: BookProfile,
    color_mode: str,
    in_exercises_mode: bool,
) -> tuple[dict[str, dict], list[dict], bool]:
    pdf_p = pno + 1
    W, H = page.rect.width, page.rect.height
    is_zh = (profile.language == "zh")
    base_body_sz = profile.body_font_size or 10.0

    # Determine column split for this page
    if profile.layout == "sidenote":
        is_odd_book = (pdf_p % 2) == profile.odd_parity_mod
        gutter_x = (profile.odd_gutter_ratio if is_odd_book else profile.even_gutter_ratio) * W
        if is_odd_book:
            main_x0, main_x1 = 0.03 * W, gutter_x
            mar_x0, mar_x1 = gutter_x + 1.0, 0.97 * W
        else:
            mar_x0, mar_x1 = 0.03 * W, gutter_x - 1.0
            main_x0, main_x1 = gutter_x, 0.97 * W
    elif profile.layout == "two_col":
        gutter_x = 0.50 * W
        main_x0, main_x1 = 0.03 * W, 0.97 * W
        mar_x0, mar_x1 = 0.0, 0.0
    else:
        gutter_x = None
        main_x0, main_x1 = 0.03 * W, 0.97 * W
        mar_x0, mar_x1 = 0.0, 0.0

    header_y = 0.068 * H
    footer_y = 0.938 * H
    bot_fn_y: float | None = None
    pre_ex_split_y = H + 10.0

    # Pre-scan page layout boundaries so Exercises (0.50*W) & full-width bottom footnotes don't get split by sidenote gutter_x
    if profile.layout == "sidenote":
        raw_d = page.get_text("dict")
        raw_spans_info = []
        for b in raw_d["blocks"]:
            if b["type"] != 0:
                continue
            for ln in b["lines"]:
                sp_list = [s for s in ln["spans"] if s["text"]]
                if not sp_list:
                    continue
                lt = "".join(s["text"] for s in sp_list).strip()
                lx0 = min(s["bbox"][0] for s in sp_list)
                ly0 = min(s["bbox"][1] for s in sp_list)
                lx1 = max(s["bbox"][2] for s in sp_list)
                lms = max(s["size"] for s in sp_list)
                raw_spans_info.append((lt, lx0, ly0, lx1, lms, sp_list))

        pre_is_opener = any(lms >= 19.0 and ly0 < 0.25 * H for _, _, ly0, _, lms, _ in raw_spans_info)
        pre_hdr_ex = any(lt.startswith("Exercises for Chapter") and ly0 < header_y for lt, _, ly0, _, _, _ in raw_spans_info)
        ex_ys = [ly0 for lt, lx0, ly0, _, lms, _ in raw_spans_info if lt == "Exercises" and lms >= 12.5 and lx0 < 0.25 * W]
        if ex_ys:
            pre_ex_split_y = min(ex_ys) - 6.0
        elif pre_hdr_ex or (in_exercises_mode and not pre_is_opener):
            pre_ex_split_y = header_y

        has_wide_fn = any(
            0.72 * H <= ly0 < footer_y and ly0 < pre_ex_split_y and lms <= 8.6 and lx0 < gutter_x - 25.0 and lx1 > gutter_x + 25.0
            for _, lx0, ly0, lx1, lms, _ in raw_spans_info
        )
        if has_wide_fn:
            fn_starts = [
                ly0 for lt, lx0, ly0, _, lms, sps in raw_spans_info
                if 0.72 * H <= ly0 < footer_y and ly0 < pre_ex_split_y and lms <= 8.6 and lx0 <= 0.16 * W
                and NOTE_START_RE.match(lt) and sps[0]["size"] <= 7.5 and sps[0]["text"].strip().isdigit()
            ]
            if fn_starts:
                bot_fn_y = min(fn_starts)

        def _gutter_fn(ym_val: float) -> float | None:
            if ym_val >= pre_ex_split_y:
                return 0.50 * W
            if bot_fn_y is not None and ym_val >= bot_fn_y - 2.0:
                return None
            return gutter_x
    else:
        _gutter_fn = gutter_x

    all_lines = _extract_lines(page, gutter_fn=_gutter_fn)
    header_txts = [l["txt"] for l in all_lines if l["y0"] < header_y]
    header_is_ex = any(t.startswith("Exercises for Chapter") for t in header_txts)

    lines = [
        l for l in all_lines
        if not (l["y0"] < header_y and l["max_sz"] <= base_body_sz + 1.2)
        and not (l["y0"] > footer_y and l["max_sz"] <= base_body_sz + 0.5 and (re.fullmatch(r"\d{1,4}", l["txt"]) or len(l["txt"]) < 55))
    ]
    if not lines:
        return {}, [], in_exercises_mode

    drawings = [d["rect"] for d in page.get_drawings() if d["rect"].y0 >= header_y and d["rect"].y1 <= footer_y and d["rect"].get_area() > 0]
    imgs = [pymupdf.Rect(im["bbox"]) for im in page.get_image_info() if im["bbox"][1] >= header_y and im["bbox"][3] <= footer_y]
    thin_bars = [r for r in (drawings + imgs) if r.height <= 2.6 and r.width >= 3.5 and r.width < 0.65 * W]
    graphic_rects = [r for r in (drawings + imgs) if not (r.height <= 2.6 and r.width < 45.0)]

    exclude_rects: list[pymupdf.Rect] = []
    page_items: list[dict] = []
    page_figs: dict[str, dict] = {}
    page_sidenotes: dict[str, dict] = {}

    # Sidenote-style chapter opener detection (big display title >= 19 pt near top)
    ch_title_lines = [l for l in lines if l["max_sz"] >= 19.0 and l["max_sz"] < 38.0 and l["y0"] < 0.25 * H]
    ch_num_lines = [l for l in lines if l["max_sz"] >= 38.0 and l["y0"] < 0.25 * H]
    is_chapter_opener = bool(ch_title_lines or ch_num_lines)
    if is_chapter_opener and profile.layout == "sidenote":
        for l in ch_title_lines + ch_num_lines:
            exclude_rects.append(l["bbox"])
        ch_num = " ".join(l["txt"] for l in ch_num_lines).strip()
        ch_ttl = " ".join(l["txt"] for l in ch_title_lines).strip()
        full_ch = f"Chapter {ch_num}: {ch_ttl}" if ch_num else ch_ttl
        page_items.append({
            "kind": "chapter_heading",
            "markup": escape_with_fallback(full_ch, prefer_cjk=is_zh),
            "plain": full_ch,
            "page": pdf_p,
            "y": 0.0,
            "notes": [],
        })

    # Exercises split (mainly for Oxford sidenote books)
    ex_heading = next((l for l in lines if l["txt"].strip() == "Exercises" and l["max_sz"] >= 12.5 and l["x0"] < 0.25 * W), None)
    if profile.layout == "sidenote":
        if ex_heading is not None:
            ex_split_y = ex_heading["y0"] - 6.0
            exclude_rects.append(pymupdf.Rect(0.03 * W, ex_heading["y0"] - 42.0, 0.97 * W, ex_heading["y0"] - 4.0))
        elif header_is_ex or (in_exercises_mode and not is_chapter_opener):
            ex_split_y = header_y
        else:
            ex_split_y = H + 10.0
    else:
        ex_split_y = H + 10.0

    # --- 1. Figures & Tables extraction (y < ex_split_y) ---
    pre_ex_lines = [
        l for l in lines
        if l["y0"] < ex_split_y and not any(_rect_overlap_ratio(l["bbox"], er) > 0.4 for er in exclude_rects)
    ]

    used_cap: set[int] = set()
    cap_entries: list[tuple[str, pymupdf.Rect, list[dict], bool]] = []
    for idx, l in enumerate(pre_ex_lines):
        if idx in used_cap:
            continue
        mf = FIG_CAP_RE.match(l["txt"])
        mt = TABLE_CAP_RE.match(l["txt"])
        if not (mf or mt) or l["max_sz"] > base_body_sz + 0.8:
            continue
        is_tbl = bool(mt and not mf)
        cid = f"{'TABLE' if is_tbl else 'FIG'}:{(mt or mf).group(1)}"
        cap_lines = [l]
        used_cap.add(idx)
        cap_rect = pymupdf.Rect(l["bbox"])
        is_mar_cap = (profile.layout == "sidenote") and (cap_rect.x0 >= mar_x0 - 4 and cap_rect.x1 <= mar_x1 + 4)

        nxt = idx + 1
        while nxt < len(pre_ex_lines):
            nl = pre_ex_lines[nxt]
            if nxt in used_cap:
                nxt += 1
                continue
            cap_gap_lim = 18.5 if (cap_lines[0]["max_sz"] <= base_body_sz - 1.5 and nl["max_sz"] <= base_body_sz - 1.5) else 7.5
            if (nl["y0"] - cap_rect.y1) > cap_gap_lim or nl["max_sz"] > base_body_sz + 0.5:
                break
            if FIG_CAP_RE.match(nl["txt"]) or TABLE_CAP_RE.match(nl["txt"]):
                break
            if profile.layout == "sidenote" and NOTE_START_RE.match(nl["txt"]) and nl["min_sz"] <= 7.5:
                break
            if is_mar_cap and not (nl["x0"] >= mar_x0 - 4 and nl["x1"] <= mar_x1 + 4):
                if nl["y0"] <= cap_rect.y1 + 6.0:
                    nxt += 1
                    continue
                break
            cap_lines.append(nl)
            used_cap.add(nxt)
            cap_rect |= nl["bbox"]
            nxt += 1

        exclude_rects.append(pymupdf.Rect(cap_rect.x0 - 2, cap_rect.y0 - 2, cap_rect.x1 + 2, cap_rect.y1 + 2))
        cap_entries.append((cid, cap_rect, cap_lines, is_tbl))

    # Extract graphic crop for each figure/table caption
    for cid, cap_rect, cap_lines, is_tbl in cap_entries:
        prose_anchors = [
            l for l in pre_ex_lines
            if not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)
        ]
        is_mar_cap = (profile.layout == "sidenote") and (cap_rect.x0 >= mar_x0 - 4 and cap_rect.x1 <= mar_x1 + 4)
        is_wide_cap = cap_rect.width > 0.62 * W

        diag_rect: pymupdf.Rect | None = None
        if is_tbl:
            # Tables sit directly BELOW Table caption (typical in textbooks) or ABOVE if above-caption rules exist
            tx_lo = max(0.01 * W, mar_x0 - 2.0) if is_mar_cap else max(0.02 * W, cap_rect.x0 - 20.0)
            tx_hi = min(0.99 * W, mar_x1 - 1.0) if is_mar_cap else min(0.98 * W, cap_rect.x1 + 20.0)
            col_prose = [l for l in prose_anchors if l["x1"] > tx_lo + 8 and l["x0"] < tx_hi - 8]
            below_g = [r for r in graphic_rects if r.y0 >= cap_rect.y1 - 2 and r.y0 <= cap_rect.y1 + 260 and r.x0 < tx_hi + 10 and r.x1 > tx_lo - 10]
            above_g = [r for r in graphic_rects if r.y1 <= cap_rect.y0 + 2 and r.y1 >= cap_rect.y0 - 260 and r.x0 < tx_hi + 10 and r.x1 > tx_lo - 10]
            if below_g:
                if is_mar_cap:
                    # Include all table rows inside margin column below cap_rect.y1 before a large gap
                    mar_tbl_lines = sorted(
                        [l for l in pre_ex_lines if l["x0"] >= tx_lo - 4 and l["x1"] <= tx_hi + 4 and l["y0"] >= cap_rect.y1 - 2],
                        key=lambda x: x["y0"],
                    )
                    last_ty = max(r.y1 for r in below_g)
                    for ml in mar_tbl_lines:
                        if ml["y0"] - last_ty > 28.0:
                            break
                        if NOTE_START_RE.match(ml["txt"]) and ml["min_sz"] <= 7.5:
                            break
                        last_ty = max(last_ty, ml["y1"])
                    y_bot = min(footer_y, last_ty + 6.0)
                else:
                    below_prose = [l["y0"] for l in col_prose if l["y0"] > max(r.y1 for r in below_g) + 4]
                    y_bot = min(below_prose) - 4 if below_prose else min(footer_y, max(r.y1 for r in below_g) + 20)
                diag_rect = pymupdf.Rect(tx_lo, cap_rect.y1 + 2, tx_hi, y_bot)
            elif above_g:
                above_prose = [l["y1"] for l in col_prose if l["y1"] < min(r.y0 for r in above_g) - 4]
                y_top = max(above_prose) + 4 if above_prose else max(header_y, min(r.y0 for r in above_g) - 20)
                diag_rect = pymupdf.Rect(tx_lo, y_top, tx_hi, cap_rect.y0 - 2)
        elif is_wide_cap or profile.layout != "sidenote":
            x_lo = 0.03 * W if is_wide_cap else max(0.03 * W, cap_rect.x0 - 35.0)
            x_hi = 0.97 * W if is_wide_cap else min(0.97 * W, cap_rect.x1 + 35.0)

            def _is_body_prose_anchor(l: dict) -> bool:
                if l["w"] > 0.25 * (x_hi - x_lo):
                    return True
                t = l["txt"].strip()
                is_flush = l["x0"] <= x_lo + 0.16 * W
                is_body_sz = l["max_sz"] >= base_body_sz - 1.2
                has_prose = (sum(1 for c in t if "\u4e00" <= c <= "\u9fff") >= 3) or (len(re.findall(r"[A-Za-z]{3,}", t)) >= 2)
                return is_flush and is_body_sz and (has_prose or t.endswith(("。", ".", "！", "？", "!", "?")))

            above_p = [
                l["y1"] for l in prose_anchors
                if l["y1"] < cap_rect.y0 - 15.0 and l["x1"] > x_lo + 20 and l["x0"] < x_hi - 20 and _is_body_prose_anchor(l)
            ]
            y_top = max(header_y, max(above_p) + 4.0) if above_p else header_y
            cand_gfx = [
                r for r in graphic_rects
                if r.y1 <= cap_rect.y0 + 4 and r.y0 >= y_top - 4 and r.x1 > x_lo and r.x0 < x_hi
            ]
            if not cand_gfx:
                below_p = [l["y0"] for l in prose_anchors if l["y0"] > cap_rect.y1 + 40.0 and l["x1"] > x_lo + 20 and l["x0"] < x_hi - 20 and _is_body_prose_anchor(l)]
                y_bot = min(footer_y, min(below_p) - 4.0) if below_p else min(footer_y, cap_rect.y1 + 200.0)
                diag_rect = pymupdf.Rect(x_lo, cap_rect.y1 + 2.0, x_hi, y_bot)
            else:
                # Tighten y_top to top of graphic cluster when bounded above, preserving internal labels
                min_g_y0 = min(r.y0 for r in cand_gfx)
                if min_g_y0 > y_top + 12.0:
                    y_top = max(y_top, min_g_y0 - 8.0)
                diag_rect = pymupdf.Rect(x_lo, y_top, x_hi, cap_rect.y0 - 2.0)
        elif is_mar_cap:
            mar_above = [r for r in graphic_rects if r.x0 >= mar_x0 - 6 and r.x1 <= mar_x1 + 6 and r.y1 <= cap_rect.y0 + 2 and r.y0 >= max(header_y, cap_rect.y0 - 240)]
            main_g = [r for r in graphic_rects if r.x0 >= main_x0 - 4 and r.x1 <= main_x1 + 4 and r.y1 >= cap_rect.y0 - 150 and r.y0 <= cap_rect.y1 + 40]
            if mar_above and (not main_g or any(l["x0"] < main_x1 and l["x1"] > main_x0 and l["y0"] < cap_rect.y0 and l["y1"] > min(r.y0 for r in mar_above) for l in prose_anchors)):
                y_top = max(header_y, min(r.y0 for r in mar_above) - 16.0)
                diag_rect = pymupdf.Rect(mar_x0 - 4.0, y_top, mar_x1 + 4.0, cap_rect.y0 - 3.0)
            else:
                main_gt = [r for r in graphic_rects if r.x0 >= main_x0 - 4 and r.x1 <= main_x1 + 4 and r.y1 >= cap_rect.y0 - 80 and r.y0 <= cap_rect.y1 + 30]
                g0 = min(r.y0 for r in main_gt) if main_gt else max(header_y, cap_rect.y0 - 140)
                g1 = max(r.y1 for r in main_gt) if main_gt else cap_rect.y1
                ab = [l["y1"] for l in prose_anchors if l["x0"] >= main_x0 - 4 and l["x1"] <= main_x1 + 4 and l["y1"] < g0 - 2 and l["w"] > 70]
                bl = [l["y0"] for l in prose_anchors if l["x0"] >= main_x0 - 4 and l["x1"] <= main_x1 + 4 and l["y0"] > g1 + 4 and l["w"] > 70]
                y_top = max(header_y, max(ab) + 4) if ab else max(header_y, g0 - 28)
                y_bot = min(bl) - 4 if bl else min(ex_split_y - 4, g1 + 24)
                diag_rect = pymupdf.Rect(main_x0 - 4.0, y_top, main_x1 + 4.0, y_bot)
        else:
            ab = [l["y1"] for l in prose_anchors if l["x0"] >= main_x0 - 4 and l["x1"] <= main_x1 + 4 and l["y1"] < cap_rect.y0 - 60 and l["w"] > 90]
            y_top = max(header_y, max(ab) + 4) if ab else header_y
            diag_rect = pymupdf.Rect(main_x0 - 4.0, y_top, main_x1 + 4.0, cap_rect.y0 - 3.0)

        if diag_rect is not None and diag_rect.height >= 20.0 and diag_rect.width >= 20.0:
            pix = page.get_pixmap(clip=diag_rect, dpi=FIG_DPI, alpha=False)
            crop_masks = exclude_rects
            if is_mar_cap and profile.layout == "sidenote":
                crop_masks = exclude_rects + [
                    l["bbox"] for l in pre_ex_lines
                    if l["x0"] >= main_x0 - 2.0 and l["x1"] <= main_x1 + 2.0
                ]
            res_c = trim_white_rgb(pix, clip=diag_rect, mask_rects=crop_masks, dpi=FIG_DPI, pad=8, min_dim=24, color_mode=color_mode)
            if res_c:
                png_bytes, _, _, _ = res_c
                exclude_rects.append(diag_rect)
                cap_h, cap_p, _ = _join_lines_html(
                    [_format_spans_html(cl["spans"], base_size=8.5, prefer_cjk=is_zh) for cl in cap_lines],
                    is_zh=is_zh,
                )
                page_figs[cid] = {
                    "img": png_bytes,
                    "cap_html": cap_h,
                    "cap_plain": cap_p,
                    "page": pdf_p,
                    "y": float(min(diag_rect.y0, cap_rect.y0)),
                }

    # --- 2. Extract Sidenotes (only for sidenote layout) ---
    if profile.layout == "sidenote":
        mar_lines = [
            l for l in pre_ex_lines
            if l["x0"] >= mar_x0 - 4.0 and l["x1"] <= mar_x1 + 4.0
            and not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)
        ]
        if bot_fn_y is not None:
            bot_full_lines = sorted(
                [
                    l for l in pre_ex_lines
                    if l["y0"] >= bot_fn_y - 2.0 and l["max_sz"] <= 8.6
                    and not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)
                ],
                key=lambda x: x["y0"],
            )
        else:
            bot_full_lines = []
        for bfl in bot_full_lines:
            exclude_rects.append(pymupdf.Rect(bfl["bbox"].x0 - 2, bfl["bbox"].y0 - 2, bfl["bbox"].x1 + 2, bfl["bbox"].y1 + 2))

        bot_notes = [
            l for l in lines
            if l["y0"] >= ex_split_y and l["y0"] >= H - 65.0 and l["max_sz"] <= 8.5
            and NOTE_START_RE.match(l["txt"]) and l["min_sz"] <= 7.2
        ]
        for bn in bot_notes:
            exclude_rects.append(pymupdf.Rect(bn["bbox"].x0 - 2, bn["bbox"].y0 - 2, bn["bbox"].x1 + 2, bn["bbox"].y1 + 2))

        actual_mar_x0 = min((l["x0"] for l in mar_lines), default=mar_x0)
        note_groups: list[tuple[str, list[dict]]] = []
        for l in mar_lines:
            m = NOTE_START_RE.match(l["txt"])
            is_new = bool(m) and l["x0"] <= actual_mar_x0 + 10.0 and l["min_sz"] <= 7.5 and l["spans"][0]["size"] <= 7.5 and l["spans"][0]["text"].strip().isdigit()
            if is_new:
                note_groups.append((m.group(1), [l]))
            elif note_groups and (l["y0"] - note_groups[-1][1][-1]["y1"]) <= 12.0:
                note_groups[-1][1].append(l)

        bot_groups: list[tuple[str, list[dict]]] = []
        for l in bot_full_lines:
            m = NOTE_START_RE.match(l["txt"])
            is_new = bool(m) and l["x0"] <= 0.16 * W and l["min_sz"] <= 7.5 and l["spans"][0]["size"] <= 7.5 and l["spans"][0]["text"].strip().isdigit()
            if is_new:
                bot_groups.append((m.group(1), [l]))
            elif bot_groups and (l["y0"] - bot_groups[-1][1][-1]["y1"]) <= 14.0:
                bot_groups[-1][1].append(l)
        note_groups.extend(bot_groups)

        for bn in bot_notes:
            m = NOTE_START_RE.match(bn["txt"])
            if m:
                note_groups.append((m.group(1), [bn]))

        for nid, nlines in note_groups:
            jh, jp, _ = _join_lines_html([_format_spans_html(nl["spans"], base_size=8.0, prefer_cjk=is_zh) for nl in nlines], is_zh=is_zh)
            jh = re.sub(r"^(?:<super>)?" + re.escape(nid) + r"(?:</super>)?\s*", "", jh, count=1)
            jp = re.sub(r"^" + re.escape(nid) + r"\s*", "", jp, count=1)
            if jp:
                page_sidenotes[nid] = {"num": nid, "markup": jh, "plain": jp, "y": float(nlines[0]["y0"]), "page": pdf_p}

    note_key_set = set(page_sidenotes.keys()) if page_sidenotes else None

    # --- 3. Parse Column Prose & Equations ---
    def parse_col(col_lines: list[dict], cx0: float, cx1: float, is_ex: bool = False) -> list[dict]:
        col_lines = [
            l for l in col_lines
            if not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)
        ]
        if not col_lines:
            return []

        col_bars = [
            r for r in thin_bars
            if r.x0 >= cx0 - 6.0 and r.x1 <= cx1 + 6.0
            and not any(_rect_overlap_ratio(r, er) > 0.35 for er in exclude_rects)
        ]
        col_items: list[dict] = []

        # Exercise data tables
        if is_ex and len(col_bars) >= 2:
            wide_bars = sorted([b for b in col_bars if b.width >= 45.0], key=lambda r: r.y0)
            if len(wide_bars) >= 2:
                above_ex = [l["y1"] for l in col_lines if l["y1"] <= wide_bars[0].y0 + 1.0]
                t_y0 = max(wide_bars[0].y0 - 14.0, (max(above_ex) + 2.0) if above_ex else (wide_bars[0].y0 - 14.0))
                t_rect = pymupdf.Rect(min(b.x0 for b in wide_bars) - 6.0, t_y0, max(b.x1 for b in wide_bars) + 6.0, wide_bars[-1].y1 + 6.0)
                t_masks = [l["bbox"] for l in col_lines if l["y1"] <= wide_bars[0].y0 + 1.0 or l["y0"] >= wide_bars[-1].y1 - 1.0]
                pix = page.get_pixmap(clip=t_rect, dpi=FIG_DPI, alpha=False)
                tc = trim_white_rgb(pix, clip=t_rect, mask_rects=t_masks, dpi=FIG_DPI, color_mode=color_mode)
                if tc:
                    col_items.append({"kind": "exercise_table", "img": tc[0], "page": pdf_p, "y": float(t_rect.y0), "plain": "Exercise data table"})
                    col_lines = [l for l in col_lines if _rect_overlap_ratio(l["bbox"], t_rect) <= 0.35]

        col_w = max(80.0, cx1 - cx0)
        eq_flags: list[bool] = []
        for l in col_lines:
            txt = l["txt"]
            has_eq_num = bool(EQ_END_RE.search(txt)) and l["x1"] >= (cx1 - 35.0) and not EX_ITEM_RE.match(txt)
            has_dot_top = "CMR12" in l["fonts"] and txt in (".", "..", "...")
            touches_bar = any((r.y0 >= l["y0"] - 4.0 and r.y1 <= l["y1"] + 5.0 and r.x0 >= l["x0"] - 14.0 and r.x1 <= l["x1"] + 14.0) for r in col_bars)
            math_indent = cx0 + (58.0 if is_ex else 0.10 * col_w)
            is_bullet_line = txt.startswith(("•", "●", "■", "–", "—")) or bool(re.match(r"^-\s+\S", txt))
            en_w_cnt = len(re.findall(r"[A-Za-z]{3,}", txt))
            zh_c_cnt = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
            has_math_signal = any(ch in txt for ch in "=≃∝→←±×÷∑∫∂∇∞≤≥≠≈≡∈∀∃√^_<>") or any(
                f.startswith(("CMMI", "CMSY", "CMEX", "MSBM", "MSAM", "Symbol")) for f in l["fonts"]
            )
            indented_math = (
                l["x0"] >= math_indent
                and not is_bullet_line
                and not re.match(r"^(?:and|or|where|with|for)\b", txt)
                and en_w_cnt < 4
                and zh_c_cnt < 6
                and has_math_signal
                and (
                    (not is_ex and ("=" in txt or "≃" in txt or "∝" in txt or "→" in txt))
                    or len(re.findall(r"[A-Za-z\u4e00-\u9fff]{3,}", txt)) == 0
                )
            )
            prose_x_max = cx0 + (34.0 if is_ex else 22.0)
            is_flush_prose = (
                (
                    l["x0"] <= prose_x_max
                    and (
                        en_w_cnt >= 3
                        or zh_c_cnt >= 6
                        or (is_ex and l["w"] <= 60.0 and "=" not in txt and "∝" not in txt)
                    )
                )
                or (
                    (en_w_cnt >= 5 or zh_c_cnt >= 8)
                    and not has_eq_num
                    and not l["bad_glyph"]
                )
            ) and not has_eq_num and not has_dot_top and not l["bad_glyph"]
            eq_flags.append((not is_flush_prose) and (l["bad_glyph"] or has_eq_num or has_dot_top or touches_bar or indented_math))

        for idx_l in range(1, len(col_lines) - 1):
            if (not eq_flags[idx_l]) and eq_flags[idx_l - 1] and eq_flags[idx_l + 1]:
                if (col_lines[idx_l + 1]["y0"] - col_lines[idx_l - 1]["y1"]) < 36.0:
                    w_cnt = len(re.findall(r"[A-Za-z\u4e00-\u9fff]{3,}", col_lines[idx_l]["txt"]))
                    if w_cnt <= 2 or col_lines[idx_l]["txt"] in ("and", "or", ",", "和", "或"):
                        eq_flags[idx_l] = True

        non_eq_masks = [col_lines[idx_m]["bbox"] for idx_m, flg in enumerate(eq_flags) if not flg]
        prose_lines: list[dict] = []
        i = 0
        while i < len(col_lines):
            if eq_flags[i]:
                eq_bbox = pymupdf.Rect(col_lines[i]["bbox"])
                j = i + 1
                while j < len(col_lines) and eq_flags[j] and (col_lines[j]["y0"] - eq_bbox.y1) <= 18.0:
                    eq_bbox |= col_lines[j]["bbox"]
                    j += 1
                for r in col_bars:
                    if r.y0 >= eq_bbox.y0 - 8.0 and r.y1 <= eq_bbox.y1 + 8.0 and r.x0 >= cx0 - 4.0 and r.x1 <= cx1 + 4.0:
                        eq_bbox |= r
                max_eq_x1 = (mar_x0 - 2.0) if (profile.layout == "sidenote" and mar_x0 > main_x0 and not is_ex) else (0.98 * W)
                clip = pymupdf.Rect(max(0.02 * W, eq_bbox.x0 - 6.0), max(header_y, eq_bbox.y0 - 3.0), min(max_eq_x1, eq_bbox.x1 + 10.0), min(footer_y, eq_bbox.y1 + 3.0))
                pix = page.get_pixmap(clip=clip, dpi=EQ_DPI, alpha=False)
                cres = compact_eq_rgb(pix, clip=clip, mask_rects=non_eq_masks, color_mode=color_mode)
                if cres:
                    img_b, pw, ph = cres
                    col_items.append({
                        "kind": "equation",
                        "img": img_b,
                        "w_pt": pw * (72.0 / EQ_DPI),
                        "h_pt": ph * (72.0 / EQ_DPI),
                        "page": pdf_p,
                        "y": float(eq_bbox.y0),
                        "plain": "",
                    })
                i = j
            else:
                prose_lines.append(col_lines[i])
                i += 1

        if prose_lines:
            lgaps = [prose_lines[k]["y0"] - prose_lines[k - 1]["y1"] for k in range(1, len(prose_lines)) if 0.0 <= prose_lines[k]["y0"] - prose_lines[k - 1]["y1"] <= base_body_sz * 1.4]
            med_vg = float(np.median(lgaps)) if lgaps else 4.0
            vgap_lim = max(8.0, med_vg * 1.55)
            paras: list[list[dict]] = [[prose_lines[0]]]
            for pl in prose_lines[1:]:
                prev = paras[-1][-1]
                vgap = pl["y0"] - prev["y1"]
                eq_between = any(it["kind"] == "equation" and prev["y1"] - 2 <= it["y"] <= pl["y0"] + 2 for it in col_items)
                dx = pl["x0"] - cx0
                is_sec = (bool(SEC_HEAD_RE.match(pl["txt"])) or pl["txt"].strip() in ("Exercises", "Further reading")) and pl["max_sz"] >= base_body_sz + 1.2
                prev_is_sec = (bool(SEC_HEAD_RE.match(prev["txt"])) or prev["txt"].strip() in ("Exercises", "Further reading")) and prev["max_sz"] >= base_body_sz + 1.2 and pl["max_sz"] < base_body_sz + 1.2
                is_big_head = pl["max_sz"] >= base_body_sz + 2.5 and len(pl["txt"]) <= 65 and not pl["txt"].endswith(("。", ".", "，", ",", "；", ";"))
                prev_big_head = prev["max_sz"] >= base_body_sz + 2.5 and len(prev["txt"]) <= 65 and not prev["txt"].endswith(("。", ".", "，", ",", "；", ";")) and pl["max_sz"] < base_body_sz + 2.5
                is_ex_item = is_ex and bool(EX_ITEM_RE.match(pl["txt"]))
                is_bullet = pl["txt"].startswith(("•", "●", "■", "–", "—", "▷")) or bool(re.match(r"^-\s+\S", pl["txt"]))
                in_bullet = paras[-1][0]["txt"].startswith(("•", "●", "■", "–", "—", "▷")) or bool(re.match(r"^-\s+\S", paras[-1][0]["txt"]))
                exited_bullet = in_bullet and (pl["x0"] <= paras[-1][0]["x0"] - 4.0) and not is_bullet
                is_sub = is_ex and bool(re.match(r"^(?:\([a-z]\)[*‡†]*|▷)\s*", pl["txt"]))
                prev_unfinished = prev["txt"].rstrip().endswith(("=", "+", "−", "-", "×", "/", "(", "[", ",", "，", "、"))
                is_indent = (
                    (not is_ex)
                    and (not in_bullet)
                    and (not prev_unfinished)
                    and (8.0 <= dx <= 36.0)
                    and not (pl["txt"] and pl["txt"][0].islower())
                )

                if eq_between or vgap > vgap_lim or is_sec or prev_is_sec or is_big_head or prev_big_head or is_ex_item or is_bullet or exited_bullet or is_sub or is_indent:
                    paras.append([pl])
                else:
                    paras[-1].append(pl)

            for pg in paras:
                first = pg[0]
                is_head = (
                    bool(SEC_HEAD_RE.match(first["txt"]))
                    or first["txt"].strip() in ("Exercises", "Further reading")
                    or (first["max_sz"] >= base_body_sz + 2.5 and len(first["txt"]) <= 65 and not first["txt"].endswith(("。", ".", "，", ",", "；", ";")))
                ) and first["max_sz"] >= base_body_sz + 1.2
                if is_head and len(pg) <= 3:
                    hh, hp, hn = _join_lines_html([_format_spans_html(l["spans"], base_size=first["max_sz"], prefer_cjk=is_zh) for l in pg], is_zh=is_zh)
                    if hp:
                        col_items.append({
                            "kind": "heading",
                            "markup": escape_with_fallback(hp, prefer_cjk=is_zh),
                            "plain": hp,
                            "page": pdf_p,
                            "y": float(first["y0"]),
                            "notes": hn,
                        })
                        continue

                bsz = (base_body_sz - 1.0) if is_ex else base_body_sz
                ph, pp, pn = _join_lines_html(
                    [_format_spans_html(l["spans"], base_size=bsz, prefer_cjk=is_zh, allow_note_refs=note_key_set) for l in pg],
                    is_zh=is_zh,
                )
                if not pp:
                    continue
                first_dx = first["x0"] - cx0
                col_items.append({
                    "kind": "para",
                    "markup": ph,
                    "plain": pp,
                    "page": pdf_p,
                    "y": float(first["y0"]),
                    "is_indented": (not is_ex) and (8.0 <= first_dx <= 28.0),
                    "starts_flush": abs(first_dx) < 8.0 and not pp.startswith(("•", "●")),
                    "ends_near_right": (cx1 - pg[-1]["x1"]) < 32.0,
                    "is_exercise": is_ex,
                    "notes": pn,
                })

        col_items.sort(key=lambda it: it["y"])
        return col_items

    # --- 4. Assemble Page Columns ---
    if profile.layout == "sidenote":
        m_lines = [l for l in pre_ex_lines if l["x0"] >= main_x0 - 4.0 and l["x1"] <= main_x1 + 4.0]
        cx0 = min((l["x0"] for l in m_lines if l["w"] > 40), default=main_x0 + 4.0)
        cx1 = max((l["x1"] for l in m_lines if l["w"] > 40), default=main_x1 - 4.0)
        page_items.extend(parse_col(m_lines, cx0, cx1, is_ex=False))
        if ex_split_y < H:
            ex_lines = [l for l in lines if l["y0"] >= ex_split_y and not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)]
            ex_l = [l for l in ex_lines if (l["x0"] + l["x1"]) * 0.5 < 0.50 * W]
            ex_r = [l for l in ex_lines if (l["x0"] + l["x1"]) * 0.5 >= 0.50 * W]
            lx0 = min((l["x0"] for l in ex_l if l["w"] > 35), default=0.04 * W)
            lx1 = max((l["x1"] for l in ex_l if l["w"] > 35), default=0.49 * W)
            rx0 = min((l["x0"] for l in ex_r if l["w"] > 35), default=0.51 * W)
            rx1 = max((l["x1"] for l in ex_r if l["w"] > 35), default=0.96 * W)
            for it in parse_col(ex_l, lx0, lx1, is_ex=True):
                it["ex_col"] = 0
                page_items.append(it)
            for it in parse_col(ex_r, rx0, rx1, is_ex=True):
                it["ex_col"] = 1
                page_items.append(it)
    elif profile.layout == "two_col":
        body_lines = [l for l in pre_ex_lines if not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)]
        mid_x = 0.50 * W
        cross = [l for l in body_lines if l["x0"] < mid_x - 10 and l["x1"] > mid_x + 10]
        left_cand = [l for l in body_lines if l["x1"] <= mid_x + 4]
        right_cand = [l for l in body_lines if l["x0"] >= mid_x - 4]
        if len(left_cand) >= 5 and len(right_cand) >= 5 and len(cross) <= 0.25 * len(body_lines):
            # Render any full-width header/opener lines above first 2-col row first
            top_cross_y = max((l["y1"] for l in cross if l["y0"] < 0.35 * H), default=header_y)
            top_lines = [l for l in body_lines if l["y1"] <= top_cross_y + 2]
            if top_lines:
                page_items.extend(parse_col(top_lines, 0.04 * W, 0.96 * W, is_ex=False))
            l_col = [l for l in left_cand if l["y0"] > top_cross_y + 2]
            r_col = [l for l in right_cand if l["y0"] > top_cross_y + 2]
            for it in parse_col(l_col, 0.04 * W, 0.49 * W, is_ex=False):
                it["ex_col"] = 0
                page_items.append(it)
            for it in parse_col(r_col, 0.51 * W, 0.96 * W, is_ex=False):
                it["ex_col"] = 1
                page_items.append(it)
        else:
            cx0 = min((l["x0"] for l in body_lines if l["w"] > 40), default=0.05 * W)
            cx1 = max((l["x1"] for l in body_lines if l["w"] > 40), default=0.95 * W)
            page_items.extend(parse_col(body_lines, cx0, cx1, is_ex=False))
    else:
        body_lines = [l for l in pre_ex_lines if not any(_rect_overlap_ratio(l["bbox"], er) > 0.35 for er in exclude_rects)]
        cx0 = min((l["x0"] for l in body_lines if l["w"] > 40), default=0.05 * W)
        cx1 = max((l["x1"] for l in body_lines if l["w"] > 40), default=0.95 * W)
        page_items.extend(parse_col(body_lines, cx0, cx1, is_ex=False))

    # Attach sidenotes
    emitted_notes: set[str] = set()
    final_items: list[dict] = []
    for it in page_items:
        final_items.append(it)
        for nid in it.get("notes", []):
            if nid in page_sidenotes and nid not in emitted_notes:
                emitted_notes.add(nid)
                sn = page_sidenotes[nid]
                final_items.append({
                    "kind": "callout",
                    "markup": f"<b>[Note {sn['num']}]</b> {sn['markup']}",
                    "plain": f"[Note {sn['num']}] {sn['plain']}",
                    "page": pdf_p,
                    "y": it["y"] + 0.1,
                    "is_exercise": it.get("is_exercise", False),
                })

    for nid, sn in sorted(page_sidenotes.items(), key=lambda kv: kv[1]["y"]):
        if nid not in emitted_notes:
            final_items.append({
                "kind": "callout",
                "markup": f"<b>[Note {sn['num']}]</b> {sn['markup']}",
                "plain": f"[Note {sn['num']}] {sn['plain']}",
                "page": pdf_p,
                "y": sn["y"],
            })

    ends_in_ex = (ex_split_y < H) and (not is_chapter_opener)
    return page_figs, final_items, ends_in_ex


def _merge_cross_page_paras(items: list[dict], is_zh: bool) -> list[dict]:
    if not items:
        return items
    merged: list[dict] = []
    for curr in items:
        is_ex_curr = curr.get("is_exercise", False)
        can_ex_cont = (
            is_ex_curr
            and not EX_ITEM_RE.match(curr.get("plain", ""))
            and not re.match(r"^(?:\([a-z]\)|▷)", curr.get("plain", ""))
            and not curr.get("is_indented", False)
        )
        if (
            curr["kind"] == "para"
            and (
                (not curr.get("is_indented", False) and curr.get("starts_flush", False) and not is_ex_curr)
                or can_ex_cont
            )
        ):
            target_idx = None
            for k in range(len(merged) - 1, -1, -1):
                if merged[k]["kind"] == "callout" and merged[k]["page"] == curr["page"] - 1:
                    continue
                if (
                    merged[k]["kind"] == "para"
                    and (
                        merged[k]["page"] == curr["page"] - 1
                        or (is_ex_curr and merged[k]["page"] == curr["page"] and curr.get("ex_col", 0) > merged[k].get("ex_col", 0))
                    )
                    and merged[k].get("ends_near_right", False)
                    and (merged[k].get("is_exercise", False) == is_ex_curr)
                    and not merged[k].get("plain", "").rstrip().endswith((".", "。", "?", "？", "!", "！"))
                ):
                    target_idx = k
                break
            if target_idx is not None:
                prev = merged[target_idx]
                hj, pj, _ = _join_lines_html(
                    [(prev["markup"], prev["plain"], []), (curr["markup"], curr["plain"], [])],
                    is_zh=is_zh,
                )
                prev["markup"] = hj
                prev["plain"] = pj
                prev["ends_near_right"] = curr.get("ends_near_right", False)
                continue
        merged.append(curr)
    return merged


def convert_native_pdf(
    input_pdf: str,
    output_pdf: str,
    profile: BookProfile,
    start_page: int = 1,
    end_page: int = 0,
    font_size: float = 13.5,
    color_mode: str = "auto",
    on_progress=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    register_all_fonts()
    MISSING_GLYPHS.clear()
    is_zh = (profile.language == "zh")
    body_font = FONT_REGISTRY["body_zh"] if is_zh else FONT_REGISTRY["body_en"]
    sans_font = FONT_REGISTRY["sans_zh"] if is_zh else FONT_REGISTRY["sans_en"]
    bold_sans = f"{sans_font}-Bold" if sans_font in ("ArialUni", "CJKSans") else "Helvetica-Bold"

    doc = pymupdf.open(input_pdf)
    total_p = len(doc)
    sp = max(1, start_page)
    ep = min(total_p, end_page) if end_page > 0 else total_p
    orig_toc = doc.get_toc()

    fig_index: dict[str, dict] = {}
    all_items: list[dict] = []
    in_ex = False
    n_scan = ep - sp + 1

    for idx, pno in enumerate(range(sp - 1, ep), start=1):
        if cancel_event and cancel_event.is_set():
            doc.close()
            raise RuntimeError("Cancelled by user")
        pfigs, pitems, in_ex = _process_native_page(doc[pno], pno, profile, color_mode, in_ex)
        fig_index.update(pfigs)
        all_items.extend(pitems)
        if on_progress and (idx % 5 == 0 or idx == n_scan):
            on_progress(idx / float(n_scan) * 0.70, f"解析页面 {idx}/{n_scan} (PDF p.{pno + 1})")

    doc.close()
    all_items = _merge_cross_page_paras(all_items, is_zh=is_zh)

    globally_ref: set[str] = set()
    for it in all_items:
        pt = it.get("plain", "")
        if pt:
            for r in _find_refs(pt):
                if r in fig_index:
                    globally_ref.add(r)

    for fid, finfo in fig_index.items():
        if fid not in globally_ref:
            all_items.append({"kind": "standalone_fig", "fid": fid, "page": finfo["page"], "y": finfo["y"], "plain": fid})

    all_items.sort(key=lambda x: (x["page"], x.get("ex_col", 0), x.get("y", 0.0)))

    ww = "CJK" if is_zh else None
    style_ch_head = ParagraphStyle(
        "UChHead", fontName=bold_sans, fontSize=16.5, leading=22.0,
        textColor=HexColor("#0F172A"), backColor=HexColor("#EFF6FF"),
        borderPadding=(10, 10, 10, 10), spaceBefore=12, spaceAfter=12, alignment=TA_LEFT,
        wordWrap=ww,
    )
    style_heading = ParagraphStyle(
        "UHead", fontName=bold_sans, fontSize=font_size + 1.0, leading=round((font_size + 1.0) * 1.32, 1),
        textColor=HexColor("#1E3A8A"), spaceBefore=10, spaceAfter=5, alignment=TA_LEFT,
        wordWrap=ww,
    )
    style_body = ParagraphStyle(
        "UBody", fontName=body_font, fontSize=font_size, leading=round(font_size * 1.46, 1),
        textColor=HexColor("#1E293B"), spaceAfter=7, alignment=TA_LEFT if is_zh else TA_JUSTIFY,
        allowWidows=0, allowOrphans=0, wordWrap=ww,
    )
    style_ex = ParagraphStyle(
        "UEx", fontName=body_font, fontSize=font_size - 0.5, leading=round((font_size - 0.5) * 1.42, 1),
        textColor=HexColor("#1E293B"), spaceAfter=7, alignment=TA_LEFT, allowWidows=0, allowOrphans=0,
        wordWrap=ww,
    )
    style_callout = ParagraphStyle(
        "UCallout", fontName=body_font, fontSize=11.0, leading=15.4,
        textColor=HexColor("#334155"), backColor=HexColor("#F8FAFC"),
        borderPadding=(6, 9, 6, 9), leftIndent=8, spaceBefore=3, spaceAfter=7, alignment=TA_LEFT,
        wordWrap=ww,
    )
    style_caption = ParagraphStyle(
        "UCap", fontName=body_font, fontSize=11.0, leading=15.2,
        textColor=HexColor("#334155"), spaceBefore=3, spaceAfter=8, alignment=TA_LEFT,
        wordWrap=ww,
    )
    style_meta = ParagraphStyle("UMeta", fontName=sans_font, fontSize=8.0, leading=10.5, textColor=HexColor("#64748B"), spaceAfter=3)
    style_fig_tag = ParagraphStyle("UFigTag", fontName=bold_sans, fontSize=9.5, leading=13.0, textColor=HexColor("#2563EB"), spaceBefore=4, spaceAfter=4)

    story = []
    usable_h = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM
    last_orig_p = None
    pending_prefix: list = []
    curr_page_h = 0.0
    emitted_figs: set[str] = set()
    seen_bm: set[str] = set()
    orig_to_mobile: dict[int, int] = {}
    has_orig_toc = len(orig_toc) >= 3

    def flow_h(fl) -> float:
        _, h = fl.wrap(CONTENT_W, usable_h)
        st = getattr(fl, "style", None)
        return h + (getattr(st, "spaceBefore", 0) or 0) + (getattr(st, "spaceAfter", 0) or 0)

    def make_p(mk: str, pl: str, st: ParagraphStyle) -> Paragraph:
        cls = SmartCJKParagraph if is_zh else Paragraph
        try:
            return cls(mk, st)
        except Exception:
            return cls(escape_with_fallback(pl, prefer_cjk=is_zh), st)

    def adv(bh: float, nf: set[str]):
        nonlocal curr_page_h
        if curr_page_h > 0 and curr_page_h + bh > usable_h:
            curr_page_h = min(bh, usable_h)
        else:
            curr_page_h += bh
        emitted_figs.update(nf)

    def fig_flows(fid: str, pref: str) -> tuple[list, float, float]:
        fi = fig_index[fid]
        ir = ImageReader(io.BytesIO(fi["img"]))
        iw, ih = ir.getSize()
        dw = min(CONTENT_W, iw * (72.0 / FIG_DPI) * 1.15)
        dh = dw * (ih / float(iw))
        max_h = usable_h * 0.52
        if dh > max_h:
            s = max_h / dh
            dw *= s
            dh *= s
        if is_zh:
            num_id = fid.replace("FIG:", "").replace("TABLE:", "")
            tag_label = f"{'关联' if pref else ''}{'表' if fid.startswith('TABLE:') else '图'} {num_id}"
            tp = Paragraph(f"[{tag_label}]", style_fig_tag)
        else:
            disp = fid.replace("FIG:", "Fig. ").replace("TABLE:", "Table ")
            kind_w = "Table" if fid.startswith("TABLE:") else "Figure"
            tp = Paragraph(f"[{pref}{kind_w}: {disp}]", style_fig_tag)
        cp = make_p(fi["cap_html"], fi["cap_plain"], style_caption)
        return [(fid, tp, fi["img"], dw, dh, cp)], flow_h(tp) + flow_h(cp) + 8.0, dh

    for idx_it, item in enumerate(all_items):
        kind = item["kind"]
        orig_p = item["page"]

        if orig_p != last_orig_p:
            pending_prefix.append(PageMapFlowable(orig_p, orig_to_mobile))
            pending_prefix.append(Paragraph(f"PDF p.{orig_p}", style_meta))
            last_orig_p = orig_p

        if kind == "chapter_heading":
            if not has_orig_toc:
                pending_prefix.append(BookmarkFlowable(f"bm_{idx_it}", item["plain"], 0, seen_bm))
            pending_prefix.append(make_p(item["markup"], item["plain"], style_ch_head))
            continue

        if kind == "heading":
            if not has_orig_toc:
                lvl = 2 if re.match(r"^\d+\.\d+\.\d+\b", item["plain"]) else 1
                pending_prefix.append(BookmarkFlowable(f"bm_{idx_it}", item["plain"], lvl, seen_bm))
            pending_prefix.append(make_p(item["markup"], item["plain"], style_heading))
            continue

        if kind == "standalone_fig":
            if item["fid"] in emitted_figs:
                continue
            prefix = pending_prefix
            pending_prefix = []
            fs, fh, ih = fig_flows(item["fid"], "")
            for f_id, tp, ib, dw, dh, cp in fs:
                grp_h = sum(flow_h(f) for f in prefix) + fh + ih
                if curr_page_h > 0 and curr_page_h + grp_h > usable_h:
                    curr_page_h = 0.0
                story.append(KeepTogether(prefix + [tp, RLImage(io.BytesIO(ib), width=dw, height=dh), cp]))
                adv(grp_h, {f_id})
            continue

        if kind == "exercise_table":
            prefix = pending_prefix
            pending_prefix = []
            ir = ImageReader(io.BytesIO(item["img"]))
            iw, ih = ir.getSize()
            dw = min(CONTENT_W * 0.75, iw * (72.0 / FIG_DPI) * 1.25)
            dh = dw * (ih / float(iw))
            story.append(KeepTogether(prefix + [Spacer(1, 4), RLImage(io.BytesIO(item["img"]), width=dw, height=dh, hAlign="CENTER"), Spacer(1, 6)]))
            adv(sum(flow_h(f) for f in prefix) + dh + 10.0, set())
            continue

        if kind == "equation":
            prefix = pending_prefix
            pending_prefix = []
            sc = font_size / 10.0
            dw = item["w_pt"] * sc
            dh = item["h_pt"] * sc
            if dw > CONTENT_W:
                s = CONTENT_W / dw
                dw *= s
                dh *= s
            max_eh = usable_h * 0.35
            if dh > max_eh:
                s = max_eh / dh
                dw *= s
                dh *= s
            eq_h = sum(flow_h(f) for f in prefix) + dh + 9.0
            if curr_page_h > 0 and curr_page_h + eq_h > usable_h:
                curr_page_h = 0.0
            story.append(KeepTogether(prefix + [Spacer(1, 3), RLImage(io.BytesIO(item["img"]), width=dw, height=dh, hAlign="CENTER"), Spacer(1, 6)]))
            adv(eq_h, set())
            continue

        if kind == "callout":
            pf = make_p(item["markup"], item["plain"], style_callout)
            prefix = pending_prefix
            pending_prefix = []
            story.append(KeepTogether(prefix + [pf]))
            adv(sum(flow_h(f) for f in prefix) + flow_h(pf), set())
            continue

        pf = make_p(item["markup"], item["plain"], style_ex if item.get("is_exercise") else style_body)
        prefix = pending_prefix
        pending_prefix = []
        base_h = sum(flow_h(f) for f in prefix) + flow_h(pf)
        if curr_page_h > 0 and curr_page_h + base_h > usable_h:
            curr_page_h = 0.0

        refs = [r for r in _find_refs(item["plain"]) if r in fig_index and r not in emitted_figs]
        if base_h > usable_h * 0.92:
            story.extend(prefix + [pf])
        else:
            story.append(KeepTogether(prefix + [pf]))
        adv(base_h, set())

        if refs:
            prepared = []
            for r in refs:
                fs, _, _ = fig_flows(r, "Referenced ")
                prepared.extend(fs)
            for fid, tp, ib, dw, dh, cp in prepared:
                if fid in emitted_figs:
                    continue
                story.append(KeepTogether([tp, RLImage(io.BytesIO(ib), width=dw, height=dh), cp]))
                adv(flow_h(tp) + flow_h(cp) + dh + 8.0, {fid})

    if pending_prefix:
        story.extend(pending_prefix)

    if on_progress:
        on_progress(0.85, "正在排版渲染输出 PDF...")

    os.makedirs(os.path.dirname(os.path.abspath(output_pdf)), exist_ok=True)
    pdf_doc = BaseDocTemplate(
        output_pdf,
        pagesize=(PAGE_W, PAGE_H),
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
    )
    frame = Frame(MARGIN_X, MARGIN_BOTTOM, CONTENT_W, PAGE_H - MARGIN_TOP - MARGIN_BOTTOM, id="normal")
    pdf_doc.addPageTemplates([PageTemplate(id="mobile", frames=[frame])])
    pdf_doc.build(story)

    remapped_toc = remap_toc(orig_toc, orig_to_mobile, sp, ep) if has_orig_toc else []
    book_name = os.path.splitext(os.path.basename(input_pdf))[0]
    stamp_footers_and_toc(output_pdf, remapped_toc, title=f"{book_name} (Mobile)")

    out_doc = pymupdf.open(output_pdf)
    out_pages = len(out_doc)
    out_toc_n = len(out_doc.get_toc())
    out_doc.close()

    if on_progress:
        on_progress(1.0, f"完成 ({out_pages} 页)")

    return {
        "engine": "native",
        "output": output_pdf,
        "pages": out_pages,
        "size_mb": round(os.path.getsize(output_pdf) / (1024 * 1024), 2),
        "bookmarks": out_toc_n,
        "figures": len(fig_index),
        "equations": sum(1 for it in all_items if it["kind"] == "equation"),
        "missing_glyphs": sorted(MISSING_GLYPHS),
    }
