#!/usr/bin/env python3
"""
Unified CLI and orchestration API for pdf2mobile.
Supports single PDF or folder batch conversion with automatic layout/type profiling.
"""

import argparse
import json
import os
import sys
import threading
import time

# Ensure parent folder of `pdf2mobile` is on sys.path even when invoked as `python path/to/cli.py`
_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pdf2mobile.native_engine import convert_native_pdf
from pdf2mobile.profiler import BookProfile, profile_pdf
from pdf2mobile.scan_engine import convert_scan_pdf, render_scan_chunk


def convert_one_book(
    input_pdf: str,
    output_pdf: str,
    mode: str = "auto",
    color_mode: str = "auto",
    font_size: float = 13.5,
    start_page: int = 1,
    end_page: int = 0,
    workers: int = 0,
    on_progress=None,
    on_log=None,
    cancel_event: threading.Event | None = None,
) -> dict:
    def log(msg: str):
        if on_log:
            on_log(msg)
        else:
            print(msg, flush=True)

    t0 = time.time()
    log(f"正在自动分析版式: {os.path.basename(input_pdf)} ...")
    if on_progress:
        on_progress(0.03, "正在分析版式与字体特征...")

    prof = profile_pdf(input_pdf)
    chosen_engine = prof.pdf_type if mode == "auto" else mode
    log(
        f"  [自动识别] 类型={prof.pdf_type}"
        f"{'(含隐藏OCR层)' if prof.has_hidden_ocr else ''}, "
        f"语言={prof.language}, 版式={prof.layout}, "
        f"彩色={'是' if prof.has_color else '否'}, 原目录={prof.toc_count}条, "
        f"总页数={prof.total_pages} -> 选用引擎: {chosen_engine}"
    )

    if cancel_event and cancel_event.is_set():
        raise RuntimeError("Cancelled by user")

    if chosen_engine == "native":
        res = convert_native_pdf(
            input_pdf,
            output_pdf,
            prof,
            start_page=start_page,
            end_page=end_page,
            font_size=font_size,
            color_mode=color_mode,
            on_progress=lambda p, m: on_progress(0.05 + 0.95 * p, m) if on_progress else None,
            cancel_event=cancel_event,
        )
    else:
        res = convert_scan_pdf(
            input_pdf,
            output_pdf,
            prof,
            start_page=start_page,
            end_page=end_page,
            color_mode=color_mode,
            workers=workers,
            on_progress=lambda p, m: on_progress(0.05 + 0.95 * p, m) if on_progress else None,
            cancel_event=cancel_event,
        )

    dt = time.time() - t0
    res["elapsed_s"] = round(dt, 1)
    res["profile"] = prof.__dict__
    log(
        f"  [完成] {os.path.basename(output_pdf)}: {res['pages']} 页, "
        f"{res['size_mb']:.2f} MB, 书签 {res['bookmarks']} 条, "
        f"插图 {res['figures']} 幅, 公式 {res['equations']} 个, 耗时 {dt:.1f}s"
    )
    if res.get("missing_glyphs"):
        log(f"  [提示] 未映射字形: {res['missing_glyphs']}")
    return res


def collect_pdf_inputs(target: str, recursive: bool = False) -> list[str]:
    if os.path.isfile(target):
        return [os.path.abspath(target)]
    pdfs: list[str] = []
    if recursive:
        for root, _, files in os.walk(target):
            for fn in sorted(files):
                if fn.lower().endswith(".pdf") and not fn.lower().endswith("_mobile.pdf"):
                    pdfs.append(os.path.join(root, fn))
    else:
        for fn in sorted(os.listdir(target)):
            p = os.path.join(target, fn)
            if os.path.isfile(p) and fn.lower().endswith(".pdf") and not fn.lower().endswith("_mobile.pdf"):
                pdfs.append(p)
    return pdfs


def main():
    parser = argparse.ArgumentParser(description="pdf2mobile: Universal automated PDF-to-mobile converter.")
    parser.add_argument("target", nargs="?", help="Input PDF file or folder containing PDFs")
    parser.add_argument("--input", dest="input_flag", default="", help="Input PDF path (optional alternative to positional)")
    parser.add_argument("--output", default="", help="Output PDF path (single-file mode)")
    parser.add_argument("--out-dir", default="", help="Output directory (defaults to '<target_dir>/mobile_pdfs' or alongside input)")
    parser.add_argument("--mode", choices=["auto", "native", "scan"], default="auto")
    parser.add_argument("--color", choices=["auto", "gray", "color"], default="auto")
    parser.add_argument("--font-size", type=float, default=13.5)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers for scan engine (0 = auto)")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")

    # Internal subprocess mode for scan chunk parallelism
    parser.add_argument("--scan-chunk-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--meta-json", default="", help=argparse.SUPPRESS)
    parser.add_argument("--profile-json", default="", help=argparse.SUPPRESS)

    args = parser.parse_args()

    if args.scan_chunk_worker:
        with open(args.profile_json, "r", encoding="utf-8") as pf:
            pdata = json.load(pf)
        prof = BookProfile(**pdata)
        render_scan_chunk(
            args.input_flag,
            args.output,
            args.meta_json,
            prof,
            args.start,
            args.end,
            color_mode=args.color,
            threads=2,
        )
        return

    src = args.input_flag or args.target
    if not src:
        parser.print_help()
        sys.exit(1)

    inputs = collect_pdf_inputs(src, recursive=args.recursive)
    if not inputs:
        print(f"未找到可处理的 PDF 文件: {src}", flush=True)
        sys.exit(1)

    if len(inputs) == 1 and args.output:
        jobs = [(inputs[0], os.path.abspath(args.output))]
    else:
        out_dir = args.out_dir
        if not out_dir:
            base = os.path.dirname(inputs[0]) if os.path.isfile(src) else os.path.abspath(src)
            out_dir = os.path.join(base, "mobile_pdfs")
        os.makedirs(out_dir, exist_ok=True)
        jobs = []
        for ip in inputs:
            stem = os.path.splitext(os.path.basename(ip))[0]
            jobs.append((ip, os.path.join(out_dir, f"{stem}_Mobile.pdf")))

    print(f"=== pdf2mobile 共 {len(jobs)} 个任务 ===", flush=True)
    for idx, (ip, op) in enumerate(jobs, start=1):
        if args.skip_existing and os.path.exists(op) and os.path.getsize(op) > 2048:
            print(f"[{idx}/{len(jobs)}] 跳过已存在: {os.path.basename(op)}", flush=True)
            continue
        print(f"\n[{idx}/{len(jobs)}] 开始处理: {os.path.basename(ip)}", flush=True)
        convert_one_book(
            ip,
            op,
            mode=args.mode,
            color_mode=args.color,
            font_size=args.font_size,
            start_page=args.start,
            end_page=args.end,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
