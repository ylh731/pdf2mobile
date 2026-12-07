#!/usr/bin/env python3
"""
Desktop GUI for pdf2mobile.
Double-click 启动PDF手机版转换器.bat (or run python gui.py) to convert single PDFs
or entire folders of textbooks with zero manual configuration.
"""

import ctypes
import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pdf2mobile.cli import collect_pdf_inputs, convert_one_book


class PDF2MobileApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PDF 手机大字版全自动转换器 (pdf2mobile)")
        self.root.geometry("840x640")
        self.root.minsize(720, 560)

        self.msg_queue: queue.Queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker_thread: threading.Thread | None = None
        self.last_out_dir: str = ""

        self.input_var = tk.StringVar(value=r"e:\网页\原版教材合集")
        self.out_dir_var = tk.StringVar(value=r"e:\网页\手机版教材输出")
        self.is_folder_var = tk.BooleanVar(value=False)
        self.mode_var = tk.StringVar(value="auto")
        self.color_var = tk.StringVar(value="auto")
        self.font_size_var = tk.StringVar(value="13.5")
        self.start_page_var = tk.StringVar(value="1")
        self.end_page_var = tk.StringVar(value="0")
        self.workers_var = tk.StringVar(value="0")
        self.skip_var = tk.BooleanVar(value=True)
        self.status_var = tk.StringVar(value="就绪 — 选择 PDF 文件或文件夹即可一键全自动转换")
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_ui()
        self.root.after(100, self._poll_queue)

    def _build_ui(self):
        style = ttk.Style()
        try:
            style.theme_use("vista")
        except Exception:
            pass

        pad = {"padx": 10, "pady": 6}
        main = ttk.Frame(self.root, padding=14)
        main.pack(fill=tk.BOTH, expand=True)

        # Header
        hdr = ttk.Label(main, text="PDF 手机大字版全自动转换器", font=("Microsoft YaHei UI", 15, "bold"))
        hdr.pack(anchor=tk.W)
        sub = ttk.Label(
            main,
            text="自动识别原生矢量 / 纯扫描 / 含隐藏OCR层、单栏 / 双栏 / 边栏注释、中英文及彩色插图",
            font=("Microsoft YaHei UI", 9),
            foreground="#475569",
        )
        sub.pack(anchor=tk.W, pady=(2, 10))

        # Source & Output selection
        io_frame = ttk.LabelFrame(main, text="文件与输出目录", padding=10)
        io_frame.pack(fill=tk.X, pady=(0, 8))
        io_frame.columnconfigure(1, weight=1)

        ttk.Label(io_frame, text="输入路径:").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(io_frame, textvariable=self.input_var).grid(row=0, column=1, sticky=tk.EW, padx=6, pady=4)
        btn_box = ttk.Frame(io_frame)
        btn_box.grid(row=0, column=2, sticky=tk.E)
        ttk.Button(btn_box, text="选单个PDF", command=self._pick_file).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(btn_box, text="选文件夹", command=self._pick_folder).pack(side=tk.LEFT)

        ttk.Label(io_frame, text="输出目录:").grid(row=1, column=0, sticky=tk.W, pady=4)
        ttk.Entry(io_frame, textvariable=self.out_dir_var).grid(row=1, column=1, sticky=tk.EW, padx=6, pady=4)
        ttk.Button(io_frame, text="浏览...", command=self._pick_out_dir).grid(row=1, column=2, sticky=tk.E)

        # Options
        opt_frame = ttk.LabelFrame(main, text="转换参数（默认全自动即可）", padding=10)
        opt_frame.pack(fill=tk.X, pady=(0, 8))

        r0 = ttk.Frame(opt_frame)
        r0.pack(fill=tk.X, pady=2)
        ttk.Label(r0, text="引擎模式:").pack(side=tk.LEFT)
        ttk.Combobox(r0, textvariable=self.mode_var, values=["auto", "native", "scan"], width=9, state="readonly").pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(r0, text="色彩模式:").pack(side=tk.LEFT)
        ttk.Combobox(r0, textvariable=self.color_var, values=["auto", "gray", "color"], width=9, state="readonly").pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(r0, text="矢量字号(pt):").pack(side=tk.LEFT)
        ttk.Spinbox(r0, from_=10.5, to=18.0, increment=0.5, textvariable=self.font_size_var, width=6).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Checkbutton(r0, text="跳过已转换文件", variable=self.skip_var).pack(side=tk.LEFT)

        r1 = ttk.Frame(opt_frame)
        r1.pack(fill=tk.X, pady=(6, 2))
        ttk.Label(r1, text="起始页:").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.start_page_var, width=6).pack(side=tk.LEFT, padx=(4, 12))
        ttk.Label(r1, text="结束页 (0=全书):").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.end_page_var, width=6).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(r1, text="扫描并行进程 (0=自动):").pack(side=tk.LEFT)
        ttk.Spinbox(r1, from_=0, to=8, increment=1, textvariable=self.workers_var, width=5).pack(side=tk.LEFT, padx=4)

        # Action buttons
        act = ttk.Frame(main)
        act.pack(fill=tk.X, pady=(2, 8))
        self.btn_start = ttk.Button(act, text="开始全自动转换", command=self._start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_cancel = ttk.Button(act, text="停止任务", command=self._cancel, state=tk.DISABLED)
        self.btn_cancel.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(act, text="打开输出文件夹", command=self._open_out_dir).pack(side=tk.LEFT)

        # Progress
        prog_frame = ttk.Frame(main)
        prog_frame.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(prog_frame, textvariable=self.status_var, font=("Microsoft YaHei UI", 9)).pack(anchor=tk.W, pady=(0, 4))
        ttk.Progressbar(prog_frame, variable=self.progress_var, maximum=100.0).pack(fill=tk.X)

        # Log area
        log_frame = ttk.LabelFrame(main, text="运行日志", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_box = scrolledtext.ScrolledText(log_frame, font=("Consolas", 9), state=tk.DISABLED, wrap=tk.WORD)
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def _pick_file(self):
        p = filedialog.askopenfilename(title="选择教材 PDF 文件", filetypes=[("PDF 文件", "*.pdf")])
        if p:
            self.input_var.set(os.path.normpath(p))

    def _pick_folder(self):
        d = filedialog.askdirectory(title="选择包含 PDF 教材的文件夹")
        if d:
            self.input_var.set(os.path.normpath(d))

    def _pick_out_dir(self):
        d = filedialog.askdirectory(title="选择输出目录")
        if d:
            self.out_dir_var.set(os.path.normpath(d))

    def _open_out_dir(self):
        d = self.last_out_dir or self.out_dir_var.get().strip()
        if d and os.path.isdir(d):
            os.startfile(d)
        else:
            messagebox.showinfo("提示", f"输出目录尚不存在：\n{d}")

    def _append_log(self, text: str):
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.insert(tk.END, text + "\n")
        self.log_box.see(tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def _start(self):
        src = self.input_var.get().strip()
        out_dir = self.out_dir_var.get().strip()
        if not src or not os.path.exists(src):
            messagebox.showerror("错误", "请选择有效的输入 PDF 文件或文件夹。")
            return
        if not out_dir:
            messagebox.showerror("错误", "请指定输出目录。")
            return

        inputs = collect_pdf_inputs(src, recursive=False)
        if not inputs:
            messagebox.showwarning("提示", "所选路径下未找到可转换的 PDF 文件。")
            return

        try:
            fs = float(self.font_size_var.get())
            sp = int(self.start_page_var.get())
            ep = int(self.end_page_var.get())
            wk = int(self.workers_var.get())
        except ValueError:
            messagebox.showerror("错误", "字号/页码/进程数格式无效。")
            return

        self.cancel_event.clear()
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_cancel.configure(state=tk.NORMAL)
        self.progress_var.set(0.0)
        self.last_out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

        mode = self.mode_var.get()
        color_mode = self.color_var.get()
        skip_exist = self.skip_var.get()

        def worker():
            tot = len(inputs)
            ok_cnt = 0
            for idx, ip in enumerate(inputs, start=1):
                if self.cancel_event.is_set():
                    break
                stem = os.path.splitext(os.path.basename(ip))[0]
                op = os.path.join(out_dir, f"{stem}_Mobile.pdf")
                if skip_exist and os.path.exists(op) and os.path.getsize(op) > 2048:
                    self.msg_queue.put(("log", f"[{idx}/{tot}] 跳过已存在: {os.path.basename(op)}"))
                    self.msg_queue.put(("prog", 100.0 * idx / tot, f"[{idx}/{tot}] 已跳过 {stem}"))
                    ok_cnt += 1
                    continue

                self.msg_queue.put(("log", f"\n[{idx}/{tot}] 开始转换: {os.path.basename(ip)}"))
                try:
                    def on_p(frac: float, msg: str):
                        overall = 100.0 * ((idx - 1) + frac) / tot
                        self.msg_queue.put(("prog", overall, f"[{idx}/{tot}] {msg}"))

                    convert_one_book(
                        ip,
                        op,
                        mode=mode,
                        color_mode=color_mode,
                        font_size=fs,
                        start_page=sp,
                        end_page=ep,
                        workers=wk,
                        on_progress=on_p,
                        on_log=lambda m: self.msg_queue.put(("log", m)),
                        cancel_event=self.cancel_event,
                    )
                    ok_cnt += 1
                except Exception as exc:
                    if self.cancel_event.is_set():
                        self.msg_queue.put(("log", "[已取消] 用户中止了转换任务。"))
                        break
                    self.msg_queue.put(("log", f"[失败] {os.path.basename(ip)}: {exc}"))

            self.msg_queue.put(("done", ok_cnt, tot))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()

    def _cancel(self):
        self.cancel_event.set()
        self.status_var.set("正在停止当前任务，请稍候...")
        self.btn_cancel.configure(state=tk.DISABLED)

    def _poll_queue(self):
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]
                if kind == "log":
                    self._append_log(item[1])
                elif kind == "prog":
                    self.progress_var.set(item[1])
                    self.status_var.set(item[2])
                elif kind == "done":
                    ok_c, tot_c = item[1], item[2]
                    self.btn_start.configure(state=tk.NORMAL)
                    self.btn_cancel.configure(state=tk.DISABLED)
                    if not self.cancel_event.is_set():
                        self.progress_var.set(100.0)
                        self.status_var.set(f"全部完成：成功转换 {ok_c}/{tot_c} 本")
                    else:
                        self.status_var.set(f"已中止：已完成 {ok_c}/{tot_c} 本")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    PDF2MobileApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
