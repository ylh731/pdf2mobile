# pdf2mobile — 教材 PDF 手机大字版全自动转换器

专为理工科中英文教材打造的**零配置、纯 CPU、双引擎** PDF 手机竖屏（9:16）重排工具。  
自动区分原生矢量 PDF、纯扫描版与含隐藏 OCR 层的伪矢量扫描版，在手机端提供大字舒适排版的同时，保证数学公式、电路图与表格**零幻觉、不劈裂**。

---

## 核心特性

- **全自动书籍体检（`profiler.py`）**：自动识别原生矢量 / 扫描版 / 含隐藏 OCR 层扫描版（全页底图覆盖率检测）、中英文语种、单栏 / 双栏 / 奇偶交替宽边注（Sidenote）版式、正文字号与原书目录。
- **双引擎智能分流**：
  - **原生矢量引擎（`native_engine.py`）**：可复制文本重排、牛津宽边注自动转文内 `[Note N]` 卡片、双栏习题独立切分、完整中文全角标点避头尾（Kinsoku）、自定义数学字体与行间公式 260 DPI 高清矢量裁切。
  - **扫描重排引擎（`scan_engine.py`）**：局部光照均衡与纠偏、按行动态识别双栏正文与跨栏大电路图、英文词块连字符拼接与中文单字/标点防拆切、多进程分块并行与断点续传。
- **智能色彩保留（`common.py`）**：正文与黑白线图采用 16 级灰度高压缩；含彩色内容的插图/照片通过 HSV 饱和度自动检测保留原 RGB 全彩。
- **图文就近对齐与目录重映射**：根据正文中的 `Fig.` / `Table` / `图` 引用自动就近附带插图并全局去重，同时将原书大纲书签精确映射到手机版新页码。
- **桌面 GUI + 批量 CLI**：提供开箱即用的 `tkinter` 中文桌面界面（[gui.py](gui.py)）与双击启动脚本（[启动PDF手机版转换器.bat](启动PDF手机版转换器.bat)），也支持单本与整文件夹批量命令行转换。

---

## 安装依赖

需要 Python 3.10+ 环境（Windows 推荐自带宋体/微软雅黑/Times New Roman 字体）：

```powershell
pip install -r requirements.txt
```

---

## 快速使用

### 方式一：桌面图形界面（推荐）
Windows 下直接双击运行：

```text
启动PDF手机版转换器.bat
```

或运行：

```powershell
python gui.py
```

### 方式二：命令行（单本 / 批量）

```powershell
# 1. 转换单本教材（自动识别版式与色彩）
python -m pdf2mobile "你的教材.pdf"

# 2. 仅试跑第 1–20 页预览效果
python -m pdf2mobile "你的教材.pdf" --start 1 --end 20 --output "预览_Mobile.pdf"

# 3. 批量转换整个文件夹并跳过已转换文件
python -m pdf2mobile "D:\教材合集" --out-dir "D:\手机版教材输出" --skip-existing
```

---

## 目录结构

```text
pdf2mobile/
├── __init__.py                 # 包导出与版本信息
├── __main__.py                 # python -m pdf2mobile 入口
├── cli.py                      # 命令行与批量调度入口
├── gui.py                      # 中文 tkinter 桌面窗口
├── profiler.py                 # 全自动书籍体检器
├── native_engine.py            # 原生矢量重排引擎
├── scan_engine.py              # 扫描 / OCR 层切词重排引擎
├── common.py                   # 字体、智能色彩、目录重映射等公共模块
├── 启动PDF手机版转换器.bat      # Windows 一键启动脚本
├── requirements.txt            # Python 依赖清单
├── LICENSE                     # MIT 开源协议
└── 样本预览/                    # 4 类典型教材零配置实测样本
```
