# -*- coding: utf-8 -*-
"""web.latex —— 把文稿工作区的主稿编译成 PDF(只跑 LaTeX 引擎, 不跑任意命令)。

为什么单独一个模块: 编译是"起外部进程 + 写一串中间文件 + 解析日志", 和写作
流水线(读稿/生成/落盘)是两件事; 混进 web/writing.py 会让那边难测。

安全边界
--------
* 只接受工作区内的 ``.tex`` —— 复用 :func:`report_files.resolve_path` 的沙箱
  (禁路径穿越、禁运行时文件);
* 引擎与参数**写死**在本文件里, 调用方只能给文件名, 不能给命令/参数;
* 有超时; 同一时刻只编译一份 —— 两个请求同时跑会互相踩 ``.aux``,
  产出物可能对不上, 比慢更糟。

为什么不常驻编译: 每次写稿后自动编译要多等 3~10 秒, 而且写半章时必然编译失败。
所以做成"点一下编译", 把等待交给真正要看 PDF 的那一刻。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import report_files as rf

ENGINES = ("xelatex", "pdflatex")   # ctex 文档必须 xelatex; pdflatex 只作退路
TIMEOUT = 180                       # 单次编译上限(秒)
MAX_RUNS = 2                        # 有目录/交叉引用时要跑第二遍
LOG_TAIL = 4000                     # 失败时回给前端的日志尾巴(字符)

_RERUN = re.compile(r"Rerun to get|Label\(s\) may have changed|Please rerun", re.I)
# -file-line-error 下错误长这样: ./bad.tex:3: Undefined control sequence.
_LINE_ERR = re.compile(r"^\S.*?:\d+: .+")
_LOCK = threading.Lock()


def engine() -> Optional[str]:
    """可用的 LaTeX 引擎名; 没装 TeX 返回 None。"""
    for name in ENGINES:
        if shutil.which(name):
            return name
    return None


def _decode(raw: bytes) -> str:
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _errors(log: str, limit: int = 4) -> List[str]:
    """从 xelatex 日志里挑错误行(给人看的摘要)。

    两种形态都要认: 传统 ``! Undefined control sequence``, 以及加了
    ``-file-line-error`` 之后的 ``./bad.tex:3: Undefined control sequence``。
    """
    out: List[str] = []
    for line in (log or "").splitlines():
        s = line.strip()
        if s.startswith("!") or _LINE_ERR.match(s):
            out.append(s[:240])
            if len(out) >= limit:
                break
    return out


def compile_tex(draft, name: str = "main.tex") -> Dict:
    """编译工作区里的 .tex, 返回状态字典(编译失败不抛异常, 把日志带回来)。

    返回 ``{ok, pdf, mtime, bytes, seconds, runs, engine, log_tail, errors, error}``:
    ok=True 时 ``pdf`` 是产出文件名(通常是 main.pdf), ``mtime`` 供前端做缓存穿透。
    """
    root = Path(draft)
    target = rf.resolve_path(root, name, for_write=False)   # 沙箱: 目录内 + 禁止运行时文件
    if target.suffix.lower() != ".tex":
        raise ValueError(f"只编译 .tex: {name!r}")
    if not target.is_file():
        return {"ok": False, "error": f"文件不存在: {name}"}
    exe = engine()
    if not exe:
        return {"ok": False,
                "error": "未找到 xelatex/pdflatex, 请先安装 TeX Live 并确认在 PATH 里"}

    pdf = target.with_suffix(".pdf")
    t0 = time.time()
    log = ""
    runs = 0
    with _LOCK:
        before = pdf.stat().st_mtime if pdf.is_file() else 0.0
        for runs in range(1, MAX_RUNS + 1):
            cmd = [exe, "-interaction=nonstopmode", "-halt-on-error",
                   "-file-line-error", target.name]
            try:
                proc = subprocess.run(cmd, cwd=str(root), stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, timeout=TIMEOUT)
            except subprocess.TimeoutExpired:
                return {"ok": False, "runs": runs,
                        "error": f"编译超时(>{TIMEOUT}s)",
                        "seconds": round(time.time() - t0, 1),
                        "log_tail": log[-LOG_TAIL:]}
            except OSError as exc:
                return {"ok": False, "error": f"起进程失败: {exc}"}
            log = _decode(proc.stdout or b"")
            if proc.returncode != 0:
                return {"ok": False, "runs": runs, "engine": exe,
                        "error": "编译失败", "errors": _errors(log),
                        "seconds": round(time.time() - t0, 1),
                        "log_tail": log[-LOG_TAIL:]}
            if not _RERUN.search(log):
                break

    ok = pdf.is_file() and pdf.stat().st_mtime >= before
    return {
        "ok": bool(ok),
        "pdf": pdf.name if ok else None,
        "mtime": int(pdf.stat().st_mtime) if ok else None,
        "bytes": pdf.stat().st_size if ok else 0,
        "seconds": round(time.time() - t0, 1),
        "runs": runs,
        "engine": exe,
        "error": "" if ok else "编译结束但没有产出 PDF",
        "errors": [] if ok else _errors(log),
        "log_tail": "" if ok else log[-LOG_TAIL:],
    }
