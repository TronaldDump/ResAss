# -*- coding: utf-8 -*-
r"""
report_files.py —— 报告文稿(.tex/.md)的文件工具内核(M2 撰写能力)
=================================================================
科研助手 agent 在"文稿工作区"(默认 <项目>/proposal/, 跨会话复用且纳入 git
版本控制)内创建、读取、修改论文/研究报告等 LaTeX/文本文稿。沙箱规则(纯函数, 不
依赖 langchain):

* 可写目录 ONLY 文稿工作区(由调用方传入 root), 任何路径穿越(".."、绝对路径、
  反斜杠注入)一律拒绝; docs/、papers/、reports/ 等其它目录不可达;
* 允许扩展名: .tex / .md / .bib(正文撰写主要面向 .tex);
* 禁止触碰运行时文件: task.json、checkpoints.sqlite*、*.jsonl、.staging/、
  .backups/(备份夹本身);
* 写/改前自动把旧版本备份(防止覆盖丢稿): 备份目录可与文稿工作区分离
  (backup_dir 参数, agent_tools 传任务目录下的 .backups/, 使工作区保持只有
  交付物, git 工作树干净);
* .tex 写入后做静态检查(不编译): 注释/花括号配对、\begin/\end 环境配对、
  $ 数学模式奇偶、\documentclass 与 \end{document} 是否齐全——返回警告
  列表供 agent 修正, 保证可编译性风险提前暴露。按章拆分的子文件
  (chapters/ 下的 .tex, 由主文件 \input 引入)反向检查: 不得出现
  \documentclass / \begin{document} / \end{document}。

供 agent_tools.py 封装为 LLM 工具: list_files / read_file / write_file /
edit_file / lint_tex。
"""

import re
import shutil
import time
from pathlib import Path
from typing import List, Optional, Tuple

# 允许创建/修改的文件扩展名
ALLOWED_EXTS = {".tex", ".md", ".bib"}
# 读文件同样跳过运行时数据
_FORBIDDEN_NAMES = {"task.json"}
_FORBIDDEN_PREFIXES = ("checkpoints.sqlite",)
_FORBIDDEN_SUFFIXES = (".jsonl", ".sqlite", ".sqlite-wal", ".sqlite-shm")
_FORBIDDEN_DIRS = (".staging", ".backups")
# 章节子文件目录: 这些目录下的 .tex 是被主文件 \input 的片段, 不含导言区
FRAGMENT_DIRS = ("chapters",)
MAX_CHARS_WRITE = 200_000        # 单次写入内容上限(约 20 万字符)
MAX_CHARS_READ = 200_000         # 单次读取上限(超过请用 offset 分页)


# ===================== 路径沙箱 =====================
def _name_ok(name: str) -> bool:
    """文件名基本校验: 非空、无控制字符、不以点开头、不含路径穿越。"""
    if not name or not name.strip():
        return False
    if name.startswith(".") or ".." in name.split("/") \
            or any(c in name for c in ("\\", "\x00", "\n", "\r")):
        return False
    return True


def resolve_path(root, name: str, *, for_write: bool) -> Path:
    """把相对文件名解析为文稿工作区内的绝对路径; 违规直接抛 ValueError。"""
    root_dir = Path(root)
    if not root_dir.is_dir():
        raise ValueError(f"文稿工作区不存在: {root_dir}")
    if not _name_ok(name):
        raise ValueError(f"非法文件名: {name!r}(不能为空/以点开头/含路径穿越)")
    parts = name.replace("\\", "/").split("/")
    for seg in parts:
        if seg in _FORBIDDEN_DIRS:
            raise ValueError(f"禁止写入保留目录: {_FORBIDDEN_DIRS}")
    target = (root_dir / Path(*parts)).resolve()
    base = root_dir.resolve()
    if target == base or base not in target.parents:
        raise ValueError(f"路径越出文稿工作区: {name!r}")
    stem = target.name
    if for_write:
        if stem in _FORBIDDEN_NAMES \
                or stem.startswith(_FORBIDDEN_PREFIXES) \
                or stem.endswith(_FORBIDDEN_SUFFIXES):
            raise ValueError(f"禁止写运行时文件: {name!r}")
        if target.suffix.lower() not in ALLOWED_EXTS:
            raise ValueError(
                f"扩展名不允许: {name!r}(仅支持 "
                + "/".join(sorted(ALLOWED_EXTS)) + ")")
    else:
        if stem in _FORBIDDEN_NAMES \
                or stem.startswith(_FORBIDDEN_PREFIXES) \
                or stem.endswith(_FORBIDDEN_SUFFIXES):
            raise ValueError(f"禁止读取运行时文件: {name!r}")
    return target


def _strip_comments(text: str) -> str:
    r"""去掉 LaTeX 注释: 未转义的 % 到行尾(含行内注释), 转义的 \% 保留。

    逐字符扫描并跳过反斜杠转义的字符, 因此 ``\%`` 不算注释起点、
    ``\\%`` (换行后注释) 仍按注释处理。保留换行与行首缩进, 便于对回原文。
    """
    out = []
    for line in text.split("\n"):
        cut = len(line)
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\":          # 跳过被转义的字符(如 \% 的 %)
                i += 2
                continue
            if ch == "%":
                cut = i
                break
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def _count_unescaped(text: str, ch: str) -> int:
    r"""统计未被反斜杠转义的字符个数(``\{`` / ``\}`` / ``\$`` 不计入配对)。"""
    n, i = 0, 0
    while i < len(text):
        if text[i] == "\\":
            i += 2                  # 跳过转义符与被转义的字符
            continue
        if text[i] == ch:
            n += 1
        i += 1
    return n


def is_fragment(name: str) -> bool:
    """名字是否指向"按章拆分"的子文件(chapters/ 目录下的 .tex)。

    子文件由主文件的 \\input{chapters/...} 引入, 不含导言区与
    \\begin{document}, 因此骨架检查的方向与独立文档相反。"""
    parts = str(name or "").replace("\\", "/").split("/")
    return len(parts) > 1 and parts[-2] in FRAGMENT_DIRS


def lint_tex(text: str, fragment: bool = False) -> List[str]:
    r"""对 .tex 文本做廉价静态检查(不编译), 返回警告列表(空 = 无明显问题)。

    覆盖: 花括号配对、$ 数学模式奇偶、\begin/\end 环境配对、编译骨架
    (\documentclass 与 \end{document})。fragment=True 时按"被 \input 的
    子文件"检查: 不许出现 \documentclass / \begin{document} / \end{document}。

    统计前先剥掉注释(含行内 %), 并跳过反斜杠转义的字符 ——
    ``\{`` ``\}`` ``\$`` 不参与配对, 否则合法正文会被误报。
    不检查 verbatim/数学模式内部的语法, 也不校验宏名是否已定义。
    """
    warns: List[str] = []
    body = _strip_comments(text)
    # ---- 1) 花括号配对(剔除注释与转义字符后逐字统计) ----
    opens = _count_unescaped(body, "{")
    closes = _count_unescaped(body, "}")
    if opens != closes:
        warns.append(f"花括号不配对: 左括号 {opens} 个, 右括号 {closes} 个")
    # ---- 2) $ 数学模式奇偶(不含转义的 \$) ----
    if _count_unescaped(body, "$") % 2 != 0:
        warns.append("美元符数量为奇数, 数学模式可能未闭合")
    # ---- 3) 环境配对 ----
    envs = re.findall(r"\\(begin|end)\{([a-zA-Z*]+)\}", body)
    stack: List[str] = []
    for kind, env in envs:
        if kind == "begin":
            stack.append(env)
        elif stack and stack[-1] == env:
            stack.pop()
        elif env in stack:
            # 未按栈序闭合(可能跨节), 只报差异即可
            while stack and stack[-1] != env:
                stack.pop()
            if stack:
                stack.pop()
        else:
            stack.append("?" + env)   # 多余的 \end
    if stack:
        warns.append("\\begin/\\end 环境未配对(未闭合: "
                     + ", ".join(repr(e) for e in stack) + ")")
    # ---- 4) 骨架(子文件与独立文档的要求相反) ----
    if fragment:
        if "\\documentclass" in body:
            warns.append("子文件里出现了 \\documentclass: 导言区只放在主文件")
        if "\\begin{document}" in body or "\\end{document}" in body:
            warns.append("子文件里出现了 \\begin{document}/\\end{document}: "
                         "子文件只写本章正文, 由主文件 \\input 引入")
    else:
        if "\\documentclass" not in body:
            warns.append("没有 \\documentclass(是片段/子文件, 不能独立编译?)")
        if "\\documentclass" in body and "\\end{document}" not in body:
            warns.append("没有 \\end{document}")
    return warns


# ===================== 文件操作 =====================
def _backup(target: Path, backup_dir: Path) -> Optional[str]:
    """把现有文件备份到 backup_dir/, 返回备份文件路径; 无旧文件返回 None。

    备份目录可与文稿工作区分离(工作区纳入 git 时, 备份不放工作区, 避免污染
    git 工作树)。"""
    if not target.is_file():
        return None
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d-%H%M%S")
    bak = backup_dir / f"{target.name}.{ts}.bak"
    try:
        shutil.copy2(target, bak)
        return bak.as_posix()
    except OSError:
        return None


def _backup_root(root, backup_dir=None) -> Path:
    """备份目录: 显式传入则用它, 否则回退为 <文稿工作区>/.backups(旧行为)。"""
    return Path(backup_dir) if backup_dir else Path(root) / ".backups"


def list_files(root) -> List[dict]:
    """列出文稿工作区下可交给 agent 的文稿文件(不含运行时/备份/暂存)。"""
    root_dir = Path(root)
    out = []
    if root_dir.is_dir():
        for p in sorted(root_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in ALLOWED_EXTS:
                continue
            try:
                rel = p.relative_to(root_dir).as_posix()
                resolve_path(root_dir, rel, for_write=False)
            except ValueError:
                continue
            if ".backups" in rel.split("/") or ".staging" in rel.split("/"):
                continue
            st = p.stat()
            out.append({"file": rel, "bytes": st.st_size,
                        "mtime": time.strftime(
                            "%Y-%m-%d %H:%M:%S",
                            time.localtime(st.st_mtime))})
    return out


def read_file(root, name: str, offset: int = 0,
              limit: int = 12000) -> dict:
    """读取文稿文本(UTF-8)。limit 上限 MAX_CHARS_READ;
    返回 {file,total_chars,start,returned,has_more,content}。"""
    target = resolve_path(root, name, for_write=False)
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在: {name}(可用 report_list 查看)")
    text = target.read_text(encoding="utf-8")
    total = len(text)
    offset = max(0, int(offset))
    limit = min(max(1, int(limit)), MAX_CHARS_READ)
    if offset >= total:
        return {"file": name, "total_chars": total, "start": total,
                "returned": 0, "has_more": False, "content": ""}
    seg = text[offset:offset + limit]
    return {"file": name, "total_chars": total, "start": offset,
            "returned": len(seg), "has_more": offset + len(seg) < total,
            "content": seg}


def write_file(root, name: str, content: str, purpose: str = "",
               backup_dir=None) -> dict:
    """整稿写入/覆盖(UTF-8)。写前自动备份旧版; .tex 附静态检查。
    返回 {file,action,chars,lines,backup,lint,purpose}。"""
    target = resolve_path(root, name, for_write=True)
    content = content or ""
    if len(content) > MAX_CHARS_WRITE:
        raise ValueError(f"内容过长({len(content)} 字符), 上限 "
                         f"{MAX_CHARS_WRITE}; 请分节写入")
    existed = target.is_file()
    backup = _backup(target, _backup_root(root, backup_dir)) if existed else None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    lint = lint_tex(content, fragment=is_fragment(name)) \
        if target.suffix.lower() == ".tex" else []
    return {"file": name, "action": "overwritten" if existed else "created",
            "chars": len(content), "lines": content.count("\n") + 1,
            "backup": backup, "lint": lint, "purpose": purpose or ""}


def edit_file(root, name: str, old_text: str, new_text: str,
              purpose: str = "", backup_dir=None) -> dict:
    """定点修订: 把文件中唯一出现的 old_text 替换为 new_text。
    出现 0 次/多次时不改动并返回定位信息(防误改)。"""
    target = resolve_path(root, name, for_write=True)
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在: {name}(可用 report_write 创建)")
    if old_text == new_text:
        raise ValueError("old_text 与 new_text 相同, 无实际修改")
    text = target.read_text(encoding="utf-8")
    n = text.count(old_text)
    if n == 0:
        raise ValueError(
            f"未找到要替换的文本(0 处匹配)。请先 report_read 核对内容, "
            f"old_text 必须与文件中的原文逐字一致(含换行/缩进)。")
    if n > 1:
        raise ValueError(
            f"old_text 在文件中出现 {n} 次, 无法确定改哪一处; "
            f"请把 old_text 加长到唯一(带上邻近上下文)。")
    backup = _backup(target, _backup_root(root, backup_dir))
    new_text = new_text or ""
    text = text.replace(old_text, new_text, 1)
    target.write_text(text, encoding="utf-8")
    lint = lint_tex(text, fragment=is_fragment(name)) \
        if target.suffix.lower() == ".tex" else []
    return {"file": name, "action": "edited",
            "replaced_chars": len(old_text),
            "new_chars": len(text), "lines": text.count("\n") + 1,
            "backup": backup, "lint": lint, "purpose": purpose or ""}


if __name__ == "__main__":
    import sys
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("report_files.py —— 供 agent_tools.py import, 不单独运行。")
