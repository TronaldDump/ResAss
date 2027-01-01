# -*- coding: utf-8 -*-
r"""harness.writing —— 网页端"写论文"的固定流水线(纯逻辑, 不联网、不写文件)。

和 assistant.py 的 agent 循环有什么不同
--------------------------------------
assistant.py 里, 模型自己决定"先读哪一章、调几次 paper_rag、什么时候落盘"。
网页端没有 tool calling, 于是把步骤写死::

    读现状(report_list/read) → 检索切片 → 生成正文 → 落盘(写/改) → 校验(lint/审计)

模型只保留一个决策: **正文写什么**。换来的是可预测、可离线单测、不需要
工具循环; 代价是多步指令("先改三章再补引用")它做不了 —— 那种需求要么拆成
几次请求, 要么等 agent 接进 web。

为什么判定逻辑放在 harness 而不是 web
-------------------------------------
目标章节的选择、模式判定、LaTeX 清洗都是**纯字符串推理**, 不碰 IO。
放在这里可以离线单测, 将来接 skill 时也能复用同一套
"哪一章 / 什么模式"的判断。真正的读写与调用链在 web/writing.py。

三种模式
--------
``append``   在目标章末尾续写一小节(默认; 用 report_edit 定点插入, 免审)
``rewrite``  整章重写(用 report_write 覆盖, 过审批闸门 —— 覆盖是破坏性操作)
``new``      新建一章(同时把 \input 补进主文件, 否则编译时看不见)
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# ===================== 常量 =====================
# 章号 -> 常见叫法。用于"写第三章研究设计"这类不含文件名的指令。
# 注意: 关键词按长度倒序匹配, 否则"研究问题"会被"问题"抢先命中。
SECTION_HINTS: Dict[str, Tuple[str, ...]] = {
    "01": ("选题背景", "研究意义", "选题依据", "绪论", "引言", "背景"),
    "02": ("文献综述", "研究现状", "国内外研究", "综述", "文献回顾"),
    "03": ("研究问题", "研究目标", "问题提出", "研究假设"),
    "04": ("研究设计", "研究方法", "实证设计", "技术路线", "识别策略", "模型设定"),
    "05": ("创新点", "边际贡献", "研究贡献"),
    "06": ("参考文献", "文献表", "著录"),
}

MAX_EXISTING_APPEND = 1800      # append 模式只给模型看尾部这么多字
MAX_EXISTING_REWRITE = 9000     # rewrite 模式要看得见全章(有上限, 防爆窗口)

_SEC_RE = re.compile(r"^\s*\\(section|subsection|subsubsection)\*?\{([^}]*)\}", re.M)
_LEVELS = {"section": 1, "subsection": 2, "subsubsection": 3}
_CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
           "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}

# 数学环境里的 & 是列分隔符, 绝不能转义
MATH_ENVS = frozenset({
    "equation", "equation*", "align", "align*", "gather", "gather*",
    "multline", "multline*", "eqnarray", "eqnarray*", "split", "aligned",
    "array", "matrix", "pmatrix", "bmatrix", "vmatrix", "cases",
})

WRITE_SYSTEM = (
    "你是一位中文学术论文写作助手, 在一份 LaTeX 文稿里写正文。"
    "你的输出会被直接写进 .tex 文件并参与编译, 所以要像论文正文, 不要像聊天。\n"
    "\n"
    "【输出形态】\n"
    "1. 只输出 LaTeX 正文片段: 不要导言区、不要 \\documentclass、不要 "
    "\\begin{document}/\\end{document}、不要 markdown 代码围栏(```)、"
    "不要\"以下是……\"这类开场白, 也不要文末参考文献清单。\n"
    "2. 分 3~6 段有论点的自然段, 段与段之间空一行; 需要小标题时用 "
    "\\subsection{…}(与目标文件既有层级一致), 不要空标题、不要重复已有标题。\n"
    "3. 中文全角标点; 西文作者名保留原文; 数学符号用 $…$。\n"
    "\n"
    "【引用纪律(最重要)】\n"
    "4. 只允许引用【文献切片】里出现过的来源。引用键照抄切片标题栏括号内的"
    " (作者, 年份, 第X页), 不得改写作者、年份、页码, 不得引用切片之外的文献。\n"
    "5. 叙述式: 「Lee 等（2023）发现……」; 两位作者用「和」: "
    "「Chen 和 Wang（2016）」。括注式: 「（Chen \\& Wang, 2016）」"
    "——括注里的 & 必须转义成 \\&, 否则 LaTeX 编译失败。\n"
    "6. 只有归因/事实性关键句才标引用(某文献提出/发现/估计了什么, 或借用其"
    "数据、结论、模型设定); 背景铺垫、机制解释、过渡与展望不标引用, "
    "更不得给没有出处的句子硬贴引用键。一段内 1~3 处即可。\n"
    "7. 数值、估计值、分析区间、模型设定必须来自切片原文, 宁可不写也不得臆造。"
    "切片没覆盖到的地方用一句话说明缺口, 不要编。\n"
    "\n"
    "【行文】\n"
    "8. 与目标文件既有正文风格、人称、术语保持一致; 接续处不要重复已写过"
    "的内容, 也不要另起一个平行的总起句。\n"
    "9. 讲清楚机制链条与条件, 用自己的话复述文献贡献, 不要把正文写成逐句"
    "挂引用的清单。"
)


# ===================== 小工具 =====================
def _norm_rel(name: str) -> str:
    return (name or "").replace("\\", "/").lstrip("./")


def _prefix_of(name: str) -> str:
    """从 ``chapters/03_研究问题.tex`` 取出 ``03``; 取不到返回空串。"""
    stem = _norm_rel(name).rsplit("/", 1)[-1]
    m = re.match(r"^(\d{2})[_\-]", stem)
    return m.group(1) if m else ""


def _chapter_number(text: str) -> Optional[int]:
    """从"第三章 / 第3章 / 3.2节 / chapters/03"里取章号。"""
    m = re.search(r"第\s*([一二三四五六七八九十]|\d{1,2})\s*[章節节]", text or "")
    if m:
        tok = m.group(1)
        return int(tok) if tok.isdigit() else _CN_NUM.get(tok)
    m = re.search(r"(?:chapters?|章)\s*0?(\d{1,2})\b", text or "", re.I)
    if m:
        return int(m.group(1))
    return None


# ===================== 选目标文件 =====================
def pick_target(files: Sequence[Dict], instruction: str,
                ) -> Tuple[Optional[str], str]:
    """决定这次写哪个文件。返回 ``(相对文件名|None, 判定理由)``。

    判定顺序(先具体后模糊): 点名文件 > 章号 > 章节关键词 > 最近修改的章节 > 主稿。
    含糊时宁可回退到"最近改过的那一章"也不报错 —— 用户看得见 plan 事件里
    写的是哪个文件, 选错了可以立刻纠正。
    """
    names = [(_norm_rel(f.get("file", "")), f) for f in (files or [])]
    text = instruction or ""

    # 1) 点名文件: "改一下 chapters/04_研究设计.tex"
    m = re.search(r"([\w\u4e00-\u9fff][\w\u4e00-\u9fff./\\\-]*\.tex)", text)
    if m:
        cand = _norm_rel(m.group(1))
        for name, _ in names:
            if name == cand or name.endswith("/" + cand):
                return name, "指令里点名了这个文件"

    # 2) 章号: "第三章" / "第3章" / "3.2 节"
    num = _chapter_number(text)
    if num:
        key = f"{num:02d}"
        for name, _ in names:
            if _prefix_of(name) == key:
                return name, f"按章号第{num}章匹配"

    # 3) 章节关键词(按关键词长度倒序, 长词优先)
    pairs = [(kw, prefix) for prefix, kws in SECTION_HINTS.items()
             for kw in kws]
    for kw, prefix in sorted(pairs, key=lambda p: len(p[0]), reverse=True):
        if kw in text:
            for name, _ in names:
                if _prefix_of(name) == prefix:
                    return name, f"关键词「{kw}」匹配"

    # 4) 最近修改的章节子文件
    frags = [(name, f) for name, f in names if "/" in name]
    if frags:
        name, _ = max(frags, key=lambda p: str(p[1].get("mtime") or ""))
        return name, "没识别出章节, 取最近修改的章节"

    # 5) 主稿
    for name, _ in names:
        if name.endswith("main.tex"):
            return name, "没识别出章节, 回退到主稿"
    return None, "文稿工作区里还没有 .tex"


def parse_mode(instruction: str) -> str:
    """``append``(默认) / ``rewrite`` / ``new``。

    "新建一节"不算 new —— 那是在现有章里加小节。new 只认"章/文件"量级。
    """
    text = instruction or ""
    if re.search(r"(重写|改写|重构|整章重来|整章重写)", text):
        return "rewrite"
    if re.search(r"((新建|新增|另起|加)\s*(一|1)?\s*(章|个文件|个新文件|文件)"
                 r"|新建.*\.tex)", text):
        return "new"
    return "append"


def new_chapter_name(files: Sequence[Dict], instruction: str) -> str:
    """给 new 模式造一个 ``chapters/NN_标题.tex``; 编号取现有最大值 +1。"""
    nums = [int(_prefix_of(f.get("file", "")) or 0) for f in (files or [])]
    nxt = max([n for n in nums if n] or [0]) + 1
    m = re.search(r"[「“\"']([^」”\"']{1,30})[」”\"']", instruction or "")
    title = m.group(1) if m else "新章节"
    title = re.sub(r'[\\/:*?"<>|\s]+', "", title) or "新章节"
    return f"chapters/{nxt:02d}_{title}.tex"


# ===================== 结构 =====================
def parse_sections(tex: str) -> List[Dict]:
    """解析 ``\\section``/``\\subsection``/``\\subsubsection`` 标题。"""
    return [{"level": _LEVELS[m.group(1)], "title": m.group(2).strip(),
             "pos": m.start()}
            for m in _SEC_RE.finditer(tex or "")]


def outline_text(tex: str, limit: int = 24) -> str:
    """把结构渲染成两三级缩进清单, 供模型判断"哪些已经写过了"。"""
    rows = []
    for sec in parse_sections(tex)[:limit]:
        rows.append("  " * (sec["level"] - 1) + "- " + sec["title"])
    return "\n".join(rows)


def bib_pairs(bib_tex: str, limit: int = 80) -> List[str]:
    r"""从文末参考文献里抽出 ``(作者 年份)`` 对, 供模型"优先引用已著录文献"。

    只取 ``\bibitem{…}`` 后第一段到标点为止的著者 + 第一个四位年份, 不做
    pinyin/GB-T 解析 —— 这里只需要让人和模型都认得出的短标签, 正式题录
    仍以 \bibitem 原文为准。
    """
    out: List[str] = []
    for m in re.finditer(r"\\bibitem\{[^}]+\}\s*(.+)", bib_tex or ""):
        body = m.group(1).strip()
        year = re.search(r"(?:19|20)\d{2}[a-z]?", body)
        head = re.split(r"[,，.．、;；]\s*", body[:60])[0].strip()
        head = re.sub(r"\s+", " ", head)[:24]
        if head and year:
            out.append(f"{head}（{year.group(0)}）")
        if len(out) >= limit:
            break
    return out


# ===================== 提示词 =====================
def compose_messages(*, instruction: str, target: str, mode: str,
                     existing: str, slices: str, cite_keys: Iterable[str],
                     file_count: int = 0,
                     known_refs: Iterable[str] = ()) -> List[Dict[str, str]]:
    """拼生成用的 messages。只依赖入参, 不读文件、不联网。"""
    frag = target.replace("\\", "/").split("/")[-1]
    existing = existing or ""
    keep = MAX_EXISTING_REWRITE if mode == "rewrite" else MAX_EXISTING_APPEND
    body = existing.strip()
    if body and len(body) > keep:
        body = "……(前面省略)\n" + body[-keep:]
    keys = [k for k in dict.fromkeys(cite_keys or []) if k]

    if mode == "rewrite":
        task = (f"整章重写 {frag}: 保留该章应有的全部论点与引用, 可以重组结构, "
                f"但不得丢掉原有的事实与数据。输出要包含 \\section{{…}} 标题。")
    elif mode == "new":
        task = (f"新写一章(将保存为 {frag}): 输出 \\section{{…}} 标题 + 完整正文, "
                f"风格与其它章一致。")
    else:
        task = (f"在 {frag} 末尾续写一小节: 输出 \\subsection{{…}} 标题 + 3~6 段正文。"
                f"先看下面的已有结构, 不要重复已经写过的内容。")

    parts = [
        f"【任务】\n{instruction.strip()}\n\n{task}",
        f"【目标文件】\n{target}（文稿工作区里的相对路径）",
    ]
    if existing.strip():
        parts.append(f"【该文件已有结构】\n{outline_text(existing) or '(没有标题)'}")
        parts.append(f"【该文件已有正文（{'全部' if mode == 'rewrite' else '尾部'}）】\n"
                     f"{body}")
    else:
        parts.append("【该文件目前是空的/不存在】直接从头写。")
    if keys:
        parts.append("【可用的引用键（只能从这里选, 照抄作者与年份）】\n"
                     + "; ".join(keys))
    refs = [r for r in dict.fromkeys(known_refs or []) if r]
    if refs:
        parts.append(
            "【本稿文末文献表已著录的文献（优先引用这些: 引用表里没有的来源"
            "会变成「幽灵引用」, 需要人工补 \\bibitem）】\n"
            + "; ".join(refs[:60]))
    parts.append(f"【文献切片】\n{slices.strip()}")
    parts.append(
        "【输出要求】直接给 LaTeX 正文, 不要任何解释性文字; "
        "引用只用上面切片支持的来源; 长度 600~1500 字。")
    return [{"role": "system", "content": WRITE_SYSTEM},
            {"role": "user", "content": "\n\n".join(parts)}]


# ===================== 输出清洗 =====================
_FENCE_RE = re.compile(r"```[a-zA-Z]*\s*\n(.*?)```", re.S)
_PREAMBLE_RE = re.compile(r"^[^\n\\]{0,90}[：:]\s*$")


def escape_amps(text: str) -> str:
    r"""把正文里未转义的 ``&`` 变成 ``\&``, 跳过数学环境。

    LaTeX 把裸 ``&`` 当对齐制表符, 编译直接报错; 而文献引用里的
    ``(A \\& B, 2020)`` 又必须转义。数学环境(align/array/matrix…)里的 ``&``
    是列分隔符, 转义反而会毁掉公式 —— 所以这里要跟一遍状态机。
    """
    out: List[str] = []
    i, n = 0, len(text)
    math = False
    env_stack: List[str] = []

    def at_math() -> bool:
        return math or any(e in MATH_ENVS for e in env_stack)

    while i < n:
        ch = text[i]
        if ch == "\\":
            m = re.match(r"\\(begin|end)\{([a-zA-Z*]+)\}", text[i:])
            if m:
                if m.group(1) == "begin":
                    env_stack.append(m.group(2))
                elif env_stack and env_stack[-1] == m.group(2):
                    env_stack.pop()
                out.append(m.group(0))
                i += len(m.group(0))
                continue
            if text.startswith(r"\(", i):
                math = True
            elif text.startswith(r"\)", i):
                math = False
            elif text.startswith(r"\[", i):
                math = True
            elif text.startswith(r"\]", i):
                math = False
            out.append(text[i:i + 2])
            i += 2
            continue
        if text.startswith("$$", i):
            math = not math
            out.append("$$")
            i += 2
            continue
        if ch == "$":
            math = not math
            out.append(ch)
            i += 1
            continue
        if ch == "&" and not at_math():
            out.append(r"\&")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def clean_output(text: str, *, fragment: bool = False) -> str:
    """把模型输出洗成可以直接写进 .tex 的正文。

    依次做: 取最长的 ``` 代码块 > 去掉"以下是……："开场白 > 砍掉模型自带的
    参考文献小节 > 去掉导言区/文档环境 > 转义裸 & > 收尾空行。
    """
    raw = (text or "").strip()
    if not raw:
        return ""
    fences = _FENCE_RE.findall(raw)
    if fences:
        raw = max(fences, key=len).strip()

    lines = raw.split("\n")
    # 开场白: 首行是不含反斜杠、以冒号结尾的短句
    for idx, line in enumerate(lines[:2]):
        if line.strip() and "\\" not in line and _PREAMBLE_RE.match(line.strip()):
            lines = lines[idx + 1:]
            break
    raw = "\n".join(lines).strip()

    # 模型爱在末尾补参考文献清单: 从该标题起全部砍掉
    cut = re.search(r"\n\s*\\(?:sub)*section\*?\{\s*参考文献", raw)
    if cut:
        raw = raw[:cut.start()].rstrip()

    # 子文件里不许出现导言区/文档环境(主文件也一样: 这些由 main.tex 管)
    kept = []
    for line in raw.split("\n"):
        st = line.strip()
        if st.startswith("\\documentclass") or st in (
                r"\begin{document}", r"\end{document}"):
            continue
        kept.append(line)
    raw = "\n".join(kept).strip()

    raw = escape_amps(raw)
    return raw.rstrip() + "\n"


# ===================== 落盘规划 =====================
def append_plan(existing: str, body: str) -> Tuple[Optional[str], str]:
    r"""算出"追加"要用的 ``(old_text, new_text)``(给 report_files.edit_file)。

    - 有 ``\end{document}``: 插在它前面(直接加在文档尾会让新内容落在
      ``\end{document}`` 之后, 编译时被丢掉);
    - 否则以最后一行作锚点(必须唯一, 否则加长到 300 字);
    - 锚点仍不唯一 -> 返回 ``(None, body)``, 调用方改走整稿写入。
    """
    body = (body or "").strip()
    if not existing.strip():
        return None, body
    # 只有唯一一处 \end{document} 才能当锚点: edit_file 要求唯一匹配,
    # 文档里出现两次(手改残留)时拿它作锚会直接被拒。
    if existing.count(r"\end{document}") == 1:
        return r"\end{document}", body + "\n\n\\end{document}"

    tail = existing.rstrip()
    anchor = tail.rsplit("\n", 1)[-1]
    if not anchor.strip() or existing.count(anchor) != 1:
        anchor = tail[-300:]
        if existing.count(anchor) != 1:
            return None, body
    return anchor, anchor.rstrip() + "\n\n" + body


def insert_input_plan(main_tex: str, chapter: str) -> Optional[Tuple[str, str]]:
    r"""算出把 ``\input{chapters/NN_x}`` 补进主文件要用的 (old, new)。

    插在参考文献那一行之前(章序: 正文 → 参考文献), 没有就插在
    ``\end{document}`` 前。已经存在返回 None(不需要改)。
    """
    rel = chapter[:-4] if chapter.lower().endswith(".tex") else chapter
    line = f"\\input{{{_norm_rel(rel)}}}"
    if f"\\input{{{_norm_rel(rel)}}}" in (main_tex or ""):
        return None
    text = main_tex or ""

    cands = [m for m in re.finditer(r"^[ \t]*\\input\{[^}]*\}[ \t]*$", text, re.M)]
    anchor = None
    for m in cands:
        if "参考文献" in m.group(0):
            anchor = m
            break
    if anchor is None:
        m = re.search(r"^[ \t]*\\end\{document\}", text, re.M)
        anchor = m
    if anchor is None:
        tail = text.rstrip()
        if not tail:
            return None
        old = tail.rsplit("\n", 1)[-1]
        if text.count(old) != 1:
            return None
        return old, old + "\n\n" + line
    old = anchor.group(0)
    if text.count(old) != 1:
        return None
    return old, line + "\n\n" + old


def summarize_change(mode: str, target: str, chars: int,
                     lint: Sequence[str], action: str = "") -> str:
    """生成一条给人看的短句(写进会话里的收据正文)。"""
    what = {"append": "续写", "rewrite": "重写", "new": "新建"}.get(mode, "写入")
    verb = {"created": "已创建", "overwritten": "已覆盖", "edited": "已插入"}.get(
        action, "已写入")
    s = f"{verb} {target}（{what}，{chars} 字）"
    if lint:
        s += f"，lint {len(lint)} 条待修"
    return s
