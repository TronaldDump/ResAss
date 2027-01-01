# -*- coding: utf-8 -*-
"""harness.compress —— 把"被挤出逐字区的旧轮次"折叠进摘要(增量, 不重写历史)。

为什么是 fold-in 而不是每次重写
------------------------------
全量重写是 O(n²): 第 30 轮要重读 30 轮, 成本和漂移都随轮数增长。
折叠每次只读"旧摘要 + 旧档案 + 本次新挤出的两轮", 总成本 O(n)。

为什么失败要能兜底
------------------
压缩是优化, 不是前置条件。模型超时、输出不是 JSON、或者摘要为空(分不清
"确实没新信息"和"模型抽风"), 一律退回 :func:`harness.context.mechanical_summary`
—— 零延迟、零失败率, 下次压缩成功时被正式摘要覆盖。

本模块不碰数据库、不构造 provider: 只接收一个 ``invoke(messages) -> str``
可调用对象, 因此可以完全离线单测。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from . import context as hc

# 压缩用的提示词。要点: 保留可复现细节、丢弃模板句、严格 JSON、空摘要表示无新信息。
COMPRESS_PROMPT = """你是科研对话的记忆整理器。你会收到【旧摘要】【旧档案】【新轮次】,
请把新轮次的信息折叠进摘要, 只输出严格 JSON。

原则:
1) 只记录新轮次里出现的信息, 不要复述旧摘要已有的内容;
2) 必须保留可复现的细节: 页码、数据口径、样本区间、变量名、方法名(如 DID/PSM)、
   具体数字。这些丢了整段对话就废了;
3) 丢弃: 客套话、"根据您提供的文献切片"之类的模板句、重复的引用格式;
4) 用户发言保留原意(通常很短, 不要过度改写); 助手发言只留
   "直接结论一句 + 关键依据一句 + 保留意见一句";
5) summary 用中文, 不超过 600 字; 若新轮次没有任何新信息, summary 输出空字符串;
6) turn 用【新轮次】里标注的轮次号; digest 每类最多 6 条, 只放长期有用的事实。

输出 JSON(不要 markdown 代码块, 不要任何解释文字):
{"summary": "...",
 "topics": [{"turn": 3, "q": "用户问的核心问题"}],
 "entities": [{"turn": 3, "kind": "paper", "name": "文件名或作者年份", "note": "p3 表2 / 关键数据"}],
 "constraints": [{"turn": 2, "text": "用户给定而且后续必须遵守的设定"}],
 "open": [{"turn": 5, "text": "尚未解决的问题或待办"}]}"""


@dataclass
class Result:
    """一次压缩的结果。``fallback=True`` 表示走了机械摘要。"""

    summary: str = ""
    digest: Dict[str, list] = field(default_factory=dict)
    fallback: bool = False
    chars_in: int = 0
    chars_out: int = 0
    latency_ms: int = 0
    model: str = ""
    error: str = ""


def render_turns(msgs: Optional[List[dict]], start_turn: int = 1,
                 max_chars: int = hc.SUMMARY_INPUT_CHARS) -> str:
    """把待压缩轮次渲染成带绝对轮次号的文本(轮次号跨多次折叠保持连续)。"""
    out: List[str] = []
    turn = max(1, int(start_turn))
    for m in (msgs or []):
        text = (m.get("content") or "").strip()
        if not text:
            continue
        role = m.get("role")
        if role == "user":
            out.append(f"[第{turn}轮] 用户: {text}")
        elif role == "assistant":
            out.append(f"[第{turn}轮] 助手: {_shorten(text, 1200)}")
            turn += 1
    body = "\n".join(out)
    if len(body) > max_chars:
        body = f"…(更早内容已省略)\n{body[-max_chars:]}"
    return body


def _shorten(text: str, n: int) -> str:
    t = re.sub(r"\s+", " ", (text or "")).strip()
    return t if len(t) <= n else t[:n].rstrip() + "…"


def parse_json(text: Any) -> Optional[dict]:
    """抠出模型输出里的 JSON 对象; 剥 ``` 围栏, 容忍前后多余文字。"""
    if not text:
        return None
    s = str(text).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s).strip()
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        obj = json.loads(s[i:j + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


# 模型偶尔会输出被截断的 JSON(命中 max_tokens)。这时整份 JSON 解析失败,
# 但 "summary" 字段往往是完整的 —— 能打捞就先打捞, 别整段退回机械摘要。
_SUMMARY_FIELD = re.compile(r'"summary"\s*:\s*("(?:[^"\\]|\\.)*")')


def salvage_json(text: Any) -> Optional[dict]:
    """从残缺输出里只捞 summary(要求引号闭合, 半句话不要)。"""
    m = _SUMMARY_FIELD.search(str(text or ""))
    if not m:
        return None
    try:
        value = json.loads(m.group(1))
    except ValueError:
        return None
    return {"summary": value} if isinstance(value, str) and value.strip() else None


def _coerce_digest(parsed: dict, default_turn: int = 0) -> Dict[str, list]:
    """只保留合法条目; 缺 turn 的用本段最后一轮补上。

    模型经常省掉 entities 的 turn, 而 merge_digest 按 turn 排序截断 —— turn=0
    会让"最新的文献"排到最前、在截断时最先被淘汰, 正好搞反。补成本段末轮
    既能保持单调, 也符合"这一批里提到的"这个语义。
    """
    out: Dict[str, list] = {}
    for key in hc.DIGEST_KEYS:
        raw = parsed.get(key)
        items = [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []
        fixed = []
        for it in items:
            item = dict(it)
            if not int(item.get("turn") or 0) and default_turn:
                item["turn"] = int(default_turn)
            fixed.append(item)
        out[key] = fixed
    return out


def compress(invoke: Callable[[List[dict]], str], *,
             prev_summary: str = "", prev_digest: Optional[dict] = None,
             new_messages: Optional[List[dict]] = None, start_turn: int = 1,
             model: str = "") -> Result:
    """把 ``new_messages`` 折叠进摘要。

    ``invoke`` 接收 messages 列表、返回模型文本。任何异常都会被吞掉并转为
    机械摘要 —— 调用方不需要 try/except, 也不能让压缩失败影响对话。
    """
    msgs = list(new_messages or [])
    prev_digest = prev_digest if isinstance(prev_digest, dict) else {}
    body = render_turns(msgs, start_turn)
    chars_in = len(body)

    t0 = time.time()
    parsed: Optional[dict] = None
    error = ""
    try:
        payload = (f"【旧摘要】\n{(prev_summary or '').strip() or '(无)'}\n\n"
                   f"【旧档案】\n{json.dumps(prev_digest, ensure_ascii=False) or '{}'}\n\n"
                   f"【新轮次】\n{body}")
        text = invoke([
            {"role": "system", "content": COMPRESS_PROMPT},
            {"role": "user", "content": payload},
        ])
        parsed = parse_json(text)
        if parsed is None:
            parsed = salvage_json(text)
            error = ("模型输出不完整, 已打捞 summary 部分" if parsed
                     else "模型输出不是合法 JSON")
    except Exception as exc:                             # noqa: BLE001
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
        parsed = None
    latency_ms = int((time.time() - t0) * 1000)

    summary = ""
    if parsed is not None:
        raw = parsed.get("summary")
        summary = raw.strip() if isinstance(raw, str) else ""
        if len(summary) > hc.SUMMARY_HARD_MAX_CHARS:
            summary = summary[:hc.SUMMARY_HARD_MAX_CHARS].rstrip() + "…"

    # 空摘要无法区分"确实没新信息"和"模型抽风": 一律机械兜底(零成本)。
    if not summary:
        mech = hc.mechanical_summary(msgs)
        return Result(summary=mech, digest=prev_digest, fallback=True,
                      chars_in=chars_in, chars_out=len(mech),
                      latency_ms=latency_ms, model=model,
                      error=error or ("" if parsed is None else "摘要为空"))

    digest = hc.merge_digest(
        prev_digest,
        _coerce_digest(parsed, default_turn=max(1, int(start_turn))
                       + max(0, hc.count_turns(msgs) - 1)))
    chars_out = len(summary) + len(json.dumps(digest, ensure_ascii=False))
    return Result(summary=summary, digest=digest, fallback=False,
                  chars_in=chars_in, chars_out=chars_out,
                  latency_ms=latency_ms, model=model, error=error)
