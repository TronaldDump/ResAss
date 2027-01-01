# -*- coding: utf-8 -*-
"""harness.context —— 多轮对话的上下文压缩(纯逻辑, 不联网、不碰库)。

为什么需要它
------------
旧实现是"只留最近 6 轮 + 12000 字符, 超了从最旧的丢"。这叫截断, 不叫压缩:
第 7 轮起彻底失忆; 助手回答被砍到 2000 字正好切在论证中途; 而且 ``break``
会让一条长消息挡住它后面所有短消息。科研对话的追问(``那它的识别策略呢``、
``把口径改成季度``)天然跨越很多轮, 截断必然答非所问。

三层记忆
--------
::

    L2  digest    结构化长期事实: 主题 / 文献 / 约束 / 未决问题
    L1  summary   被挤出逐字区的旧轮次, 散文折叠(增量 fold-in, 不重写历史)
    L0  recent    最近 KEEP_TURNS 轮逐字 —— 指代与语气所依赖的近处原文

拼装顺序(见 :func:`assemble`)::

    system = SYSTEM_PROMPT + 【会话档案】+【此前对话摘要】+【欠账机械摘要】
    + L0 逐字轮次
    + user: 【文献切片】…【本轮提问】…

L2 放进 system 而不是当成一条对话消息, 有两个好处: 前缀稳定(能吃到 provider
的 prompt cache), 且模型把它当背景设定而非"对话内容", 减少"助手复述摘要"。

不变式(测试盯着这几条)
----------------------
1. 最近 ``KEEP_TURNS`` 轮永远逐字, 不被截断(除非单条病态超长);
2. 拼进 prompt 的历史不超过 ``HISTORY_BUDGET_TOKENS``;
3. 压缩失败一定有机械摘要顶上, 绝不阻塞对话;
4. 原始消息永不删除 —— 这里只决定"喂给模型什么"。

本模块只做纯函数; 压缩本身(要调模型)在 harness/compress.py, 落库在
store/repo.py, 编排在 web/app.py。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# ===================== 常量(调参入口) =====================
KEEP_TURNS = 4                 # 逐字保留的轮数(一问一答算一轮)
COMPRESS_MIN_TURNS = 2         # 攒够几轮才值得调一次模型(摊薄成本)
HISTORY_BUDGET_TOKENS = 16000  # 拼接历史预算的**默认值**(L0+L1+L2)
SUMMARY_INPUT_CHARS = 12000    # 单次压缩最多吞多少字符的旧轮次
SUMMARY_HARD_MAX_CHARS = 2400  # 模型输出摘要的硬上限(防跑飞)
ASSIST_TURN_MAX_CHARS = 6000   # 单条助手消息的硬上限(只防病态超长)
USER_TURN_MAX_CHARS = 4000     # 单条用户消息的硬上限
MECH_MAX_LINES = 24            # 机械摘要最多几行

DIGEST_KEYS = ("topics", "entities", "constraints", "open")
DIGEST_CAPS = {"topics": 8, "entities": 12, "constraints": 10, "open": 5}
DIGEST_LABELS = {"topics": "主题", "entities": "文献/材料",
                 "constraints": "约束", "open": "未决"}


# ===================== 运行期配置(可用环境变量覆盖) =====================
def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    """读一个整数环境变量并夹到 [lo, hi]; 读不懂就回默认值。"""
    raw = (os.getenv(name) or "").strip().replace("_", "").replace(",", "")
    if not raw:
        return default
    try:
        val = int(float(raw))
    except ValueError:
        return default
    return max(lo, min(hi, val))


def history_budget() -> int:
    """拼进 prompt 的历史预算(token)。``RESASS_HISTORY_BUDGET`` 可覆盖。

    这是**我们自己的成本/延迟预算**, 不是模型窗口: 模型有 1M 也可以把历史全塞
    进去, 但每轮都要重发一遍 —— 贵、慢, 而且长上下文里中段信息的召回会变差。
    真正决定"记得几轮原话"的是 :func:`keep_turns_setting`。
    """
    return _env_int("RESASS_HISTORY_BUDGET", HISTORY_BUDGET_TOKENS,
                    2000, 900_000)


def keep_turns_setting() -> int:
    """逐字保留几轮对话(``RESASS_KEEP_TURNS``); 超出的旧轮次折叠成摘要。"""
    return _env_int("RESASS_KEEP_TURNS", KEEP_TURNS, 1, 200)


def model_ctx() -> int:
    """模型窗口大小(``RESASS_MODEL_CTX``), **只用于界面显示**, 不参与任何裁剪。

    不知道就不填(0): 与其猜一个数显示出来, 不如不显示。
    """
    return _env_int("RESASS_MODEL_CTX", 0, 0, 100_000_000)


# ===================== token 估算 =====================
def est_tokens(text: str) -> int:
    """粗略 token 估算: 中文约 0.75 token/字, 其余约 0.30 token/字符。

    只用于"预算够不够"的判断, 不追求精确。真实值由 API 回填的
    ``usage.prompt_tokens`` 校准(web/app.py 记一条 估算/实际 的日志),
    偏差持续偏大就下调比例 —— 这是防止预算形同虚设的唯一手段。
    """
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u3400" <= ch <= "\u9fff")
    other = len(text) - cjk
    return int(cjk * 0.75 + other * 0.30) + 4


def est_prompt_tokens(messages: Iterable[dict]) -> int:
    """整份 messages 的 token 估算(含角色开销的粗略补偿)。"""
    total = 0
    for m in messages or []:
        total += est_tokens(m.get("content") or "") + 4
    return total


# ===================== 窗口切分 =====================
@dataclass
class Window:
    """一次拼装时消息被切成的三段。"""

    covered: List[dict] = field(default_factory=list)   # ≤ 水位线, 已被摘要覆盖
    gap: List[dict] = field(default_factory=list)       # > 水位线但已挤出逐字区
    recent: List[dict] = field(default_factory=list)    # 最近 K 轮逐字

    @property
    def cutoff_id(self) -> Optional[int]:
        """逐字区的起点(压缩不得越过它)。"""
        return self.recent[0].get("id") if self.recent else None

    @property
    def gap_turns(self) -> int:
        return count_turns(self.gap)

    @property
    def covered_turns(self) -> int:
        return count_turns(self.covered)

    @property
    def recent_turns(self) -> int:
        return count_turns(self.recent)


def count_turns(msgs: Optional[Iterable[dict]]) -> int:
    """数用户消息 = 轮数(一问一答算一轮; 半轮不计)。"""
    return sum(1 for m in (msgs or []) if (m.get("role") or "") == "user")


def split_window(msgs: Optional[Iterable[dict]], source_max_id: int = 0,
                 keep_turns: Optional[int] = None) -> Window:
    """把消息列表切成 covered / gap / recent 三段。

    ``source_max_id`` 是摘要水位线(已折叠到哪条消息, 含)。按消息 id 切分
    而不是按索引, 这样进程崩溃后重跑、或并发的两路压缩, 结果都一样。
    ``keep_turns`` 缺省读运行期配置(``RESASS_KEEP_TURNS``)。
    """
    rows = [m for m in (msgs or [])
            if (m.get("role") or "") in ("user", "assistant")]
    turns = keep_turns_setting() if keep_turns is None else int(keep_turns)
    keep = max(1, int(turns)) * 2
    if len(rows) <= keep:
        return Window(recent=rows)
    recent, rest = rows[-keep:], rows[:-keep]
    smax = int(source_max_id or 0)
    return Window(
        covered=[m for m in rest if int(m.get("id") or 0) <= smax],
        gap=[m for m in rest if int(m.get("id") or 0) > smax],
        recent=recent)


def needs_compress(win: Window,
                   min_turns: int = COMPRESS_MIN_TURNS) -> bool:
    """欠账够不够一轮压缩(不够就别花一次模型调用)。"""
    return win.gap_turns >= max(1, int(min_turns))


# ===================== 机械摘要(不依赖模型) =====================
_WS = re.compile(r"\s+")
_SENT = re.compile(r"(?<=[。！？!?；;])\s*")


def _one_line(text: str, n: int) -> str:
    t = _WS.sub(" ", (text or "")).strip()
    return t if len(t) <= n else t[:n].rstrip() + "…"


def _first_sentence(text: str, n: int) -> str:
    t = _WS.sub(" ", (text or "")).strip()
    head = _SENT.split(t, maxsplit=1)[0] if t else ""
    head = head or t
    return head if len(head) <= n else head[:n].rstrip() + "…"


def _cited_sources(meta: Any, limit: int = 4) -> List[str]:
    """从消息 meta.hits 里取引用来源(用于机械摘要里的"引自 …")。"""
    if not isinstance(meta, dict):
        return []
    out, seen = [], set()
    for h in (meta.get("hits") or []):
        if not isinstance(h, dict):
            continue
        src = str(h.get("source") or "").strip()
        if not src or src in seen:
            continue
        seen.add(src)
        page = h.get("page")
        out.append(f"{src} p{page}" if page else src)
        if len(out) >= limit:
            break
    return out


def mechanical_summary(msgs: Optional[Iterable[dict]]) -> str:
    """规则版摘要: 零延迟、零失败率, 保住"聊了什么"。

    用在两种场合: (a) 后台压缩还没跑完时先顶着这 1~2 轮欠账;
    (b) 模型压缩失败/输出不可解析时兜底。
    """
    lines: List[str] = []
    for m in msgs or []:
        text = (m.get("content") or "").strip()
        if not text:
            continue
        role = m.get("role")
        if role == "user":
            lines.append("- 用户: " + _one_line(text, 60))
        elif role == "assistant":
            srcs = _cited_sources(m.get("meta"))
            tail = f" (引自 {', '.join(srcs)})" if srcs else ""
            lines.append("- 助手: " + _first_sentence(text, 120) + tail)
    if not lines:
        return ""
    if len(lines) > MECH_MAX_LINES:
        omitted = len(lines) - MECH_MAX_LINES
        lines = [f"(更早的 {omitted} 行已省略)"] + lines[-MECH_MAX_LINES:]
    return "【机械摘要·待正式压缩】\n" + "\n".join(lines)


# ===================== L2 会话档案 =====================
_PUNCT = set("《》〈〉「」『』“”‘’\"'`，,。.、；;：:？！?!（）()[]【】"
             "—–―−-－·　 \t\n")


def _norm_key(text: str) -> str:
    """档案条目去重键: 去标点/空白/大小写。"""
    s = (text or "").strip().lower()
    return "".join(ch for ch in s if ch not in _PUNCT)


def _item_text(key: str, item: dict) -> str:
    if key == "topics":
        return str(item.get("q") or "").strip()
    if key == "entities":
        return str(item.get("name") or "").strip()
    return str(item.get("text") or "").strip()


def merge_digest(old: Optional[dict], new: Optional[dict],
                 caps: Optional[dict] = None) -> Dict[str, list]:
    """把新抽出的档案并进旧档案: 按归一化文本去重, 保留最近的 turn, 按上限截断。

    去重的意义: 同一个"分析区间 2019–2023"被反复提到时, 档案里只该有一条,
    否则重述会无限膨胀; 保留最近的 turn 是为了让摘要知道"这条还在被引用"。
    """
    caps = caps or DIGEST_CAPS
    old = old if isinstance(old, dict) else {}
    new = new if isinstance(new, dict) else {}
    out: Dict[str, list] = {}
    for key in DIGEST_KEYS:
        bucket: Dict[str, dict] = {}
        for src in (old.get(key) or [], new.get(key) or []):
            for item in src:
                if not isinstance(item, dict):
                    continue
                text = _item_text(key, item)
                norm = _norm_key(text)
                if not norm:
                    continue
                turn = int(item.get("turn") or 0)
                prev = bucket.get(norm)
                if prev is None:
                    merged = {k: v for k, v in item.items() if v not in (None, "")}
                    merged["turn"] = turn
                    merged[{"topics": "q", "entities": "name"}.get(key, "text")] = text
                    bucket[norm] = merged
                else:
                    prev["turn"] = max(int(prev.get("turn") or 0), turn)
                    note = str(item.get("note") or "").strip()
                    if note and note not in str(prev.get("note") or ""):
                        prev["note"] = (str(prev.get("note") or "") + "; " + note
                                        ).strip("; ")
        items = sorted(bucket.values(), key=lambda x: int(x.get("turn") or 0))
        out[key] = items[-int(caps.get(key, 8)):]
    return out


def render_digest(digest: Optional[dict]) -> str:
    """把档案渲染成紧凑的几行文字(放进 system)。"""
    if not isinstance(digest, dict):
        return ""
    lines: List[str] = []
    for key in DIGEST_KEYS:
        parts, seen = [], set()
        for item in (digest.get(key) or []):
            if not isinstance(item, dict):
                continue
            text = _item_text(key, item)
            if not text or text in seen:
                continue
            seen.add(text)
            turn = int(item.get("turn") or 0)
            seg = f"{text}(第{turn}轮)" if turn else text
            note = str(item.get("note") or "").strip()
            if note:
                seg += f" — {note}"
            parts.append(seg)
        if parts:
            lines.append(f"- {DIGEST_LABELS[key]}: " + "; ".join(parts))
    if not lines:
        return ""
    return "【会话档案】(长期事实, 不要逐条复述)\n" + "\n".join(lines)


# ===================== 拼装 =====================
def render_summary_block(summary: Optional[str], digest: Optional[dict],
                         gap_text: Optional[str] = None) -> str:
    """L2 + L1 + 欠账机械摘要, 合成要放进 system 的那一段。"""
    parts: List[str] = []
    d = render_digest(digest)
    if d:
        parts.append(d)
    s = (summary or "").strip()
    if s:
        parts.append("【此前对话摘要】\n" + s)
    g = (gap_text or "").strip()
    if g:
        parts.append(g)
    return "\n\n".join(parts)


def clamp_turn(msg: dict) -> dict:
    """单条消息的硬上限(只治超长, 正常消息原样过)。"""
    role = msg.get("role") or "user"
    raw = msg.get("content") or ""
    cap = ASSIST_TURN_MAX_CHARS if role == "assistant" else USER_TURN_MAX_CHARS
    if len(raw) > cap:
        raw = raw[:cap] + f"\n…(已截断, 原 {len(msg.get('content') or '')} 字)"
    return {"role": role, "content": raw}


def assemble(system_prompt: str, ctx_block: Optional[str],
             recent: Optional[Iterable[dict]], user_prompt: str,
             budget: Optional[int] = None) -> List[dict]:
    """拼出最终发给模型的 messages。

    预算兜底: 从最旧的整轮开始丢, 但至少保留 1 轮(1 问 1 答) —— 把最后
    一问也丢掉等于让模型看不见要它做什么。``budget`` 缺省读运行期配置。
    """
    budget = history_budget() if budget is None else budget
    sys_text = (system_prompt or "").strip()
    block = (ctx_block or "").strip()
    if block:
        sys_text = (sys_text + "\n\n" + block).strip()

    kept = [clamp_turn(m) for m in (recent or [])]
    while len(kept) > 2 and _history_tokens(kept) > budget:
        kept = kept[2:]

    msgs = [{"role": "system", "content": sys_text}]
    msgs.extend(kept)
    msgs.append({"role": "user", "content": user_prompt})
    return msgs


def _history_tokens(msgs: Iterable[dict]) -> int:
    return sum(est_tokens(m.get("content") or "") for m in msgs)
