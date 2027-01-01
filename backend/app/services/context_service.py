# -*- coding: utf-8 -*-
"""多轮对话的上下文服务：三层窗口、机械摘要、后台折叠压缩。

这里不复制 harness 的逻辑，只做"读仓储 -> 调 harness -> 写摘要"的编排：
* L0 最近 KEEP_TURNS 轮逐字、L1 旧轮摘要、L2 结构化档案（topics/entities/
  constraints/open）都在 harness.context 里；
* 压缩折叠、失败兜底在 harness.compress 里；
* 本模块负责把仓储里的消息/摘要喂进去，并在本轮结束后后台触发压缩。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import config

import sys

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

from harness import compress as hcompress          # noqa: E402
from harness import context as hc                  # noqa: E402

log = logging.getLogger("resass.context")

CTX_MAX_MESSAGES = 2000
_busy: set[str] = set()
_busy_lock = threading.Lock()


def load_ctx(repo, user_id: str, session_id: str):
    """读会话消息 + 最新摘要，切成 covered / gap / recent 三段。"""
    msgs = repo.list_messages(user_id, session_id, CTX_MAX_MESSAGES)
    sumrow = repo.latest_summary(user_id, session_id)
    source_max = int((sumrow or {}).get("source_max_id") or 0)
    win = hc.split_window(msgs, source_max)
    return msgs, sumrow, win


def build_ctx_block(win, sumrow: Optional[dict]) -> str:
    """L2 档案 + L1 摘要 + gap 的机械摘要，合成 system 中的那段。"""
    gap_text = hc.mechanical_summary(win.gap) if win.gap else ""
    summary = (sumrow or {}).get("summary") or ""
    # 调大 KEEP_TURNS 后旧轮会重新落进逐字区：摘要还在库里但已不该再注入，
    # 否则同一段话出现两遍。档案不丢（记的是约束/文献等结构化事实）。
    if summary and win.covered_turns == 0 and win.recent:
        summary = ""
    return hc.render_summary_block(
        summary, (sumrow or {}).get("digest") or {}, gap_text
    )


def history_tokens(ctx_block: str, recent: List[dict]) -> int:
    return (hc.est_tokens(ctx_block)
            + sum(hc.est_tokens(m.get("content") or "") for m in recent))


def context_payload(repo, user_id: str, session_id: str) -> Dict[str, Any]:
    """给前端上下文面板/徽标用的完整状态。"""
    msgs, sumrow, win = load_ctx(repo, user_id, session_id)
    block = build_ctx_block(win, sumrow)
    return {
        "turns": hc.count_turns(msgs),
        "covered_turns": win.covered_turns,
        "gap_turns": win.gap_turns,
        "verbatim_turns": win.recent_turns,
        "source_max_id": int((sumrow or {}).get("source_max_id") or 0),
        "summary_version": int((sumrow or {}).get("version") or 0),
        "summary": (sumrow or {}).get("summary") or "",
        "digest": (sumrow or {}).get("digest") or {},
        "context_block": block,
        "est_tokens": history_tokens(block, win.recent),
        "budget_tokens": hc.history_budget(),
        "keep_turns": hc.keep_turns_setting(),
        "need_compress": hc.needs_compress(win),
    }


def make_invoke(llm) -> Callable[[List[dict]], str]:
    """把 LangChain chat model 包成 compress() 需要的 invoke(messages)->text。"""

    def invoke(messages: List[dict]) -> str:
        result = llm.invoke(messages)
        content = getattr(result, "content", result)
        if isinstance(content, list):
            return "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        return str(content or "")

    return invoke


def do_compress(repo, user_id: str, session_id: str,
                invoke: Callable[[List[dict]], str],
                model: str) -> Dict[str, Any]:
    """同步折叠一次；调用方负责决定是在请求内还是后台线程里跑。"""
    msgs, sumrow, win = load_ctx(repo, user_id, session_id)
    if not hc.needs_compress(win):
        return {
            "compressed": False,
            "turns": hc.count_turns(msgs),
            "gap_turns": win.gap_turns,
            "reason": f"欠账不足 {hc.COMPRESS_MIN_TURNS} 轮，无需压缩",
        }
    gap = win.gap
    started = time.time()
    res = hcompress.compress(
        invoke,
        prev_summary=(sumrow or {}).get("summary") or "",
        prev_digest=(sumrow or {}).get("digest") or {},
        new_messages=gap,
        start_turn=win.covered_turns + 1,
        model=model,
    )
    src_max = max(int(m["id"]) for m in gap)
    version = repo.add_summary(
        user_id,
        session_id,
        source_max_id=src_max,
        covered_turns=hc.count_turns(gap),
        summary=res.summary,
        digest=res.digest,
        model=res.model,
        latency_ms=res.latency_ms,
        fallback=res.fallback,
        chars_in=res.chars_in,
        chars_out=res.chars_out,
    )
    elapsed = int((time.time() - started) * 1000)
    return {
        "compressed": version is not None,
        "version": version,
        "turns": hc.count_turns(gap),
        "gap_turns": win.gap_turns,
        "fallback": res.fallback,
        "latency_ms": res.latency_ms,
        "chars_in": res.chars_in,
        "chars_out": res.chars_out,
        "error": res.error,
        "elapsed_ms": elapsed,
        "reason": "" if version is not None else "版本冲突（另一路已在压缩）",
    }


def compress_background(repo, user_id: str, session_id: str,
                        invoke: Callable[[List[dict]], str],
                        model: str) -> None:
    """本轮流式结束后后台压缩；失败只记日志，机械摘要会顶住欠账。"""
    key = f"{user_id}:{session_id}"
    with _busy_lock:
        if key in _busy:
            return
        _busy.add(key)

    def run() -> None:
        try:
            info = do_compress(repo, user_id, session_id, invoke, model)
            if info.get("compressed"):
                tag = "（机械兜底）" if info.get("fallback") else ""
                log.info(
                    "上下文折叠 %s: %s 轮 -> 摘要 v%s%s %sms %s->%s 字",
                    key[:8], info.get("turns"), info.get("version"), tag,
                    info.get("latency_ms"), info.get("chars_in"),
                    info.get("chars_out"),
                )
        except Exception as exc:  # noqa: BLE001
            log.warning("上下文压缩失败（已忽略） %s: %s: %s",
                        key[:8], type(exc).__name__, exc)
        finally:
            with _busy_lock:
                _busy.discard(key)

    threading.Thread(target=run, name=f"compress-{key[:8]}",
                     daemon=True).start()
