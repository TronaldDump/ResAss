# -*- coding: utf-8 -*-
"""会话内 Markdown 文档规范化、章节大纲与 API 展示。

每个会话最多一份 Markdown 文档；``enabled`` 决定 Agent 是否能编辑它。
关闭文档模式只暂停 Agent 编辑，不删除已有正文，用户仍可下载。
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any, Dict, Optional

from .. import config
from . import document_tree

DEFAULT_FILENAME = "document.md"
MAX_FILENAME_CHARS = 80

_UNSAFE_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f\x7f]')
_MARKDOWN_FENCE_OPEN = re.compile(r"^```(?:markdown|md)\s*$", re.IGNORECASE)


def empty_document(session_id: str) -> Dict[str, Any]:
    """没有文档记录时的统一响应。"""
    return {
        "session_id": session_id,
        "enabled": False,
        "goal": "",
        "filename": DEFAULT_FILENAME,
        "content": "",
        "chars": 0,
        "revision": 0,
        "created_at": None,
        "updated_at": None,
        "exists": False,
        "outline": [],
    }


def document_payload(session_id: str, row: Optional[Dict[str, Any]]
                     ) -> Dict[str, Any]:
    if not row:
        return empty_document(session_id)
    content = row.get("content") or ""
    tree = document_tree.load_sections(row.get("sections"), content)
    return {
        "session_id": session_id,
        "enabled": bool(row.get("enabled")),
        "goal": row.get("goal") or "",
        "filename": row.get("filename") or DEFAULT_FILENAME,
        "content": content,
        "chars": len(content),
        "revision": int(row.get("revision") or 0),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
        "exists": True,
        "outline": document_tree.flatten_outline(tree),
    }


def normalize_goal(value: Any) -> str:
    text = str(value or "").strip()
    if len(text) > config.DOCUMENT_GOAL_MAX_CHARS:
        raise ValueError(
            f"文档目标不能超过 {config.DOCUMENT_GOAL_MAX_CHARS} 个字符"
        )
    return text


def normalize_filename(value: Any) -> str:
    """只保留安全的单层文件名，并确保后缀是 .md。"""
    raw = str(value or "").strip().replace("\\", "/")
    if not raw:
        return DEFAULT_FILENAME
    name = PurePosixPath(raw).name
    name = _UNSAFE_FILENAME.sub("-", name).strip(" .")
    if not name:
        return DEFAULT_FILENAME
    if name.lower().endswith(".md"):
        stem = name[:-3]
    else:
        stem = name
    stem = stem.strip(" .") or "document"
    stem = stem[:MAX_FILENAME_CHARS - 3]
    return f"{stem}.md"


def normalize_content(value: Any) -> str:
    """校验并规范化 Agent 提交的 Markdown 全文。

    有些模型会把整个 Markdown 正文再包一层 ```markdown 代码块；这里只剥离
    这种“整个文档被包住”的情况，保留文档内部正常的代码块。
    """
    text = str(value or "").strip()
    if not text:
        raise ValueError("文档内容为空，未修改文档")
    lines = text.splitlines()
    if (
        len(lines) >= 2
        and _MARKDOWN_FENCE_OPEN.match(lines[0].strip())
        and lines[-1].strip() == "```"
    ):
        text = "\n".join(lines[1:-1]).strip()
    if not text:
        raise ValueError("文档内容为空，未修改文档")
    if len(text) > config.DOCUMENT_MAX_CHARS:
        raise ValueError(
            f"文档正文超过 {config.DOCUMENT_MAX_CHARS} 个字符上限，"
            "请先精简后再更新"
        )
    return text
