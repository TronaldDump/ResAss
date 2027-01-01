# -*- coding: utf-8 -*-
"""Markdown 章节树：解析、渲染、定位与改动。

节点只保存“标题 + 本节正文（到下一个标题为止）+ 子节点”。这样每个章节
可以独立读取/替换；正文中的代码围栏（``` / ~~~）里的 # 不会被误判成标题。
``heading_raw`` 和 ``body`` 都保存原始换行/空白，未编辑的章节在重新渲染时
保持逐字不变。
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

ATX_HEADING = re.compile(r"^( {0,3})(#{1,6})(?:[ \t]+(.*?))?[ \t]*$")
FENCE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
_CLOSING_HASHES = re.compile(r"[ \t]+#+[ \t]*$")
PLACEHOLDER_HEADING = "（未分节正文）"


def new_section_id() -> str:
    return "sec_" + uuid.uuid4().hex[:12]


def _heading_title(text: str) -> str:
    text = _CLOSING_HASHES.sub("", text or "")
    return text.strip()


def _scan_headings(lines: Iterable[str]):
    """产出 ``(line_index, level, heading_title)``，忽略围栏代码块内部。"""
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(lines):
        bare = line.rstrip("\r\n")
        fm = FENCE.match(bare)
        if fence_char:
            if (
                fm
                and fm.group(2)[0] == fence_char
                and len(fm.group(2)) >= fence_len
                and not fm.group(3).strip()
            ):
                fence_char = ""
                fence_len = 0
            continue
        if fm:
            fence_char = fm.group(2)[0]
            fence_len = len(fm.group(2))
            continue
        hm = ATX_HEADING.match(bare)
        if hm:
            yield idx, len(hm.group(2)), _heading_title(hm.group(3) or "")


def parse_document(content: str) -> Dict[str, Any]:
    """把 Markdown 解析成章节树。无标题且非空的文档归入一个虚拟单节。"""
    content = content or ""
    lines = content.splitlines(keepends=True)
    heading_rows = list(_scan_headings(lines))
    if not heading_rows:
        if not content:
            return {"preamble": "", "sections": []}
        node = {
            "id": new_section_id(),
            "level": 0,
            "heading": "",
            "heading_raw": "",
            "body": content,
            "children": [],
            "virtual": True,
        }
        return {"preamble": "", "sections": [node]}

    first_idx = heading_rows[0][0]
    tree: Dict[str, Any] = {
        "preamble": "".join(lines[:first_idx]),
        "sections": [],
    }
    stack: List[Dict[str, Any]] = []
    for pos, (line_idx, level, title) in enumerate(heading_rows):
        next_idx = (
            heading_rows[pos + 1][0]
            if pos + 1 < len(heading_rows)
            else len(lines)
        )
        node = {
            "id": new_section_id(),
            "level": level,
            "heading": title,
            "heading_raw": lines[line_idx],
            "body": "".join(lines[line_idx + 1:next_idx]),
            "children": [],
            "virtual": False,
        }
        while stack and stack[-1]["level"] >= level:
            stack.pop()
        if stack:
            stack[-1]["children"].append(node)
        else:
            tree["sections"].append(node)
        stack.append(node)
    return tree


def _render_node(node: Dict[str, Any]) -> str:
    return (
        (node.get("heading_raw") or "")
        + (node.get("body") or "")
        + "".join(_render_node(child) for child in (node.get("children") or []))
    )


def render_document(tree: Dict[str, Any]) -> str:
    return (
        (tree.get("preamble") or "")
        + "".join(_render_node(node) for node in (tree.get("sections") or []))
    )


def load_sections(raw_sections: Any, fallback_content: str = "") -> Dict[str, Any]:
    """解析数据库里的 sections JSON；空或不合法时从正文重建。"""
    if isinstance(raw_sections, dict):
        tree = raw_sections
    elif isinstance(raw_sections, str) and raw_sections.strip():
        try:
            tree = json.loads(raw_sections)
        except ValueError:
            tree = None
    else:
        tree = None
    if (
        isinstance(tree, dict)
        and isinstance(tree.get("sections"), list)
        and isinstance(tree.get("preamble", ""), str)
    ):
        return tree
    return parse_document(fallback_content or "")


def dump_sections(tree: Dict[str, Any]) -> str:
    return json.dumps(tree, ensure_ascii=False)


def body_chars(node: Dict[str, Any]) -> int:
    return len((node.get("body") or "").strip())


def _node_title(node: Dict[str, Any]) -> str:
    title = (node.get("heading") or "").strip()
    if title:
        return title
    return PLACEHOLDER_HEADING if node.get("virtual") else "（无标题）"


def _subtree_chars(node: Dict[str, Any]) -> int:
    return body_chars(node) + sum(
        _subtree_chars(child) for child in (node.get("children") or [])
    )


def _subtree_count(node: Dict[str, Any]) -> int:
    return 1 + sum(
        _subtree_count(child) for child in (node.get("children") or [])
    )


def flatten_outline(tree: Dict[str, Any], *, include_preview: bool = False
                    ) -> List[Dict[str, Any]]:
    """深度优先的章节清单；只含元数据，不默认返回正文。"""
    out: List[Dict[str, Any]] = []

    def walk(nodes: List[Dict[str, Any]], path: List[str], depth: int) -> None:
        for node in nodes or []:
            title = _node_title(node)
            heading_path = [*path, title]
            item: Dict[str, Any] = {
                "id": str(node.get("id") or ""),
                "level": int(node.get("level") or 0),
                "title": title,
                "path": " > ".join(heading_path),
                "depth": depth,
                "chars": body_chars(node),
                "children_count": len(node.get("children") or []),
                "subtree_sections": _subtree_count(node),
                "subtree_chars": _subtree_chars(node),
                "virtual": bool(node.get("virtual")),
            }
            if include_preview:
                body = (node.get("body") or "").strip()
                item["preview"] = body[:160]
            out.append(item)
            walk(node.get("children") or [], heading_path, depth + 1)

    walk(tree.get("sections") or [], [], 0)
    return out


def _node_index(tree: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}

    def walk(nodes: List[Dict[str, Any]], ancestors: List[str],
             siblings: List[Dict[str, Any]]) -> None:
        for pos, node in enumerate(nodes or []):
            title = _node_title(node)
            path_titles = [*ancestors, title]
            index[str(node["id"])] = {
                "node": node,
                "path": " > ".join(path_titles),
                "title": title,
                "siblings": siblings,
                "index": pos,
            }
            walk(node.get("children") or [], path_titles,
                 node.get("children") or [])

    walk(tree.get("sections") or [], [], tree.get("sections") or [])
    return index


def find_section(tree: Dict[str, Any],
                 section_id: str) -> Optional[Dict[str, Any]]:
    entry = _node_index(tree).get(str(section_id))
    return entry["node"] if entry else None


def body_has_headings(body: str) -> bool:
    return any(True for _ in _scan_headings((body or "").splitlines(keepends=True)))


def normalize_body(body: str) -> str:
    text = (body or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    return (text + "\n\n") if text else ""


def replace_section_body(tree: Dict[str, Any], section_id: str,
                         body: str) -> Dict[str, Any]:
    if body_has_headings(body):
        raise ValueError("章节正文不能包含新的 Markdown 标题；新增章节请用 insert_section")
    index = _node_index(tree)
    entry = index.get(str(section_id))
    if entry is None:
        raise ValueError(f"章节不存在：{section_id}")
    node = entry["node"]
    node["body"] = normalize_body(body)
    return {
        "id": node["id"],
        "title": entry["title"],
        "path": entry["path"],
        "revision": None,
    }


def collect_removals(tree: Dict[str, Any],
                     section_ids: Iterable[str]) -> Dict[str, Any]:
    index = _node_index(tree)
    requested: List[str] = []
    seen: set[str] = set()
    for sid in section_ids:
        sid = str(sid)
        if sid in seen:
            continue
        if sid not in index:
            raise ValueError(f"章节不存在：{sid}")
        requested.append(sid)
        seen.add(sid)
    if not requested:
        raise ValueError("至少需要指定一个要删除的章节")

    remove_ids: set[str] = set()
    top_sections: List[Dict[str, Any]] = []
    for sid in requested:
        entry = index[sid]
        node = entry["node"]
        subtree: List[str] = []

        def collect(current: Dict[str, Any]) -> None:
            cid = str(current["id"])
            if cid not in remove_ids:
                remove_ids.add(cid)
                subtree.append(cid)
            for child in current.get("children") or []:
                collect(child)

        collect(node)
        top_sections.append({
            "id": node["id"],
            "title": entry["title"],
            "path": entry["path"],
            "chars": body_chars(node),
            "subtree_sections": _subtree_count(node),
            "subtree_chars": _subtree_chars(node),
            "has_children": bool(node.get("children")),
        })
    total_chars = sum(
        body_chars(index[sid]["node"]) for sid in remove_ids if sid in index
    )
    return {
        "top_sections": top_sections,
        "remove_ids": sorted(remove_ids),
        "total_sections": len(remove_ids),
        "total_chars": total_chars,
        "has_children": any(item["has_children"] for item in top_sections),
    }


def remove_sections(tree: Dict[str, Any],
                    section_ids: Iterable[str]) -> Dict[str, Any]:
    summary = collect_removals(tree, section_ids)
    remove_ids = set(summary["remove_ids"])

    def prune(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        kept: List[Dict[str, Any]] = []
        for node in nodes or []:
            if str(node.get("id")) in remove_ids:
                continue
            node["children"] = prune(node.get("children") or [])
            kept.append(node)
        return kept

    tree["sections"] = prune(tree.get("sections") or [])
    return summary


def _root_insert_level(tree: Dict[str, Any]) -> int:
    for node in tree.get("sections") or []:
        level = int(node.get("level") or 0)
        if level > 0:
            return min(level, 6)
    return 1


def insert_section(tree: Dict[str, Any], *, title: str, body: str = "",
                   parent_id: str = "", after_id: str = "") -> Dict[str, Any]:
    title = " ".join(str(title or "").split())
    if not title:
        raise ValueError("新增章节需要非空标题")
    if parent_id and after_id:
        raise ValueError("parent_id 与 after_id 只能提供一个")
    if body_has_headings(body):
        raise ValueError("章节正文不能包含新的 Markdown 标题")
    index = _node_index(tree)
    parent_id = str(parent_id or "")
    after_id = str(after_id or "")
    if parent_id:
        entry = index.get(parent_id)
        if entry is None:
            raise ValueError(f"父章节不存在：{parent_id}")
        parent = entry["node"]
        level = int(parent.get("level") or 0) + 1
        if level > 6:
            raise ValueError("Markdown 标题层级最多到 6 级")
        target_list = parent.setdefault("children", [])
    elif after_id:
        entry = index.get(after_id)
        if entry is None:
            raise ValueError(f"插入位置不存在：{after_id}")
        after = entry["node"]
        level = int(after.get("level") or 0)
        if level < 1:
            raise ValueError("未分节正文不能作为同级插入位置；请指定 parent_id")
        target_list = entry["siblings"]
        pos = entry["index"] + 1
    else:
        level = _root_insert_level(tree)
        target_list = tree.setdefault("sections", [])
        pos = len(target_list)

    node = {
        "id": new_section_id(),
        "level": level,
        "heading": title,
        "heading_raw": f"{'#' * level} {title}\n",
        "body": normalize_body(body),
        "children": [],
        "virtual": False,
    }
    if after_id:
        target_list.insert(pos, node)
    else:
        target_list.append(node)
    new_entry = _node_index(tree).get(node["id"])
    return {
        "id": node["id"],
        "title": title,
        "path": new_entry["path"] if new_entry else title,
        "level": level,
    }


def tree_is_empty(tree: Dict[str, Any]) -> bool:
    if (tree.get("preamble") or "").strip():
        return False
    sections = tree.get("sections") or []
    if not sections:
        return True
    if len(sections) == 1 and sections[0].get("virtual"):
        return not (sections[0].get("body") or "").strip()
    return False


def find_entry(tree: Dict[str, Any], section_id: str) -> Optional[Dict[str, Any]]:
    return _node_index(tree).get(str(section_id))
