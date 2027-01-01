# -*- coding: utf-8 -*-
"""引用一致性审计(命令行): 正文引注 ↔ 文末 \\bibitem 双向零差集 + 危险字符。

实现只有一份: 复用 agent_tools.citation_audit_core —— 在线 Agent 的
citation_audit() 工具调用的就是它; 本脚本只负责跑一遍并输出可读报告。

用法:
    python audit_citations.py [文稿工作区]      # 默认 <项目>/proposal
退出码: 0 = 通过; 1 = 有问题; 2 = 出错
"""
import io
import json
import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8",
                                  errors="replace")
except Exception:
    pass

import agent_tools as at                                      # noqa: E402

root = (pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else _HERE / "proposal")
try:
    res = at.citation_audit_core(root)
except Exception as exc:
    print("审计失败:", exc)
    raise SystemExit(2)

L = [f"文稿: {root}"]
if res.get("skipped"):
    L.append("跳过: " + res["skipped"])
else:
    L.append(f"文末条目 {res['bib_items']} | 正文(首作者,年) {res['intext_keys']}")
    for key, title, hint in (
            ("ghosts", "[正文→文末] 幽灵引用", "正文引了但文末没有条目"),
            ("orphans", "[文末→正文] 孤立条目", "文末有条目但正文从未引用"),
            ("unescaped_ampersand", "[危险字符] 未转义的 &", "LaTeX 会编译失败"),
            ("apa_style_bibitems", "[体例] APA 残留", "应改为 GB/T 7714-2015"),
            ("suspicious", "[正文→文末] 叙述式未配对", "需人工确认")):
        rows = res.get(key) or []
        L.append(f"\n{title}: {len(rows)}    ({hint})")
        for r in rows[:20]:
            L.append("   " + json.dumps(r, ensure_ascii=False))
    L.append("\n" + ("✔ 零差集成立, 无危险字符, 无体例残留"
                     if res["ok"] else "!! 见上; " + res.get("fix", "")))

text = "\n".join(L)
print(text)
try:
    out = _HERE / "reports" / "citation_audit.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
except Exception:
    pass
raise SystemExit(0 if res.get("ok") else 1)
