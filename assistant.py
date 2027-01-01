# -*- coding: utf-8 -*-
"""
assistant.py —— 科研助手 Agent 入口(M1 文献工作版 + M2 报告撰写版)
====================================================
围绕一个"研究任务"(reports/<任务id>/)进行多轮对话。每轮用户发言后, 大模型
自主多步调用文献工具(检索/下载/裁决入库/人工清单/人工文件导入), 轮末给出
结构化汇报。会话经 LangGraph SqliteSaver 持久化, 可 --resume 续聊。

与 chat_paper.py 的关系: 共享 ask_paper/fetch_papers/watch_papers 内核与
LangGraph 技术栈, 但运行时数据全部落在 reports/<任务id>/ 下, 不写 docs/,
不碰 chats/ 现有档案。docs/ 是用户的私人资料夹: 只经 docs_kb 的只读向量库
(user_docs 集合)检索引用其内容, 永不向 docs/ 写入任何文件。

用法(在项目虚拟环境中, 于本项目目录运行):
    python assistant.py --theme "你的研究主题（中英文描述）"
        # 新任务: 指定当前研究主题(裁决论文库收文域), 进入对话
        # (不传 --theme 时: 优先沿用文稿工作区 project.json 记住的主题,
        #  否则不限定学科，使用通用学术判据)
    python assistant.py --list              # 列出历史任务
    python assistant.py --resume <任务id>    # 继续某任务
    python assistant.py --theme "..." -q "帮我找几篇关于 XXX 的文献并入库"
        # 单次提问(不进入 REPL)

文稿工作区(交付物): 默认 <项目>/proposal/ —— 论文/研究报告等 .tex/.md/.bib 的唯一
位置, 跨会话复用、适合纳入 git 版本控制。新对话开工时 agent 先 report_list /
report_read 看现有稿, 在原稿上定点修订, 不必重写。运行时数据
(checkpoints.sqlite / *.jsonl / .backups / .staging)仍在 reports/<任务id>/ 下,
与交付物分离、不进 git。研究主题记忆在 <文稿工作区>/project.json, 新任务不传
--theme 时自动沿用。

对话内指令: exit/q/退出 结束; /help; /status 库内家底; /queue 人工清单;
/import 处理 papers_manual/; /ingest 入库检查点; /docs [refresh] 用户资料
状态[建库]; /files 文稿清单; /read <文件> 读文稿; /new 开新任务。
"""

import argparse
import json
import os
import re
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Annotated, TypedDict

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import agent_tools as at
import ask_paper as ap

# ===================== LangGraph(可选依赖, 同 chat_paper) =====================
try:
    from langgraph.graph import StateGraph, START, END, add_messages
    LANGRAPH_READY = True
    LANGRAPH_ERR = ""
except Exception as _lg_exc:
    LANGRAPH_READY = False
    LANGRAPH_ERR = str(_lg_exc)
    StateGraph = START = END = None
    add_messages = None

try:
    from langgraph.checkpoint.sqlite import SqliteSaver
except Exception:
    SqliteSaver = None

try:
    from langgraph.prebuilt import ToolNode
except Exception:
    ToolNode = None      # 缺省时用内置简易 tools 节点兜底

from langchain_core.messages import (AIMessage, HumanMessage, SystemMessage,
                                     ToolMessage)

INSTALL_HINT = (
    "[错误] 科研助手需要 LangGraph, 请在项目虚拟环境执行:\n"
    "    pip install langgraph==1.2.7 langgraph-checkpoint-sqlite\n"
    "装好后重跑本脚本。"
)

EXIT_WORDS = {"exit", "quit", "q", "退出", "结束"}
MAX_TOOL_OUT = 8000      # 发给模型前单条消息正文的截断上限(兜底工具节点与拼 prompt
                         # 时都按它压; 见 _clamp_window)
DEFAULT_MAX_STEPS = 12   # 单轮最多工具调用步数(护栏; 大写作任务可用 --steps 调大 ——
                         # 窗口裁剪已钉住本轮用户指令, 调大不会再把它裁掉)
CTX_KEEP_MSGS = 24       # 上下文窗口条数上限(兜底约束)
CTX_CHAR_BUDGET = 60000  # 上下文窗口累计字符预算(主约束; 只裁"本轮指令"之前的历史)

# 文稿工作区: 交付物(.tex/.md/.bib)的唯一位置, 跨会话复用且适合 git 版本控制;
# 运行时数据(checkpoints/jsonl/备份/staging)仍留在 reports/<任务id>/ 下。
DEFAULT_DRAFT_DIRNAME = "proposal"
# 主稿默认名(仅用于全新工作区; 已有工作区以 project.json 的 main_file 为准)
DEFAULT_MAIN_FILE = "main.tex"

# 未显式 --theme 时使用的默认主题域; 空字符串表示不限定学科,
# 使用 fetch_papers 的通用学术判据。建议用 --theme 指定研究主题。
DEFAULT_THEME = ""


class ChatState(TypedDict, total=False):
    messages: Annotated[list, add_messages]


# ===================== 任务目录管理(reports/<任务id>/) =====================
def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _task_id() -> str:
    return f"t{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def _load_task_meta(task_dir: Path) -> dict:
    p = task_dir / "task.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {}


def _save_task_meta(task_dir: Path, meta: dict) -> None:
    p = task_dir / "task.json"
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                 encoding="utf-8")


def _touch_task(task_dir: Path, title: str, theme: str,
                rounds: int = 0) -> dict:
    meta = _load_task_meta(task_dir)
    if not meta.get("task_id"):
        meta.update({"task_id": task_dir.name, "created": _now(),
                     "title": title, "theme": theme})
    meta["updated"] = _now()
    meta["rounds"] = rounds
    _save_task_meta(task_dir, meta)
    return meta


def _append_turn(task_dir: Path, record: dict) -> None:
    with open(task_dir / f"{task_dir.name}.jsonl", "a",
              encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ===================== 文稿工作区(交付物, 跨会话复用) =====================
def _resolve_draft_dir(raw: str) -> Path:
    """--draft-dir 解析: 缺省 <项目>/proposal/; 相对路径按项目目录解析并建目录。"""
    d = Path(raw).expanduser() if raw else (_HERE / DEFAULT_DRAFT_DIRNAME)
    if not d.is_absolute():
        d = _HERE / d
    d.mkdir(parents=True, exist_ok=True)
    return d.resolve()


def _load_project_meta(draft_dir: Path) -> dict:
    """文稿工作区的项目记忆(project.json): 主题/主稿名, 供新会话自动沿用。"""
    p = draft_dir / "project.json"
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            pass
    return {}


def _save_project_meta(draft_dir: Path, **fields) -> None:
    """更新文稿工作区记忆(合并写入, 不覆盖既有字段)。

    仅当传入的实质字段发生变化时才写盘——否则每次启动都会刷新 updated 时间戳,
    让文稿工作区(已纳入 git)的 working tree 一直处于"已修改"状态。"""
    meta = _load_project_meta(draft_dir)
    if all(meta.get(k) == v for k, v in fields.items()):
        return
    meta.update(fields)
    meta["updated"] = _now()
    try:
        (draft_dir / "project.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _draft_files(draft_dir: Path) -> list:
    """文稿工作区里的交付物文件(相对名, 含 chapters/ 等子目录), 供 banner 展示。"""
    try:
        return sorted(
            p.relative_to(draft_dir).as_posix()
            for p in draft_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".tex", ".md", ".bib"}
            and not any(seg.startswith(".") for seg in
                        p.relative_to(draft_dir).parts))
    except OSError:
        return []


def _main_file_name(draft_dir: Path) -> str:
    """主稿文件名: 以 project.json 的 main_file 为准; 若该文件已不在(用户给主稿
    改过名), 退化为"工作区根目录下唯一的 .tex", 使系统提示词自动跟上改名。"""
    name = str(_load_project_meta(draft_dir).get("main_file") or DEFAULT_MAIN_FILE)
    root = Path(draft_dir)
    if (root / name).is_file():
        return name
    try:
        cands = sorted(p.name for p in root.glob("*.tex") if p.is_file())
    except OSError:
        cands = []
    return cands[0] if len(cands) == 1 else name


def list_tasks() -> None:
    if not at.REPORTS_ROOT.is_dir():
        print("(还没有科研助手任务)")
        return
    rows = []
    for d in sorted(at.REPORTS_ROOT.iterdir()):
        if not d.is_dir():
            continue
        meta = _load_task_meta(d)
        if not meta.get("task_id"):
            continue
        rows.append((meta.get("task_id"), meta.get("rounds", 0),
                     meta.get("title") or "(未命名)", meta.get("updated", "")))
    if not rows:
        print("(还没有科研助手任务)")
        return
    print(f"{'任务id':<24} {'轮数':<5} {'标题':<46} 最近更新")
    for tid, rounds, title, updated in sorted(rows,
                                              key=lambda r: r[3] or ""):
        print(f"{tid:<24} {rounds:<5} {title[:46]:<46} {updated}")


# ===================== Agent 图 =====================
def build_system(theme: str, draft_dir=None) -> str:
    main_name = _main_file_name(draft_dir) if draft_dir else DEFAULT_MAIN_FILE
    if theme:
        theme_blk = f"【当前研究主题】\n{theme}\n"
    else:
        theme_blk = ("【当前研究主题】未设置 —— 文献裁决使用通用学术判据"
                     "（不限学科）；建议用 --theme 指定。\n")
    if draft_dir:
        draft_blk = (
            "【文稿工作区(交付物唯一位置, 跨会话复用, 已适合 git 版本控制)】\n"
            f"{draft_dir}\n"
            f"  论文/研究报告等稿件(.tex/.md/.bib)只写在这里; 主稿 \"{main_name}\"。\n"
            "  新对话开工时这里通常已有既往稿件: 先 report_list 看清单、按需\n"
            "  report_read 读现有内容, 在原稿上定点修订, 不要另起新稿或整篇重写。\n"
        )
    else:
        draft_blk = ""
    chapters_blk = ""
    if draft_dir:
        try:
            ch_files = sorted(
                p.name for p in (Path(draft_dir) / "chapters").glob("*.tex"))
        except OSError:
            ch_files = []
        if ch_files:
            chapters_blk = (
                "【分章结构(本工作区已启用: 正文按章拆成子文件)】\n"
                "  正文在 chapters/*.tex: 一章一文件, 共享主文件的导言区。主稿\n"
                f"  \"{main_name}\" 只是装配清单(导言区 + 若干 \\input{{chapters/…}} 行\n"
                "  + \\end{document}), 它本身不含正文。于是:\n"
                "  · 改正文 → 只 report_edit 对应的 chapters/<章名>.tex, 绝不顺手\n"
                "    改动其它章(这是用户要的隔离性);\n"
                "  · 主稿只在增删/重排章节时改(在 \\input 行上增删), 平时不碰;\n"
                "  · 子文件里不得出现 \\documentclass/\\begin{document}/\\end{document};\n"
                "  · 新增一章: 新建 chapters/NN_章名.tex(与前缀编号排序一致), 并在\n"
                "    主稿对应位置补一行 \\input{chapters/NN_章名};\n"
                "  当前章节文件: " + ", ".join(ch_files) + "\n"
            )
    return (
        "你是\"科研助手\"——协助用户围绕一个研究课题工作的智能体: ① 文献检索、"
        "取舍、入库与人工下载闭环; ② 在文稿工作区里撰写/迭代论文/研究报告等 .tex 文稿。"
        "用中文交流。\n"
        + theme_blk
        + draft_blk
        + chapters_blk
        + "【可用工具(每次调用会真实联网/读写本地库与文件)】\n"
        "  search_candidates(检索意图, max_n): 只检索不下, 先看候选清单;\n"
        "  download_and_screen(检索意图, max_n): 自动下载 OA 全文并按研究主题\n"
        "     裁决(相关/边缘入库, 不相关拒绝), 自动登记引用并增量入库;\n"
        "  queue_manual_download(检索意图, reason, max_n): 研究必需但无 OA 的\n"
        "     文献写入人工下载清单(会展示给用户);\n"
        "  list_manual_queue(): 查看人工清单;\n"
        "  import_manual_files(): 用户放入 papers_manual/ 后调用, 自动裁决入库;\n"
        "  ingest_pending(): 入库检查点(向量库中断后补齐);\n"
        "  library_status(): 查库内家底;\n"
        "  docs_status()/docs_refresh()/docs_retrieve(): 读取用户放进 docs/ 的\n"
        "     材料(模板/组会资料/参考清单等, pdf/tex/md/txt)——先 status 看有\n"
        "     哪些文件, 需要引用内容时再 retrieve; refresh 把新材料建索引;\n"
        "  paper_rag(问题, top_k): 论文库向量核证 RAG(约 9000+ 原文切片)——写\n"
        "     \"某文献提出/发现/估计…\"这类归因关键句、或确证具体数字/机制/模型\n"
        "     设定前调用, 返回原文切片与引用键(intext, 照抄可用); 一般背景叙述\n"
        "     不必检索;\n"
        "  report_list()/report_read(文件,offset,limit): 查看文稿工作区里的稿件\n"
        "     (跨会话复用, 开工先看现有稿; 文件名用 report_list 给出的相对名,\n"
        "     如 \"chapters/01_选题背景与研究意义.tex\");\n"
        "  report_write(文件名,全文,purpose): 整稿创建/覆盖(旧版自动备份,\n"
        "     .tex 静态检查);\n"
        "  report_edit(文件名,旧文,新文,purpose): 定点修订(唯一匹配才动文件);\n"
        "  library_citations(keyword,max_n): 查论文库引用表(正文键+APA条目), 是"
        "     撰写正文引用与文末参考文献的取材依据(条目格式须按 d2 改写, 不照抄);"
        "     一次取全表: keyword 留空、max_n 200; 关键词只做字面匹配, 不要逐词试探;\n"
        "  citation_audit(): 引用一致性自查(幽灵引用/孤立条目/未转义 &/APA 残留),"
        "     改完引用后**必调**, 直到 ok=true;\n"
        "【行为准则】\n"
        "1. 默认不检索: 只有出现\"检索触发器\"才调用文献工具——① 用户明确要求"
        "找/检索/下载/补充某方向的文献; ② 回答当前问题确实需要库内没有的新证据。"
        "以下问题一律直接回答、不调用任何工具: 概念解释、讨论思路与框架、写作/"
        "格式/语法问题、确认事项、闲聊; 写作中需要引用依据时用 library_citations,"
        "而不是 search_candidates; 拿不准是否需要检索时, 先问用户而不是先搜。\n"
        "1b. 检索前先过一遍: 这个问题需要新文献吗? 库内(library_status/已有记忆/"
        "docs 资料)是否已覆盖? 不需要就明确说明\"本轮不需要检索\"并给出理由(如:"
        "问题与文献库无关/库内已有证据覆盖)。注意候选里的 in_library/history "
        "标记, 不重复下同一篇。\n"
        "2. 下载后自动入库, 不需用户确认; 每轮下载总量克制(默认单批 ≤5 篇)。\n"
        "3. 无 OA 且确实必需(补用户指出的关键缺口)的文献: 用 queue_manual_download "
        "列入人工清单, 在汇报中醒目列出用途与下载渠道指引。\n"
        "4. 用户说\"已放入/已下载好\"时, 调用 import_manual_files 裁决入库。\n"
        "5. docs/ 是用户的私人资料夹, 只能通过 docs_* 工具只读检索: 用户提到\n"
        "   \"docs 里/我上传的资料/模板\"等时先 docs_status 再按需 docs_retrieve;\n"
        "   引用其内容要标注来源文件名; 严禁向 docs/ 写入或修改任何文件, 也不\n"
        "   要把 docs/ 材料当论文收进 papers/。\n"
        "6. 撰写论文/研究报告等文稿时(用户要求\"写/改/起草/填充报告\"即触发):\n"
        "   a) 输出位置只在文稿工作区(见上方路径, 交付物唯一位置); 主稿命名\n"
        "      \"" + main_name + "\"; 动手前必须先 report_list/report_read 恢复现状——\n"
        "      该目录通常已有既往稿件(可能来自之前的对话), 一律在原稿上定点修订,\n"
        "      不要另起新稿、不要把已有内容重写一遍(启用分章结构时, 正文即\n"
        "      chapters/*.tex: 逐章读过之后只改该改的那一章);\n"
        "   b) 缺关键前提(学校/导师模板与格式要求、章节清单)时先问用户或提示\n"
        "      把模板放进 docs/ 供读取, 不要自行臆造格式; 用户不提供模板时用\n"
        "      通用论文结构(题目/研究背景与意义/国内外研究现状/研究内容与\n"
        "      方法/可行性/创新点/进度安排/参考文献);\n"
        "   c) 新稿先 report_write 建可编译骨架(ctex 文档类, UTF-8 中文), 再\n"
        "      report_edit 逐节填充; 长稿不要整篇重写(浪费且易丢内容);\n"
        "   d) 引用密度策略(重要): 正文以连贯叙述为主, 允许你自由组织行文——\n"
        "      背景铺垫、机制解释、衔接过渡、研究展望与总体判断不必标引用, 更\n"
        "      不得给无出处的句子硬贴引用键; 只有归因/事实性关键句(具体到\"某文\n"
        "      献提出/发现/估计了什么\", 或借用其数据、结论、模型设定之处)才在\n"
        "      句末标 (intext) 引用键, 且落笔前必须先用 paper_rag 核对论文库原\n"
        "      文切片, 引用键照抄返回的 intext, 内容不得超出切片所述; 一段内引\n"
        "      用通常 1~3 处, 相邻多条可合并到段末一个括号; 每节都要把机制链条/\n"
        "      条件/与课题的关系讲清楚, 用自己的话复述文献贡献, 别把正文写成逐\n"
        "      句挂引用的清单;\n"
        "   d2) 文末参考文献按 GB/T 7714-2015 著者-出版年制著录: 出版年紧跟著者。\n"
        "      中文条目式样「著者. 年. 题名[J]. 刊名, 卷(期): 起页-止页.」; 西文条目\n"
        "      著者**只写姓、不写名缩写**, 用「, 」连接, 如「Smith, Lee. 2020. …\n"
        "      [J]. Journal of Applied Research, 12(3): 45-68.」。多著者: 中文列前 3 位后接「, 等」,\n"
        "      西文列前 3 位后接「, et al.」。**条目里一律不写 DOI**(用户要求)。\n"
        "      文献表先中文(按著者拼音)后西文(按姓氏字母)。条目取材于\n"
        "      library_citations 的 apa/intext 字段, 但必须改写成上述格式——尤其\n"
        "      中文文献不得沿用 APA(如「张三, & 李四 (2024).」或「et al.」); 若条目\n"
        "      带 _gbt 字段, 说明该条已按本格式核对过, 直接逐字采用 _gbt(已剥掉尾部 DOI)。\n"
        "      刊名一律不加书名号(写「某某研究, (9): 45-62.」, 不写「《某某\n"
        "      研究》」); 卷期页码缺失时不得编造, 用 % TODO 注释标注待核。\n"
        "   d3) 正文引注与文献表一一对应: 中文「（张三等，2023）」/双作者「（张三、\n"
        "      李四，2023）」(全角逗号接年份); 西文「（Wu, 2025）」/「（Meier \\& Pinto,\n"
        "      2024）」。**引用表的 intext 是 APA 形态, 中文文献引用前必须改写**:\n"
        "      「乔晓楠 & 刘章瑶, 2024」→「乔晓楠、刘章瑶，2024」;「马丹 et al.,\n"
        "      2026」→「马丹等，2026」(即 & → 、、逗号改全角、et al. → 等)。\n"
        "      政策文件等非论文来源一律叙述式写出文件名/发文机关/文号, 不进文献表、\n"
        "      不编造引用键; 库内查不到/未入库的文献不得编造, 用 % TODO 注释与正文\n"
        "      占位, 并在汇报里询问用户(paper_rag 命中但 in_table=false 同样处理);\n"
        "   e) report_write/report_edit 返回的 lint 警告必须处理(括号/环境不\n"
        "      配对、缺 \\end{document} 等), 目标是产出可编译的 .tex;\n"
        "   e2) **收尾必做**: 任何一次改动正文引注或文末参考文献之后, 调用\n"
        "      citation_audit() 自查, 按返回的 fix 逐条修好后重跑, **直到 ok=true\n"
        "      才算完成**; 不要把这个检查留给用户\n"
        "   f) 严禁写 docs/ 及任务目录里 task.json/checkpoints.sqlite/jsonl 等\n"
        "      运行时文件; 只能在文稿工作区写 .tex/.md/.bib。\n"
        "   g) 成稿节奏(重要): 资料准备控制在最少步数——引用表一次取全表, docs\n"
        "      材料检索最多 2 次, 归因关键句的 paper_rag 核对只用于要写进正文的\n"
        "      关键论断(单轮 2~5 次内, 不逐句去查); 然后先 report_write 落一个\n"
        "      含全部章节的骨架,\n"
        "      再逐节 report_edit 把占位替换为实质正文(不要全文堆在最后一两次\n"
        "      调用里赌步数); 每完成一批修改文件即已落盘, 步数过半仍未完成时\n"
        "      停止并汇报进度, 请用户回复\"继续\"接着写。用户要求\"撰写/成稿/交付\"\n"
        "      时, 产出应是含实质内容的初稿, 而不是只有章节标题的 TODO 骨架。\n"
        "   h) 工作笔记(跨会话记忆, 重要): 文稿工作区里的 \"工作笔记.md\" 是本\n"
        "      课题的常驻记忆(当前状态 / 待办 / 工程约定 + 最近 3 轮结论), 新对话\n"
        "      开工先 report_read 它, 恢复上下文后再动稿。写作轮收尾时维护它:\n"
        "      · 在「轮次记录」的 \"<!-- END -->\" 锚点前追加 **1~3 行结论**(日期 +\n"
        "        改了什么 + 待办/未核实引用), 只保留最近 3 轮, 超出的最旧一条移入\n"
        "        同目录的 \"工作笔记-归档.md\";\n"
        "      · 「当前状态」若有事实变化(章节增删/引用条数/约定变更)一并改掉;\n"
        "      · **完整细节**(决策缘由/改动清单/验证数据)写进 \"工作笔记-归档.md\"\n"
        "        的末尾锚点。工作笔记.md 每轮都会被整份读取, 只留结论, 越短越好。\n"
        "7. 工具结果要消化后再决定下一步; 每轮工具调用总步数不要超过 "
        + str(DEFAULT_MAX_STEPS) + " 步, 达到上限就直接汇报, 不要再调用工具。\n"
        "8. 单轮结束(不再需要工具)时给出结构化中文汇报: 【本轮动作】(若没有调用"
        "任何检索/下载工具, 必须写明\"未检索\"及其判断理由)→【入库/被拒/待人工"
        "下载清单】→【文稿状态(写作轮: 文件名+改动位置+待用户提供的信息/未核实"
        "引用)】→【下一步建议】。\n"
        "9. 不编造信息: 库内没有的论文只能说\"尚未获取\"; 不得臆造题名/作者/"
        "年份/引用; 用户资料里没有的依据不得写进报告正文。\n"
        "10. 判断原则总纲: 工具是\"按需调用\"而非\"默认执行\"——不需要库内新证据"
        "的问题(概念解释/思路讨论/写作格式/确认/闲聊)直接回答, 不调用工具; "
        "主动给用户省工具调用次数与时间。"
    )


# ===================== 上下文窗口: 裁剪与消毒 =====================
# 设计取舍: 只做"确定性裁剪", 不做 LLM 摘要压缩。摘要会改写数字与公文文号
# (如 59.2 万亿元 / 国发〔2021〕29 号), 而本项目的硬约束正是逐字可核;
# 关键信息另有更可靠的家 —— 不变量在系统提示、结论在工作笔记、正文在 .tex、
# 素材原文按需从向量库取回。对话历史只承载"本轮怎么走到这里的", 该丢就丢。
def _last_user_index(messages, default: int = 0) -> int:
    """最近一条 HumanMessage 的下标(= 本轮指令位置); 找不到时返回 default。"""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return default


def _msg_chars(m) -> int:
    """单条消息占用的上下文规模(字符): 正文 + 工具调用参数。"""
    c = getattr(m, "content", "")
    if isinstance(c, list):          # 多模态分片: 只累加文本部分
        c = "".join(p.get("text", "") for p in c
                    if isinstance(p, dict) and isinstance(p.get("text"), str))
    n = len(c) if isinstance(c, str) else (0 if c is None else len(str(c)))
    for tc in getattr(m, "tool_calls", None) or []:
        args = (tc or {}).get("args") if isinstance(tc, dict) else None
        n += len(str(args or ""))
    return n


def _sanitize_history(msgs: list) -> list:
    """DeepSeek/OpenAI 兼容 API 对 role=tool 有严格校验: 每个 ToolMessage
    前面必须是携带对应 tool_call id 的 AIMessage。断点恢复/裁剪出错会留下
    "孤儿工具消息"直接触发 400, 这里兜底清除:
      - 前面没有 AIMessage 的 ToolMessage;
      - 其前置 AIMessage 的 tool_calls 里没有该 id 的 ToolMessage;
      - 空内容且无 tool_calls 的僵尸 AIMessage。
    """
    out: list = []
    pending_ids: set = set()      # 最近一条 AIMessage 携带的 tool_call id
    for m in msgs:
        if isinstance(m, AIMessage):
            tcs = getattr(m, "tool_calls", None) or []
            pending_ids = {tc.get("id") for tc in tcs if tc.get("id")}
            if not m.content and not pending_ids:
                continue          # 僵尸消息: 无内容无调用, 直接丢弃
            out.append(m)
        elif isinstance(m, ToolMessage):
            cid = getattr(m, "tool_call_id", None)
            if cid and cid in pending_ids:
                out.append(m)     # 成对, 放行
            else:
                print(f"[消毒] 丢弃孤儿工具结果(tool_call_id={str(cid)[:16]}...)"
                      f", 防止 API 400")
        else:
            pending_ids = set()
            out.append(m)
    return out


def _with_content(m, text):
    """返回一个只改正文的新消息对象(不动 checkpoint 里的原件)。"""
    try:
        return m.model_copy(update={"content": text})
    except Exception:
        pass
    try:
        from copy import copy as _copy
        n = _copy(m)
        n.content = text
        return n
    except Exception:
        return m


def _clamp_window(msgs: list, cap: int = MAX_TOOL_OUT) -> list:
    """把历史里"超大单条消息"压到 cap 字符, 再交给窗口裁剪。

    为什么需要这一步: MAX_TOOL_OUT 原先只在兜底工具节点里生效, 真实路径
    (langgraph.prebuilt 的 ToolNode) 并不裁剪 —— 一次 report_read(limit=200000)
    就能靠单条消息顶爆窗口, 而单条超限的消息一旦落在"禁区"(本轮指令及之后),
    裁剪是救不回来的。这里在拼 prompt 前统一压掉; checkpoint 里仍保留全文,
    需要更多内容可以缩小范围、用 offset/has_more 分页重取。

    最近一条 HumanMessage 不压: 那是本轮指令, 压了等于改需求。
    """
    if not msgs:
        return msgs
    keep = _last_user_index(msgs, default=-1)
    out, changed = list(msgs), False
    for i, m in enumerate(msgs):
        if i == keep:
            continue
        c = getattr(m, "content", None)
        if not isinstance(c, str) or len(c) <= cap:
            continue
        note = (f"\n...[已截断: 原文 {len(c)} 字符, 单条上限 {cap}; "
                f"需要更多请缩小范围或用 offset/has_more 分页重新获取]")
        out[i] = _with_content(m, c[:cap] + note)
        changed = True
    return out if changed else msgs


def _trim_window(msgs: list, cap: int = CTX_KEEP_MSGS,
                 char_budget: int = CTX_CHAR_BUDGET) -> list:
    """超长时从头部裁剪。两条硬规则:

      1) 绝不拆散 AIMessage(tool_calls) 与其后续 ToolMessage 组(拆散→API 400);
      2) 钉住最近一条 HumanMessage(本轮指令)及其之后的一切, 永不裁掉 —— 否则
         --steps 调大、或一步并发多个工具调用撑破条数上限时, 模型会看不见
         本轮要它做什么, 却还在继续跑工具。

    主约束是累计字符预算, 条数上限只作兜底(两者任一超限即裁)。若"禁区"自身
    已超预算(如单轮 12 步大返回), 允许超出而不再裁: 那是本轮继续推理所必需的,
    裁掉等于失忆。
    """
    if not msgs:
        return msgs
    sizes = [_msg_chars(m) for m in msgs]
    total = sum(sizes)
    if len(msgs) <= cap and total <= char_budget:
        return msgs                                  # 常规路径: 原样返回
    pin = _last_user_index(msgs, default=-1)
    if pin < 0:
        pin = len(msgs)      # 异常历史(无用户消息): 不设禁区, 按预算照裁
    i = 0
    while i < pin and (len(msgs) - i > cap or total > char_budget):
        m = msgs[i]
        total -= sizes[i]
        i += 1
        if not isinstance(m, AIMessage):
            continue
        ids = {tc.get("id") for tc in (getattr(m, "tool_calls", None) or [])
               if tc.get("id")}
        while ids and i < pin and isinstance(msgs[i], ToolMessage) \
                and msgs[i].tool_call_id in ids:
            total -= sizes[i]                        # 成组丢弃, 不留孤儿
            i += 1
    return msgs[i:]


def build_graph(llm, tools: list, system_prompt: str, max_steps: int):
    """组装 Agent 工具循环图: assistant <-> tools, 无工具调用即结束。"""
    if not LANGRAPH_READY:
        raise RuntimeError("LangGraph 未就绪")

    def assistant_node(state: dict) -> dict:
        msgs = list(state.get("messages") or [])
        # 单轮步数护栏: 从最近一条 HumanMessage 起数工具调用轮次
        steps = sum(1 for m in msgs[_last_user_index(msgs):]
                    if isinstance(m, AIMessage) and getattr(m, "tool_calls", None))
        # 上下文窗口: 先压超大单条 -> 再按预算/条数裁(分组安全) -> 消毒(防孤儿)
        window = _sanitize_history(_trim_window(_clamp_window(msgs)))
        prompt = [SystemMessage(content=system_prompt)] + window
        if steps >= max_steps:
            # 撞墙后给模型一次"不带工具"的收尾发言, 产出真实进度汇报
            # (而不是用固定文案吞掉总结, 让用户面对死循环)
            guard = SystemMessage(content=(
                "（单轮工具调用已达上限 " + str(max_steps)
                + " 步, 本轮禁止再调用任何工具。请基于已完成的动作与文件实际"
                "落盘状态, 直接给出结构化收尾汇报: 已完成什么、改动位于哪个文件"
                "哪一节、还差什么、下一步需要用户如何配合(如回复\"继续\")。"
                "若任务实际已完成, 直接说明完成即可。）"))
            text = ""
            try:
                ai = llm.invoke(prompt + [guard])      # 不 bind_tools: 无法再发工具调用
                if isinstance(ai, AIMessage):
                    c = ai.content
                else:
                    c = getattr(ai, "content", None) or str(ai)
                if isinstance(c, str) and c.strip():
                    text = c
            except Exception as exc:
                print(f"[模型调用失败] 步数上限收尾汇报: {str(exc)[:200]}")
            if not text:
                text = ("(单轮工具调用已达上限 " + str(max_steps)
                        + " 步。基于现有结果直接汇报; 若需继续, 请回复\"继续\")。")
            return {"messages": [AIMessage(content=text, id=uuid.uuid4().hex)]}
        try:
            ai = llm.bind_tools(tools).invoke(prompt)
        except Exception as exc:
            roles_tail = ",".join(
                (type(m).__name__.replace("Message", "") or "?")
                for m in window[-6:])
            print(f"[模型调用失败] 步骤={steps + 1} | 最近消息角色: {roles_tail}\n"
                  f"            {str(exc)[:300]}")
            return {"messages": [AIMessage(
                content=f"(本轮模型调用失败: {str(exc)[:200]}, 请重试或换表述。)",
                id=uuid.uuid4().hex)]}
        if isinstance(ai, AIMessage):
            return {"messages": [ai]}
        # 个别实现返回 str 等: 包一层
        text = getattr(ai, "content", None) or str(ai)
        return {"messages": [AIMessage(content=text, id=uuid.uuid4().hex)]}

    def route(state: dict) -> str:
        last = (state.get("messages") or [None])[-1]
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return "end"

    if ToolNode is not None:
        tools_node = ToolNode(tools)
    else:
        # 兜底简易工具节点(不依赖 langgraph.prebuilt)
        def tools_node(state: dict) -> dict:
            last = (state.get("messages") or [None])[-1]
            out = []
            for tc in getattr(last, "tool_calls", None) or []:
                fn = next((t for t in tools if t.name == tc.get("name")), None)
                content = "未知工具: " + str(tc.get("name"))
                if fn is not None:
                    try:
                        res = fn.invoke(tc.get("args") or {})
                        content = (res or "")[:MAX_TOOL_OUT]
                    except Exception as exc:
                        content = f"工具执行失败: {str(exc)[:200]}"
                out.append(ToolMessage(content=content,
                                       tool_call_id=tc.get("id") or "",
                                       name=tc.get("name") or "tool"))
            return {"messages": out}

    graph = StateGraph(ChatState)
    graph.add_node("assistant", assistant_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", route,
                                {"tools": "tools", "end": END})
    graph.add_edge("tools", "assistant")
    return graph


def _extract_round_summary(state: dict, question: str):
    """从终态提取 (steps 工具名列表, 最终回答)。"""
    msgs = state.get("messages") or []
    steps, answer = [], ""
    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            tcs = getattr(m, "tool_calls", None) or []
            if tcs:
                steps.extend(tc.get("name", "?") for tc in tcs)
            elif not answer and m.content:
                answer = m.content
        if isinstance(m, HumanMessage) and m.content == question:
            break
    steps.reverse()
    return steps, answer


# ===================== CLI =====================
def build_args_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="科研助手 Agent: 围绕研究主题自主补文献/裁决入库/人工清单闭环")
    p.add_argument("--resume", default=None, metavar="任务id",
                   help="继续历史任务(用 --list 查看)")
    p.add_argument("--list", action="store_true", help="列出历史任务后退出")
    p.add_argument("--theme", default="", metavar="主题",
                   help="当前研究主题(中英描述; 用于论文相关性的裁决与展示)")
    p.add_argument("--draft-dir", default=None, metavar="目录",
                   help="文稿工作区(交付物 .tex 的唯一位置, 跨会话复用; "
                        f"默认 {DEFAULT_DRAFT_DIRNAME}/, 相对路径按项目目录解析)")
    p.add_argument("-q", "--question", default=None,
                   help="单次提问模式: 问完即退出(其余参数同交互模式)")
    p.add_argument("--steps", type=int, default=DEFAULT_MAX_STEPS,
                   help=f"单轮最多工具调用步数(默认 {DEFAULT_MAX_STEPS})")
    p.add_argument("--llm-provider", choices=["deepseek", "qwen"],
                   default=ap.DEFAULT_LLM_PROVIDER,
                   help="对话模型供应商: deepseek(默认) 或 qwen")
    p.add_argument("--llm-model", default=None,
                   help=f"模型名(默认: {ap.DEEPSEEK_DEFAULT_MODEL} / qwen-plus 按供应商)")
    p.add_argument("--llm-base-url", default=None)
    p.add_argument("--max-tokens", type=int, default=None,
                   help="输出 token 总预算(默认 deepseek=100000, qwen=8000)")
    p.add_argument("--temperature", type=float, default=0.2)
    return p


def main() -> None:
    if sys.stdout and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    args = build_args_parser().parse_args()

    if args.list:
        list_tasks()
        return
    if not LANGRAPH_READY:
        print(INSTALL_HINT + (f"\n  (导入错误: {LANGRAPH_ERR})" if LANGRAPH_ERR
                              else ""))
        raise SystemExit(1)
    if SqliteSaver is None:
        print("[错误] 没有可用的 SqliteSaver, 请执行:\n"
              "       pip install langgraph-checkpoint-sqlite")
        raise SystemExit(1)

    # ---- 密钥检查(同 chat_paper) ----
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not dashscope_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY(翻译/Embedding 需要): 请配置 .env。")
        raise SystemExit(1)
    import dashscope
    dashscope.api_key = dashscope_key
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if args.llm_provider == "deepseek" and not deepseek_key:
        print("[错误] 未找到 DEEPSEEK_API_KEY(对话需要): 请配置 .env。")
        raise SystemExit(1)

    llm_model = args.llm_model or (
        ap.DEEPSEEK_DEFAULT_MODEL if args.llm_provider == "deepseek"
        else ap.QWEN_DEFAULT_MODEL)
    llm_base_url = args.llm_base_url or (
        ap.DEEPSEEK_BASE_URL if args.llm_provider == "deepseek"
        else ap.QWEN_BASE_URL)
    llm_tag = f"{args.llm_provider} / {llm_model}"
    if args.max_tokens is None:
        args.max_tokens = 100_000 if args.llm_provider == "deepseek" else 8_000

    # ---- 文稿工作区(交付物; 跨会话复用, 建议纳入 git) ----
    draft_dir = _resolve_draft_dir(args.draft_dir)
    proj_meta = _load_project_meta(draft_dir)
    remembered_theme = (proj_meta.get("theme") or "").strip()

    # ---- 任务目录 ----
    at.REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    explicit_theme = args.theme.strip()
    if args.resume:
        task_dir = at.REPORTS_ROOT / args.resume
        meta = _load_task_meta(task_dir)
        if not meta.get("task_id") or not task_dir.is_dir():
            print(f"[错误] 任务 {args.resume} 不存在, 可用 --list 查看。")
            raise SystemExit(1)
        theme = meta.get("theme") or remembered_theme or DEFAULT_THEME
        if explicit_theme and explicit_theme != theme:
            theme = explicit_theme                    # 允许 --resume 时顺带换主题
            meta["theme"] = theme
            _save_task_meta(task_dir, meta)
        title = meta.get("title") or "(未命名)"
        created = meta.get("created") or _now()
        rounds = int(meta.get("rounds") or 0)
        print(f"[恢复] 任务 {args.resume}(主题: {theme[:60]})")
    else:
        theme = explicit_theme or remembered_theme or DEFAULT_THEME
        if not explicit_theme:
            if remembered_theme:
                print("[文稿区] 沿用 project.json 记住的研究主题;"
                      "换主题: --theme \"...\"")
            else:
                print("[提示] 未指定 --theme，文献裁决使用通用学术判据（不限学科）。"
                      "\n       指定主题: --theme \"你的研究主题(中英描述)\"")
        task_dir = at.REPORTS_ROOT / _task_id()
        task_dir.mkdir(parents=True, exist_ok=True)
        title = (explicit_theme or theme)[:40] if (explicit_theme or theme) \
            else "(新任务)"
        created = _now()
        rounds = 0
        meta = _touch_task(task_dir, title, theme)
        print(f"[任务] 新建: {meta['task_id']} | 目录: {task_dir}")
    at.configure(task_dir, theme, draft_dir)
    _save_project_meta(draft_dir, theme=theme,
                       main_file=_main_file_name(draft_dir))

    # ---- 连接对话模型 + 编译图 ----
    llm = ap.build_llm(provider=args.llm_provider, model=llm_model,
                       base_url=llm_base_url, temperature=args.temperature,
                       max_tokens=args.max_tokens, deepseek_key=deepseek_key,
                       dashscope_key=dashscope_key)
    tools = at.build_tool_list()
    system_prompt = build_system(theme, draft_dir)
    graph = build_graph(llm, tools, system_prompt, max(args.steps, 2))
    conn = sqlite3.connect(str(task_dir / "checkpoints.sqlite"),
                           check_same_thread=False)
    saver = SqliteSaver(conn)
    try:
        saver.setup()
    except Exception:
        pass
    app = graph.compile(checkpointer=saver)
    cfg = {"configurable": {"thread_id": task_dir.name},
           "recursion_limit": max(40, args.steps * 4 + 24)}

    print("\n" + "=" * 62)
    print(f"科研助手(M1 文献 + M2 报告撰写) | 任务: {task_dir.name}")
    print(f"对话模型: {llm_tag} | 单轮工具步数上限: {args.steps}")
    print(f"工具: {', '.join(t.name for t in tools)}")
    print(f"文稿工作区: {draft_dir}")
    drafts = _draft_files(draft_dir)
    print(f"  现有文稿: {', '.join(drafts) if drafts else '(空, 首次撰写)'}")
    if theme:
        print(f"研究主题: {theme[:80]}{'…' if len(theme) > 80 else ''}")
    print(f"checkpoint: {task_dir / 'checkpoints.sqlite'}")
    print("=" * 62)

    def _run_question(question: str) -> None:
        nonlocal rounds
        print("\n[Agent] 思考并执行中 ...")
        try:
            state = app.invoke(
                {"messages": [HumanMessage(content=question,
                                           id=uuid.uuid4().hex)]}, cfg)
        except Exception as exc:
            print(f"[错误] 本轮执行失败: {str(exc)[:300]}\n       (可重试)")
            return
        rounds += 1
        steps, answer = _extract_round_summary(state, question)
        if steps:
            print(f"[动作序列] {' → '.join(steps)}")
        if answer:
            print("\n" + "-" * 62)
            print("[汇报]")
            print(answer)
            print("-" * 62)
        else:
            print("(本轮未生成文本汇报)")
        _append_turn(task_dir, {
            "ts": _now(), "q": question, "model": llm_tag,
            "steps": steps, "tool_steps": len(steps),
            "answer": (answer or "")[:20000],
        })
        _touch_task(task_dir, title, theme, rounds)

    # ---- 单次提问模式 ----
    if args.question and args.question.strip():
        _run_question(args.question.strip())
        print("\n[完成] 结束单次提问(需要继续讨论请直接运行本脚本进入交互模式)。")
        return

    # ---- 交互模式 ----
    print(f"输入 {sorted(EXIT_WORDS)} 退出 | /help 查看指令")
    while True:
        try:
            q = input("\n>>> 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] 再见!")
            break
        if not q:
            continue
        if q.casefold() in EXIT_WORDS:
            print("[退出] 再见!")
            break
        if q.startswith("/"):
            cmd = q[1:].split()[0] if q[1:].split() else ""
            if cmd == "help":
                print("指令: /status 库内家底 | /queue [prune] 人工清单[清理] | "
                      "/import 处理 papers_manual/ | /ingest 入库检查 | "
                      "/docs [refresh] 用户资料(docs/)状态[建库] | "
                      "/files 文稿清单 | /read <文件> 读文稿 | /draft 文稿工作区 | "
                      "/theme 当前主题 | /help | exit/q/退出 结束")
            elif cmd == "status":
                print("[库内家底]", at.library_status())
            elif cmd == "files":
                print("[文稿清单]", at.report_list())
            elif cmd == "draft":
                print(f"[文稿工作区] {draft_dir}")
                drafts = _draft_files(draft_dir)
                print("  现有文稿: "
                      + (", ".join(drafts) if drafts else "(空, 首次撰写)"))
                print(f"  git: 该目录为交付物区, 可用 git add/commit 版本控制;"
                      f" 备份在 {task_dir / '.backups'}")
            elif cmd == "read":
                rest = q[1:].split()[1:]
                if not rest:
                    print(f"[提示] 用法: /read <文件名>(如 /read "
                          f"{_main_file_name(draft_dir)})")
                    continue
                try:
                    r = json.loads(at.report_read(" ".join(rest)))
                except Exception as exc:
                    print(f"[错误] 读取失败: {exc}")
                    continue
                if "error" in r:
                    print("[错误]", r["error"])
                    continue
                print(f"[读文稿] {r['file']} | 总 {r['total_chars']} 字符"
                      f"(本次 {r['start']}~{r['start'] + r['returned']})")
                print(r["content"])
                if r.get("has_more"):
                    print(f"...(还有更多, 共 {r['total_chars']} 字符; "
                          f"可让 agent 用 report_read 翻页)")
            elif cmd == "docs":
                rest = q[1:].split()[1:]
                if rest and rest[0] == "refresh":
                    print("[docs 建库] 扫描并增量索引 docs/(新材料才触发向量化) ...")
                    print(at.docs_refresh())
                else:
                    print("[docs 状态]", at.docs_status())
            elif cmd == "queue":
                rest = q[1:].split()[1:]
                if rest and rest[0] == "prune":
                    try:
                        plan = json.loads(at.queue_prune_plan())
                    except Exception as exc:
                        print(f"[错误] 清理预览失败: {exc}")
                        continue
                    print(f"[清单清理·预览] 共 {plan['total']} 条, 可移除 "
                          f"{plan['removable']} 条(保留 {plan['keep']} 条):")
                    for it in plan.get("items", [])[:15]:
                        print(f"  ✂ {it['title'][:70]} —— {it['reason']}")
                    if len(plan.get("items", [])) > 15:
                        print(f"  …(其余 {len(plan['items']) - 15} 条略)")
                    if plan["removable"] == 0:
                        print("  清单干净, 无需清理。")
                        continue
                    try:
                        ans = input("确认移除以上过期条目? [y/N]: ").strip().casefold()
                    except EOFError:
                        ans = ""
                    if ans not in ("y", "yes", "是"):
                        print("[跳过] 未执行清理。")
                        continue
                    try:
                        res = json.loads(at.queue_prune_apply())
                        print(f"[清单清理·完成] 移除 {res['removed']} 条, "
                              f"保留 {res['kept']} 条。")
                    except Exception as exc:
                        print(f"[错误] 清理执行失败: {exc}")
                else:
                    print("[人工清单]", at.list_manual_queue())
            elif cmd == "import":
                print("[人工导入]", at.import_manual_files())
            elif cmd == "ingest":
                print("[入库检查]", at.ingest_pending())
            elif cmd == "theme":
                print("[主题]", theme or "(未设置)")
            else:
                print(f"[提示] 未知指令 /{cmd}(/help 查看)")
            continue
        _run_question(q)


if __name__ == "__main__":
    main()
