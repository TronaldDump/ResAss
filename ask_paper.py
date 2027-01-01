# -*- coding: utf-8 -*-
"""
ask_paper.py —— 基于 Qdrant 向量库的论文问答脚本
=================================================
流程: 用户提问 -> 千问 Embedding 编码 -> Qdrant 检索 top-k 切片
      -> 拼接上下文 -> 对话大模型生成带页码引用的回答。

默认使用 DeepSeek(deepseek-flash)作为对话模型, 也可切回千问(qwen-plus)。

用法(在项目虚拟环境中运行):
    python ask_paper.py
        # 交互模式: 连接一次后循环等待输入问题, 输入 exit / q / 退出 结束
    python ask_paper.py -q "论文对数据隐私是怎么分析的？" -k 6
        # 单次提问模式(适合脚本调用 / 一次一问)
    python ask_paper.py --llm-provider qwen               # 切回千问 qwen-plus
    python ask_paper.py --llm-provider qwen --llm-model qwen-turbo
    python ask_paper.py --llm-model deepseek-v4-pro      # 换其他 deepseek 模型

密钥: 对话走 DEEPSEEK_API_KEY(.env); Embedding 走 DASHSCOPE_API_KEY(.env)。
前置条件: 已运行 ingest_paper.py 完成入库。
依赖: qdrant-client / langchain-qdrant / langchain-core / dashscope /
      langchain-openai / langchain-deepseek / python-dotenv
"""

import argparse
import json
import os
import re
import threading
import time
from typing import Optional

import dashscope
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ===================== 配置 =====================
DEFAULT_COLLECTION = "research_papers"
DEFAULT_QDRANT_URL = "http://localhost:16333"
DEFAULT_EMBED_MODEL = "qwen3.7-text-embedding-flash"
DEFAULT_TOP_K = 12
# "近三年"只用于清单标注与选择层平局, 不再叠加到分数上:
# 旧实现 +0.05 是相邻余弦差(0.001–0.01)的 5–50 倍, 实测会把 7/8 的结果换掉。
RECENT_YEARS = 3

# ---- 对话模型配置: 默认 DeepSeek, 可切千问 ----
DEFAULT_LLM_PROVIDER = "deepseek"          # deepseek | qwen
# 当前默认对话模型: deepseek-flash(正式名; 原预览版别名
# "deepseek-v4.1-flash-expires-on-0910" 已于 2026-09-10 被官方下线)。
# 换模型只需改这一行常量即可全局生效(ask_paper / chat_paper / fetch_papers
# 共用); 需要更强推理时可 --llm-model deepseek-v4-pro。
DEEPSEEK_DEFAULT_MODEL = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
QWEN_DEFAULT_MODEL = "qwen-plus"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 交互模式下输入这些词退出
EXIT_WORDS = {"exit", "quit", "q", "退出", "结束"}

# 最近一次检索的中间量(每线程独立): 供 web 的 meta 事件展示"哪几路起了作用"。
_TRACE_LOCAL = threading.local()


def last_retrieval_trace() -> dict:
    """返回本线程最近一次 retrieve_ranked 的 trace(没有则空 dict)。"""
    return getattr(_TRACE_LOCAL, "value", None) or {}

SYSTEM_PROMPT = (
    "你是一个严谨的科研论文助手, 擅长把检索到的文献切片整理成完整详尽的学术综述。"
    "要求: 1) 只基于给定切片内容回答, 不编造切片中不存在的信息; "
    "2) 尽量全面: 把切片中与问题相关的所有讨论点都组织出来, 分点/分维度详尽阐述, "
    "解释清楚来龙去脉, 不要简单带过; "
    "3) 引用规范(最重要): 每个切片标题栏的「出处:」括号内就是该切片的完整学术引用, "
    "形如 (作者, 年份, 第X页)(跨页缝合切片为 第X-Y页)。凡是根据切片做出的论断、数字"
    "或结论, 必须在该句/该论点结束处紧跟引用, 且括号内容必须与切片标题栏完全一致——"
    "作者与年份照抄, 不得改写或换成其他写法, 页码必须是该切片标题栏给出的页码/页码范围。"
    "综合多个来源时用分号并列, 例如: "
    "一组实验显示该效应在样本内稳定存在 (Lee & Park, 2020, 第2页); 方法细节"
    "见原文 (Chen, Wang, & Li, 2021, 第8页)。正文不要自行编写文末"
    "「参考文献」清单, 系统会在回答结束后统一附上; "
    "4) 若切片只覆盖部分内容, 先尽量答全能回答的部分, 再在末尾说明哪些方面"
    "切片中没有覆盖到。请用中文回答, 引用括号中的作者年份保留英文原文。"
)

# ===================== 引用信息表(数据外置) =====================
# 引用信息是纯数据, 放在独立文件 paper_citations.json(与本脚本同目录),
# 避免论文越收越多导致 ask_paper.py 臃肿。键 = 库内文件名(metadata['source']),
# 值: intext = 正文引用键(作者-年份, 同作者同年按 APA 规则加 a/b),
#     apa    = 文末参考文献条目(APA 风格)。
# 表内信息建议取自各 PDF 首页可核实的刊名/卷期/页码/DOI;
# 未收录的文件会自动走 _citation_for 的通用文件名推断, 不影响运行。
CITE_INFO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "paper_citations.json")


def _load_cite_info() -> dict:
    """读取 paper_citations.json; 失败(缺失/损坏)时告警并返回空表。"""
    try:
        with open(CITE_INFO_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[警告] 引用信息文件读取失败({exc}), 将退化为按文件名通用推断。\n"
              f"       期望路径: {CITE_INFO_PATH}")
        return {}
    # 跳过以 "_" 开头的键(JSON 不支持注释, 用 "_说明" 字段代替)
    return {k: v for k, v in data.items() if not k.startswith("_")}


CITE_INFO = _load_cite_info()


def _citation_for(source: str, table: dict | None = None):
    """返回 (intext键, apa条目): 优先查引用表, 否则从文件名通用推断。"""
    info = (CITE_INFO if table is None else table).get(source)
    if info:
        return info["intext"], info["apa"]
    year_m = re.search(r"(?:19|20)\d{2}", source)
    year = year_m.group(0) if year_m else "n.d."
    stem = re.sub(r"\.pdf$", "", source)
    return f"{stem}, {year}", f"{stem} ({year}). [本地 PDF 文档: {source}]"


def _cite_par(intext: str, page) -> str:
    """拼出完整引用括号, 如 (Cong, Xie, & Zhang, 2021b, 第5页)。"""
    return f"({intext}, 第{page}页)"


def _page_label(meta: dict) -> str:
    """页码显示: 单页切片 '5'; 跨页缝合切片(metadata 含 page_end)显示 '5-6'。"""
    p = meta.get("page", "?")
    pe = meta.get("page_end")
    if pe not in (None, p):
        return f"{p}-{pe}"
    return str(p)


class QwenFlashEmbeddings(Embeddings):
    """与 ingest_paper.py 完全一致的嵌入实现(保证检索与入库口径相同)。"""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
        self.model_name = model_name

    def embed_documents(self, texts):
        from http import HTTPStatus
        embeddings = []
        for text in texts:
            resp = dashscope.TextEmbedding.call(model=self.model_name, input=[text])
            if resp.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    f"Embedding 失败: {resp.code} - {resp.message}"
                )
            embeddings.append(resp.output["embeddings"][0]["embedding"])
        return embeddings

    def embed_query(self, text: str):
        return self.embed_documents([text])[0]

    def embed_many(self, texts):
        """一次请求批量编码(供子句召回用)。

        实测 3 个子句批量 0.19s, 而逐条 3 次约 1.5s —— 长问句切分因此几乎
        是免费的。批量失败时退回逐条, 不让一条脏文本拖垮整批。
        """
        from http import HTTPStatus
        texts = list(texts)
        if not texts:
            return []
        if len(texts) > 1:
            resp = dashscope.TextEmbedding.call(model=self.model_name,
                                                input=texts)
            if resp.status_code == HTTPStatus.OK:
                rows = sorted(resp.output.get("embeddings") or [],
                              key=lambda r: r.get("text_index", 0))
                if len(rows) == len(texts):
                    return [r["embedding"] for r in rows]
        return self.embed_documents(texts)


def build_llm(provider: str, model: str, base_url: str, temperature: float,
              max_tokens: int, deepseek_key: str, dashscope_key: str):
    """按供应商构造对话模型(deepseek -> ChatDeepSeek / qwen -> ChatOpenAI)。"""
    if provider == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(
            model=model,
            api_key=deepseek_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    # qwen (DashScope OpenAI 兼容模式)
    return ChatOpenAI(
        model=model,
        api_key=dashscope_key,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _source_year(source: str) -> Optional[int]:
    """从文件名/引用表推断论文年份(供近三年加权)。查不到返回 None。"""
    info = CITE_INFO.get(source)
    if isinstance(info, dict):
        m = re.search(r"(?:19|20)\d{2}[a-f]?$", info.get("intext", "") or "")
        if m:
            return int(m.group(0)[:4])
    m = re.search(r"(?:19|20)\d{2}", source)
    return int(m.group(0)) if m else None


def retrieve_ranked(vector_store, question: str, top_k: int,
                    cite_info: dict | None = None):
    """检索切片(ask_paper / chat_paper / agent_tools / web 共用同一口径)。

    走 harness.retrieval 的多路召回: 向量路 + 词法路(罕见术语/缩写)+ 子句路
    (长问句), RRF 融合后重排, 再按"篇覆盖 + 相对分门控"决定真正返回几条。
    top_k 语义已改为**上限**(默认 4–8 条, 综述型最多 12 条), 不再是精确条数。

    多路召回不可用时自动退回单路向量检索, 调用方无感知。

    返回 (results, cite_by_src, order, recent_hit):
      results     [(Document, 相关度分数)] 覆盖感知排序后的切片列表
      cite_by_src {source: (intext键, apa条目)}  来源引用信息
      order       [source...] 各来源首次出现顺序(供文末参考文献去重/排序)
      recent_hit  是否有近3年文献命中(供清单标注)
    集合为空或检索失败时返回 ([], {}, [], False)。
    """
    now_year = time.localtime().tm_year
    trace = {}
    try:
        from harness import retrieval as hr
        res = hr.search_store(vector_store, question, top_k=top_k,
                              trace_out=trace)
        pairs = res.documents()
        trace = res.trace
    except Exception as exc:                              # noqa: BLE001
        # 多路召回是增强, 不是依赖: 任何异常都退回原来的一路向量检索。
        print(f"[提示] 多路召回不可用({type(exc).__name__}: {exc}), "
              f"退回单路向量检索。")
        pairs = vector_store.similarity_search_with_score(question, k=top_k)
        trace = {"fallback": "dense_only",
                 "error": f"{type(exc).__name__}: {exc}"}
    _TRACE_LOCAL.value = trace

    if not pairs:
        return [], {}, [], False

    cite_by_src = {}
    order = []
    for doc, _score in pairs:
        src = doc.metadata.get("source", "?")
        if src not in cite_by_src:
            cite_by_src[src] = _citation_for(src, cite_info)
            order.append(src)
    # 近三年标记只用于清单标注, 不再参与打分(旧实现 +0.05 会盖过余弦差)。
    recent_hit = any(
        (_source_year(src) or 0) >= now_year - RECENT_YEARS for src in order)
    return pairs, cite_by_src, order, recent_hit


def slice_blocks(results, cite_by_src: dict):
    """把检索结果拼成 (context_parts, display_lines), ask_paper/chat_paper 共用:
      context_parts  给模型的切片块: 标题栏含完整引用括号(作者+年份+页码),
                     让模型能原样照抄, 形如 【切片i | 出处: (…, 第X页)】+ 正文
      display_lines  检索清单的打印行([i] 出处+相似度+正文头)
    """
    context_parts = []
    display_lines = []
    for i, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "?")
        intext, _ = cite_by_src[src]
        cite = _cite_par(intext, _page_label(doc.metadata))
        display_lines.append(
            f"  [{i}] 出处 {cite}  (相关度≈{score:.3f}) "
            f"| {doc.page_content[:60].strip()} ..."
        )
        context_parts.append(f"【切片{i} | 出处: {cite}】\n{doc.page_content}")
    return context_parts, display_lines


def stream_answer(llm, llm_tag: str, question_show: str, messages: list,
                  order: list, cite_by_src: dict, *,
                  usage_out: Optional[dict] = None) -> str:
    """流式生成并打印回答正文 + 文末参考文献(ask_paper/chat_paper 共用输出样式)。
    messages 为已组装好的 system/历史/最终 user 消息;
    usage_out 可选: 传入 dict 时从流式 chunk 里收集用量
    {"prompt_tokens", "completion_tokens"}(拿不到则为空);
    返回完整回答文本; 模型未生成正文时打印提示并返回空串。"""
    print(f"[{llm_tag}] 生成回答中(流式, 模型若先思维链推理则需稍候出现正文) ...")
    print("\n" + "=" * 60)
    print(f"[问题]: {question_show}")
    print("=" * 60)
    print("[AI 回答]:")
    answer_parts = []
    for chunk in llm.stream(messages):
        piece = getattr(chunk, "content", None)
        if piece is None:
            continue
        # OpenAI 兼容接口的 content 一般是 str; 个别模型给 list 时只取文本块
        if isinstance(piece, list):
            text = "".join(
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in piece
            )
        else:
            text = str(piece)
        if text:
            answer_parts.append(text)
            print(text, end="", flush=True)
        # 用量收集(尽力而为: 多数接口只在最后几个 chunk 携带 usage)
        if usage_out is not None:
            um = getattr(chunk, "response_metadata", None) or {}
            usage = um.get("usage") if isinstance(um, dict) else None
            if isinstance(usage, dict):
                pt = usage.get("prompt_tokens") or 0
                ct = usage.get("completion_tokens") or 0
                if pt or ct:
                    usage_out["prompt_tokens"] = (
                        usage_out.get("prompt_tokens", 0) + pt)
                    usage_out["completion_tokens"] = (
                        usage_out.get("completion_tokens", 0) + ct)
    print()  # 结束流式输出行
    answer_text = "".join(answer_parts).strip()
    if not answer_text:
        print("[提示] 模型本次没有生成正文(思维链推理占满了 token 预算)。")
        print("       请继续调大 --max-tokens(以所用 deepseek 模型输出上限为界)")
        print("       或减小 -k 后再问一次。")
        return ""
    # 文末附上本次检索涉及文献的 APA 参考文献表(按作者字母序)
    if order:
        print("\n" + "-" * 60)
        print("[参考文献] 本次回答涉及文献(APA 作者-年份制; 页码均为本地 PDF 文件页序):")
        for src in sorted(order, key=lambda s: cite_by_src[s][1]):
            print(f"  {cite_by_src[src][1]}  [库内文件: {src}]")
        print("-" * 60)
    return answer_text


def ask_once(vector_store, llm, llm_tag: str, question: str, top_k: int) -> None:
    """单轮问答(输出与历史版本逐字一致): 检索 -> 清单 -> 流式回答 -> 参考文献。
    逻辑已拆到 retrieve_ranked / slice_blocks / stream_answer, 供 chat_paper.py 复用。
    """
    results, cite_by_src, order, recent_hit = retrieve_ranked(
        vector_store, question, top_k)
    if not results:
        print("[提示] 未检索到相关切片(集合为空?), 请先运行 ingest_paper.py")
        return

    context_parts, display_lines = slice_blocks(results, cite_by_src)
    print("\n" + "-" * 60)
    tag = " (近3年文献已加权上浮)" if recent_hit else ""
    print(f"检索到 top-{len(results)} 个相关切片:{tag}")
    print("\n".join(display_lines))
    print("-" * 60)

    user_prompt = (
        f"【文献切片】\n"
        f"{chr(10).join(context_parts)}\n\n"
        f"【用户提问】\n{question}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    stream_answer(llm, llm_tag, question, messages, order, cite_by_src)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="检索 Qdrant 中的论文切片并问答(默认交互模式, 可 -q 单次提问)"
    )
    parser.add_argument("-q", "--question", default=None,
                        help="问题文本; 缺省时进入交互模式, 可连续提问")
    parser.add_argument("-k", "--top-k", type=int, default=DEFAULT_TOP_K,
                        help=f"检索条数上限(默认 {DEFAULT_TOP_K}; "
                             f"实际返回 4–12 条, 由覆盖与相关度决定)")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--url", default=DEFAULT_QDRANT_URL)
    parser.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument("--llm-provider",
                        choices=["deepseek", "qwen"],
                        default=DEFAULT_LLM_PROVIDER,
                        help="对话模型供应商: deepseek(默认) 或 qwen")
    parser.add_argument("--llm-model", default=None,
                        help=f"对话模型名(默认: {DEEPSEEK_DEFAULT_MODEL} / qwen-plus 按供应商)")
    parser.add_argument("--llm-base-url", default=None,
                        help="对话 API 端点(默认按供应商自动选择)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="输出 token 总预算(含思维链推理)。不指定时按供应商给默认值: "
                             "deepseek=100000(以所用模型输出上限为界), "
                             "qwen=8000。回答被截断可继续调大, 但不能超过所用模型上限")
    parser.add_argument("--temperature", type=float, default=0.2)
    args = parser.parse_args()

    # ---- 密钥检查 ----
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not dashscope_key:
        print("[错误] 未找到 DASHSCOPE_API_KEY(Embedding 需要): "
              "请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)
    dashscope.api_key = dashscope_key

    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if args.llm_provider == "deepseek" and not deepseek_key:
        print("[错误] 未找到 DEEPSEEK_API_KEY(对话需要): "
              "请在 .env 中配置或设置环境变量。")
        raise SystemExit(1)

    llm_model = args.llm_model or (
        DEEPSEEK_DEFAULT_MODEL if args.llm_provider == "deepseek"
        else QWEN_DEFAULT_MODEL
    )
    llm_base_url = args.llm_base_url or (
        DEEPSEEK_BASE_URL if args.llm_provider == "deepseek"
        else QWEN_BASE_URL
    )
    llm_tag = f"{args.llm_provider} / {llm_model}"

    # ---- 未显式指定 --max-tokens 时, 按供应商给默认输出预算 ----
    # deepseek 模型默认给 100000 预算(具体输出上限以所用模型官方说明为准);
    # 千问 qwen-plus 上限约 8000, 不能混用大预算
    if args.max_tokens is None:
        args.max_tokens = 100_000 if args.llm_provider == "deepseek" else 8_000

    # ---- 连接 Qdrant(一次) ----
    print(f"[连接] Qdrant({args.url}) / 集合 '{args.collection}' ...")
    client = QdrantClient(url=args.url, timeout=60)
    if not client.collection_exists(args.collection):
        print(f"[错误] 集合 '{args.collection}' 不存在, 请先运行: "
              f"python ingest_paper.py --recreate")
        raise SystemExit(1)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=args.collection,
        embedding=QwenFlashEmbeddings(model_name=args.embed_model),
    )

    llm = build_llm(
        provider=args.llm_provider,
        model=llm_model,
        base_url=llm_base_url,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        deepseek_key=deepseek_key,
        dashscope_key=dashscope_key,
    )

    # ---- 单次提问模式 ----
    if args.question:
        ask_once(vector_store, llm, llm_tag, args.question.strip(), args.top_k)
        return

    # ---- 交互模式: 连续提问 ----
    print("\n" + "=" * 60)
    print("交互测试模式已开启, 直接输入你的问题开始测试")
    print(f"对话模型: {llm_tag} | 检索切片数: top-{args.top_k}")
    print(f"输入 {EXIT_WORDS} 中的任意词退出")
    print("=" * 60)
    while True:
        try:
            question = input("\n>>> 你的问题: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[退出] 再见!")
            break
        if question.lower() in EXIT_WORDS:
            print("[退出] 再见!")
            break
        if not question:
            continue
        ask_once(vector_store, llm, llm_tag, question, args.top_k)


if __name__ == "__main__":
    main()
