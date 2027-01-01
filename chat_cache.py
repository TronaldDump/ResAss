# -*- coding: utf-8 -*-
"""
chat_cache.py —— 回答精确缓存(M2)
================================================================
原则: 同库 + 同问题 + 同切片 + 同模型参数 -> 直接回放, 跳过 LLM 生成。

  cache_key = sha256({ver, 规范化问句, hits[(source,page,page_end)] 按检索序,
                      sig{模型/参数/集合}, SYSTEM 提示词摘要})
  fp(库指纹) = sha256({台账 files{rel: sha256#chunks}, 集合点数, 嵌入模型, 集合名})

存储: SQLite 单表(stdlib sqlite3, 零新依赖), 默认 cache/answer_cache.db。
失效: 每次探测都现算指纹; 记录里的 fp 与当前 fp 不符 = miss(重问自然重写)。
      换提示词/模型/参数 -> 键变, 同样自动 miss。
裁剪: 超过 DEFAULT_CAP 条自动删最旧(ts 文本可排序)。

本模块纯数据层, 不依赖 chat_paper.py / ask_paper.py, 可独立测试。
"""

import hashlib
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

CACHE_KEY_VERSION = "m2.1"       # 键算法版本: 改动键组成时 +1, 旧缓存自动失效
DEFAULT_CAP = 2000               # 表容量上限(条), 超出删最旧
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "cache" / "answer_cache.db"

# 规范化时剥掉的句末语气词/标点("轻规整": 只消伪不同, 不改变语义)
_TRAIL_STRIP = "吗呢么吧啊呀哦？?！!。.…~"


def sha256_text(text: str) -> str:
    """字符串摘要(如 SYSTEM 提示词内容 -> 提示词一改缓存键自动失效)。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_question(q: str) -> str:
    """问句轻规整: 全半角统一 -> 折叠空白/英文小写 -> 去句末语气词与标点。"""
    s = unicodedata.normalize("NFKC", q or "")
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = s.rstrip(_TRAIL_STRIP).strip()
    return s or (q or "").strip()


def load_ledger(path) -> dict:
    """读 papers_ledger.json(台账); 缺失/损坏返回 {}。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def compute_fingerprint(ledger: dict, count, embed_model: str,
                        collection: str) -> str:
    """库指纹: 内容变(增删改论文/切片参数变化) -> 指纹必变。

    files 部分取 台账里每篇的 (rel -> sha256#切片数): 文件内容变=sha 变;
    切片参数变(重新分块入库)=切片数通常变。再叠加集合点数/嵌入模型/集合名。
    """
    files = ledger.get("files") if isinstance(ledger, dict) else None
    file_map = {}
    if isinstance(files, dict):
        for rel in sorted(files):
            entry = files[rel]
            if not isinstance(entry, dict):
                continue
            digest = str(entry.get("sha256", ""))
            nchunks = entry.get("chunks")
            file_map[rel] = f"{digest}#{nchunks}" if nchunks is not None else digest
    payload = {
        "files": file_map,
        "count": count,
        "embed": embed_model,
        "col": collection,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def make_cache_key(standalone_q: str, hits: list, sig: dict,
                   sys_digest: str) -> str:
    """回答缓存键。

    hits: 检索结果的有序元信息列表(取 source/page/page_end 三元组参与键,
          它决定了喂给模型的切片集合); sig: 模型/参数/集合签名(字符串值)。
    """
    hit_sig = [
        [str(h.get("src", "")), str(h.get("page", "")),
         str(h.get("page_end") or "")]
        for h in (hits or [])
    ]
    params = {k: str(v) for k, v in sorted((sig or {}).items())}
    payload = {
        "v": CACHE_KEY_VERSION,
        "sq": normalize_question(standalone_q),
        "hits": hit_sig,
        "sig": params,
        "sys": (sys_digest or "")[:16],
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ===================== SQLite 存取 =====================

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_cache(
  cache_key         TEXT PRIMARY KEY,
  fp                TEXT NOT NULL,
  params            TEXT,               -- sig 的 json(展示用)
  question          TEXT,               -- 问题原文(展示)
  standalone_q      TEXT,               -- 独立化问句
  hits              TEXT,               -- json: 命中切片有序元信息
  answer            TEXT,               -- 缓存的完整回答
  refs              TEXT,               -- json: [{source,intext,apa}]
  tokens_completion INTEGER DEFAULT 0,  -- 生成时 completion 用量(估算省费)
  ts                TEXT NOT NULL,      -- "%Y-%m-%d %H:%M:%S"(可排序)
  hit_count         INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_cache_fp ON answer_cache(fp);
"""


def _connect(db) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db), timeout=10)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
    except sqlite3.Error:
        pass
    return conn


def ensure_db(db=DEFAULT_DB_PATH) -> None:
    """建目录 + 建表(幂等)。"""
    Path(db).parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(db)
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def lookup(db, cache_key: str, fp: str):
    """按键+指纹查缓存; 命中时自增 hit_count 并返回记录 dict, 否则 None。"""
    ensure_db(db)
    conn = _connect(db)
    try:
        row = conn.execute(
            "SELECT cache_key, fp, question, standalone_q, hits, answer, "
            "       refs, tokens_completion, ts, hit_count "
            "FROM answer_cache WHERE cache_key=? AND fp=?",
            (cache_key, fp),
        ).fetchone()
        if row is None:
            return None
        conn.execute(
            "UPDATE answer_cache SET hit_count=hit_count+1 "
            "WHERE cache_key=? AND fp=?",
            (cache_key, fp),
        )
        conn.commit()
        new_count = conn.execute(
            "SELECT hit_count FROM answer_cache WHERE cache_key=? AND fp=?",
            (cache_key, fp),
        ).fetchone()[0]
        cols = ["cache_key", "fp", "question", "standalone_q", "hits",
                "answer", "refs", "tokens_completion", "ts", "hit_count"]
        rec = dict(zip(cols, row))
        rec["tokens_completion"] = rec["tokens_completion"] or 0
        rec["hit_count"] = new_count     # 返回自增后的值
        return rec
    finally:
        conn.close()


def store(db, *, cache_key: str, fp: str, params: dict, question: str,
          standalone_q: str, hits: list, answer: str, refs: list,
          tokens_completion: int = 0, ts: str, cap: int = DEFAULT_CAP) -> None:
    """写入/覆盖一条缓存(键含模型参数, 覆盖只发生在同参重生成)。"""
    ensure_db(db)
    conn = _connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO answer_cache"
            "(cache_key, fp, params, question, standalone_q, hits, answer, "
            " refs, tokens_completion, ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                cache_key, fp,
                json.dumps(params, ensure_ascii=False, sort_keys=True),
                question, standalone_q,
                json.dumps(hits, ensure_ascii=False),
                answer,
                json.dumps(refs, ensure_ascii=False),
                int(tokens_completion or 0), ts,
            ),
        )
        conn.commit()
        if cap and cap > 0:
            prune(db, cap=cap, conn=conn)
            conn.commit()   # prune 与 store 同一事务连接, 需再次提交
    finally:
        conn.close()


def prune(db, cap: int = DEFAULT_CAP, conn: sqlite3.Connection = None) -> int:
    """删到 cap 条以内(按 ts 从新到旧保留)。返回删除条数。"""
    own = conn is None
    if own:
        ensure_db(db)
        conn = _connect(db)
    try:
        cur = conn.execute(
            "DELETE FROM answer_cache WHERE cache_key IN ("
            "  SELECT cache_key FROM answer_cache"
            "  ORDER BY ts DESC LIMIT -1 OFFSET ?)", (cap,))
        if own:
            conn.commit()
        return cur.rowcount
    finally:
        if own:
            conn.close()


def stats(db=DEFAULT_DB_PATH) -> dict:
    """聚合统计: 条目/累计命中/累计记录生成量/指纹数/最近缓存时间。"""
    ensure_db(db)
    conn = _connect(db)
    try:
        row = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(hit_count),0),"
            "       COALESCE(SUM(tokens_completion),0),"
            "       COUNT(DISTINCT fp), COALESCE(MAX(ts),'') "
            "FROM answer_cache").fetchone()
    finally:
        conn.close()
    return {"rows": row[0], "hits": row[1], "tokens": row[2],
            "fps": row[3], "newest": row[4]}


def clear(db=DEFAULT_DB_PATH) -> int:
    """清空缓存表, 返回删除条数。"""
    ensure_db(db)
    conn = _connect(db)
    try:
        cur = conn.execute("DELETE FROM answer_cache")
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()
