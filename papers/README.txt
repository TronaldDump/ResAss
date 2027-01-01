论文文件夹 —— 把要入库的 PDF 直接丢进来
==========================================
本文件夹是"论文自动入库"的入口: 把你收集的 PDF 论文复制/移动进来,
运行下面任一命令, 脚本会自动完成 解析 -> 切片 -> Embedding -> 写入 Qdrant。

  python watch_papers.py             # 扫描一次: 处理新放入/有变化的论文
  python watch_papers.py --watch     # 常驻监听: 之后随时丢入 PDF 都自动入库
                                     # (Ctrl+C 停止)

要点:
* 只处理 *.pdf; 其他文件忽略。
* 支持子文件夹整理(如 2025/a.pdf), 来源按相对路径记录。
* 内容没变的论文不会重复入库(台账 papers_ledger.json 记录 SHA-256)。
* 从本文件夹删除/移走的论文, 再次运行会自动清理其向量(--no-prune 可关闭)。
* 修改切片参数或换 Embedding 模型后请运行:
    python watch_papers.py --recreate
* 入库后可随时提问:
    python ask_paper.py              # 交互式问答(检索范围覆盖本文件夹所有论文)
