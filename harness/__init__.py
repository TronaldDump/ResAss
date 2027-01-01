# -*- coding: utf-8 -*-
"""harness —— 把"能跑的 demo"往"能用一整天的工作台"推的那一层。

第一个模块是 ``harness.context``(多轮上下文压缩), 设计说明见 harness/README.md。
本包只放纯逻辑: 不联网、不碰数据库, 全部可离线单测。
"""

from __future__ import annotations

__all__ = ["context", "compress", "registry", "approval"]
