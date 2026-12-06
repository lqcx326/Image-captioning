"""成员 B 的 beam search 兼容入口（实现在 features/beam_search.py）。

C 的 generate.py 会从当前目录直接 `from beam_search import beam_search_decode`，
这里只做转发，真正的实现仍归 B 维护。
"""

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from features.beam_search import beam_search_decode  # noqa: E402

__all__ = ["beam_search_decode"]
