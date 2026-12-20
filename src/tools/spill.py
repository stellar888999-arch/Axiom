"""P1 (2026-08-14, harness `spill-policy` 移植): 工具超长输出外置。

问题: `_tool_result_text` 4000 字符截断 — 超长工具输出 (file_tree 大目录 /
日志文件 / dataset 预览) LLM 永远读不到全文, 只能猜。

机制 (对齐 DSH spill):
  - 文本 UTF-8 字节 > max_inline → 全文写入 `<PROJECT_ROOT>/state_spills/`
    (不在 P0 敏感黑名单, agent 可用 file_read 读全文), 上下文只留
    head/tail 预览 + 定位符 (spillNotice);
  - 写盘失败 → **降级返回原文本** (spill 失败绝不能把成功工具调用变错误);
  - 文件名带时间戳+hash 防冲突; 幂等 (同内容复用同文件? 不做 — 保持简单)。
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# 超此字节数 → 外置 (16KB; 4000-16000 之间保持原截断, 折中省 token 与可读性)
MAX_INLINE_BYTES = 16_000
HEAD_CHARS = 2_000
TAIL_CHARS = 2_000


#   LLM 读大文件 → spill → 为拿全文 file_read spill 文件 → 全文又超限 → 再 spill
#   → 永拿不到全文。记录已外置文本的 digest — 再次遇到同内容 (读回 spill 文件)
#   → 直接返回全文不再外置, 循环打破。进程内集合 (daemon 重启丢失可接受)。
_KNOWN_SPILLS: set[str] = set()


def spill_root() -> Path:
    from src.paths import PROJECT_ROOT
    return PROJECT_ROOT / "state_spills"


def maybe_spill(text: str, max_inline: int = MAX_INLINE_BYTES,
                head_chars: int = HEAD_CHARS, tail_chars: int = TAIL_CHARS) -> str:
    """超长文本 → 外置文件 + 预览+定位符; 未超 → 原样; 失败 → 原样 (降级)。

    已外置过的内容 (digest 命中, 即 LLM 读回 spill 文件) → 直接返回全文,
    不再二次外置 — 防 read→spill→read 循环。
    """
    if not text:
        return text
    try:
        size = len(text.encode("utf-8"))
    except Exception:
        return text
    if size <= max_inline:
        return text
    digest = hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()
    if digest in _KNOWN_SPILLS:
        return text  # 读回 spill 文件 → 给全文, 不再外置
    try:
        root = spill_root()
        root.mkdir(parents=True, exist_ok=True)
        fname = f"spill_{time.strftime('%Y%m%d_%H%M%S')}_{digest[:8]}.txt"
        fpath = root / fname
        fpath.write_text(text, encoding="utf-8")
        _KNOWN_SPILLS.add(digest)
        preview = (text[:head_chars] + "\n...\n" + text[-tail_chars:]) \
            if len(text) > head_chars + tail_chars else text
        return (
            f"[工具输出外置: 全文 {size} 字节已存 {fpath} — "
            f"如需完整内容用 file_read 读取该路径]\n{preview}"
        )
    except Exception as exc:
        # 降级: 外置失败 → 保留原文 (绝不能把成功工具调用变错误)
        logger.warning("spill 写盘失败, 降级保留原文: %s", exc)
        return text
