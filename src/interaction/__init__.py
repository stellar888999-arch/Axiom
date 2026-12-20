"""Interaction Layer (L4) — 统一消息协议 + Tool 执行 + Event 标准化 + API Tool-Call Loop 驱动。


替代 OpenCode 原生对话层: 所有输入 (Human / Agent / System / Tool) → StandardEvent → System Bus。


  protocol.py   # StandardEvent 定义 + EventType 枚举 + 两层映射
  executor.py   # Tool 执行: 权限检查 + 路由(协作/本地/外部) + 超时
  frontend.py   # 方案A: 往前端推送 Event Stream 的适配器
  loop.py       # API Tool-Call Loop 驱动: 调 API → 解析 tool_calls → executor → 回传 → 继续
"""
