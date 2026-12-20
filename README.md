# Axiom

**An event-driven multi-agent runtime for autonomous workflows**

Axiom 把一条用户请求拆成可以独立记录、调度和恢复的任务。每个智能体组由管理者安排执行顺序，组内成员通过事件总线传递消息和结果。模型适配器负责请求与用量统计，任务状态保存在本地。

本仓库发布 Python 运行时及其测试。基于这一版本开展的架构选择研究、实验数据与复算步骤见 [Axiom Cost-Aware Agent Routing](https://github.com/stellar888999-arch/Axiom-Cost-Aware-Agent-Routing/tree/v1.0.0)。

## 快速验证

使用 Python 3.12 和 Git。在克隆的仓库根目录新建并激活虚拟环境，运行以下命令。冒烟测试使用临时目录和模拟工作进程，无需配置模型密钥。

```bash
git clone --branch v1.0.0 https://github.com/stellar888999-arch/Axiom.git
cd Axiom
python -m pip install -r requirements.txt
python -m pytest -q tests/test_smoke.py tests/test_event_bus.py tests/test_group_bus.py
```

[冒烟测试](tests/test_smoke.py) 展示如何用本地任务、记忆管理器和模拟执行器完成一次调用。[事件总线测试](tests/test_event_bus.py) 展示消息发布、消费与持久化。使用完整工具测试时，可选安装 Matplotlib、NumPy、PyMuPDF 和 python-docx。

## 一条消息如何执行

```mermaid
flowchart LR
    U[Local client] --> I[Interaction layer]
    I --> S[(SQLite event bus)]
    S --> G[Group bus]
    G --> A[Agent loop]
    A --> M[Model adapter]
    A --> T[Tools and workers]
    M --> A
    T --> A
    A --> S
```

| 组件 | 责任 | 实现 |
| --- | --- | --- |
| 消息入口 | 接受本地请求并转换为交互事件 | [interaction](src/interaction/) · [server](src/server/) |
| 事件投递 | 按订阅游标消费事件，为各组组织消息 | [sqlite_bus.py](src/events/sqlite_bus.py) · [group_bus.py](src/events/group_bus.py) |
| 智能体运行 | 维护会话、调用工具、调度角色 | [loop.py](src/agent/loop.py) · [runtime.py](src/agent/runtime.py) |
| 计划与执行 | 将计划交给执行器并记录任务状态 | [planner.py](src/agent/planner.py) · [worker](src/worker/) |
| 模型与计量 | 适配两类接口，记录输入、缓存与输出用量 | [deepseek](src/deepseek/) · [model_adapter](src/model_adapter/) |
| 持久状态 | 管理分层记忆及写入协调 | [memory_manager.py](src/memory/memory_manager.py) · [events](src/events/) |

## 本地运行

检查 [providers.yaml](config/providers.yaml) 和 [权限配置](config/permissions.yaml)。选择需要的模型服务，在环境中配置相应凭据。部分工具依赖额外的软件或本地命令。真实模型调用可能计费。

在隔离的测试工作区中分别启动两个进程。

```bash
python -m src.server.api_server --host 127.0.0.1 --port 8765
```

```bash
python -m src.daemon
```

本地健康检查使用 `http://127.0.0.1:8765/health`。服务包含终端与文件操作能力，限可信的本地环境使用。运行目录中的状态、记忆、日志和密钥应留在本机。

## 版本范围

v1.0.0 对应路由实验使用的 Python 运行时，包含计划、模型调用、计量、工具、事件和服务端模块。桌面客户端、私人知识库、历史运行记录与个人配置不在发布范围内。运行时内的 [cost_router.py](src/agent/cost_router.py) 负责已有的模型分档策略。课程研究单独实现了根据任务规划比较四种协作架构的路由器。

源代码采用 [MIT 许可证](LICENSE)。引用信息见 [CITATION.cff](CITATION.cff)。
