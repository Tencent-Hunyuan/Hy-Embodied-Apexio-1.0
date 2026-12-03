# 系统架构，以及外部 agent 如何成为机器人的 Cognition-Sys2

[English](overview.md)

Apexio 用两个解耦的闭环驱动一台机器人：

- **常驻快环（≥ 15 Hz）** 驱动身体。**PerAction 核心**（`apexio-peraction serve core`）把相机画面、本体状态和 **Cognition-Sys1** 缓存的目标 token 变成动作块，并在第二阶段复用感知专家 KV cache 预测实际提交动作的物理后果。
- **按需慢环** 只在发生事情时才思考。**Event Trigger**（`apexio trigger`）拿这些预测与真实观测比对，同时跟踪子目标进度与导航到达；遇到偏离（接触、动作受阻、有人走进画面）、导航到位或子目标疑似完成时，唤醒 **Cognition-Sys2**（`apexio cognition-sys2`）决定下一步做什么。

两次唤醒之间不调用任何 Cognition-Sys2 模型，身体自己持续执行。

在 *Hy-Embodied-Apexio-1.0* 技术报告的分层具身架构中，高层推理（**Cognition-Sys2**）与场景目标接地（**Cognition-Sys1**）同属上层**按需认知层（On-Demand Cognition Tier）**并置于 **Trigger Router** 之后，下层为**常驻感知-行动核心（Always-On PerAction Core）**；报告术语与代码各部分的完整对照见 [peraction.md](peraction.md#in-the-technical-report)。

Cognition-Sys2 进程分成两层：

- **监督层**：任务状态，以及保护机器人的那些规则。它留在机器人侧，不可替换。
- **决策方**：每次唤醒给出一个决策。这一层可以替换。

外部的 agent 或 harness 可以当这个决策方。它通过一条 WebSocket，得到一个持续感知、持续行动的具身身体。

## 进程

![Apexio 的进程与连接](../images/architecture/1-processes.png)

| 进程 | 做什么 | 接口 |
|---|---|---|
| `apexio control` | 每个控制步应答机器人客户端；选出由哪条 lane 应答（policy；prepare，走到技能的起始 / 结束位姿；hold，停住）；执行命令；持有数据流 | [Robot Protocol v2](../protocols/robot.md)、[policy 协议](../protocols/policy.md) |
| `apexio-peraction serve core` | 每次请求返回一个动作块，附带进度、当前帧的视觉特征和对未来的预测（状态和视觉） | [policy 协议](../protocols/policy.md) |
| `apexio hub` | 把 control 的数据流镜像给其他所有进程，接收它们写入的事件和命令，并录制会话 | [stream 协议](../protocols/stream.md) |
| `apexio trigger` | 把预测和实际发生的情况配对；遇到偏离、疑似完成或场景变化时写一条 `review` 事件 | 数据流上的 `system.event` |
| `apexio cognition-sys2` | 把事件变成命令：每个决策至多一条，并且受监督规则约束 | 数据流上的 `control.command` / `control.report`；[Cognition-Sys2 网关](../protocols/cognition_sys2_gateway.md) |
| `apexio console` | 操作员的时间线，以及下指令、hold、急停 | 数据流 |

除 control 和策略服务器之间直连外，各进程只通过数据流交流，`tests/test_layering.py` 会检查这一点。所有进程由同一份 profile 配置（[profile.md](../reference/profile.md)）。

## 两个闭环

![快环与慢环](../images/architecture/2-two-loops.png)

快环从不等待慢环。命令从下一个控制步开始改变快环的行为，比如：

- 换一个技能：control 先在 prepare lane 上把机器人带到该技能的起始位姿。
- hold：停住。
- release：交还给策略。
- 走到结束位姿。

策略服务器没有及时应答时，control 用 hold 回复机器人。

## Cognition-Sys2：监督层 + 可替换的决策方

![Cognition-Sys2 的两层](../images/architecture/3-cognition-sys2.png)

`cognition_sys2.mode` 决定由谁决策：

- `oneshot`：默认。每次唤醒调用一次 `cognition_sys2.model`。
- `external`：由持有网关租约的外部 Cognition-Sys2 决策。
- `shadow`：oneshot 驱动机器人，外部 Cognition-Sys2 收到同样的唤醒，但它的决策只记进 `cognition_sys2.gateway.ledger_dir`，用来对比两者。

三种模式下的监督层完全一样：决策方只能在 profile 配好的技能和 7 种动作之间选择，机器人侧的规则对它的每个选择都生效。

## 外部 agent 作为 Cognition-Sys2

![外部 agent 作为具身身体的感知-行动循环](../images/architecture/4-embodied-loop.png)

对 agent 来说，gateway 就是一个可以通过它感知和行动的身体：

| 具身循环 | gateway 消息 | 内容 |
|---|---|---|
| 感知（推送） | `wake` | 唤醒它的事件（`context.event`：`user_input`，或 `review` 带 `facts.reason`：`surprise` / `progress` / `watch` / `arrived` / `stuck` / `follow_up` …）；任务、正在运行的技能、控制 lane、技能目录、最近的决策及其结果；`pictures`：每个相机的最新画面、trigger 挑出的关键帧、技能完成时的参考图 |
| 感知（主动拉取） | `observe`、`status` | 任意相机的最新画面；任务 / 技能 / 控制状态，随时可查 |
| 行动 | `decide` | 每次唤醒回一个决策：`set_goal`（开始或切换到目录里的技能）、`resume`、`hold`、`idle`、`complete`、`reply`、`continue`；`message` 会说给操作员听，`review_after_s` 要求过一会儿再看一次 |
| 接受指令 | `instruct` | 把 agent 的文字当成操作员的话送进去，它会作为一次 `user_input` 唤醒回来 |
| 反馈 | `decide` 的结果 | `applied`（附带经过监督规则后实际执行的决策）、`dropped`（它思考期间状态已经变了）、`failed`、`rejected`（需要重新决策） |

这个身体是持续运行的：

- 不管 agent 在不在思考，身体都在运行。只有在有事要决定时，或者 agent 自己要求过一会儿再看（`review_after_s`）时，才会唤醒它。
- 同一时刻最多只有一个打开的唤醒。唤醒所依据的状态一旦变化，这次唤醒会被取消（`wake_cancelled`）。
- 连接持有一份租约。agent 断开后：
  - 正在运行的技能继续执行（`on_lease_loss: continue`），也可以配置成 `hold`；
  - 不会开始新的技能；
  - 还没决策的唤醒会重新发给下一个连上来的客户端。

![Cognition-Sys2 网关时序](../images/architecture/5-gateway-sequence.png)

### 接入一个 agent

1. 在 hub 旁边运行 Cognition-Sys2，先用 shadow 模式：

   ```bash
   apexio cognition-sys2 --profile examples/robots/agibot_g2/profile.yaml cognition_sys2.mode=shadow \
       cognition_sys2.gateway.ledger_dir=/tmp/cognition_sys2_ledger
   ```

   没有机器人时，可以用 `python tools/run_mock_body.py --auto` 当身体来试 agent。它提供两个技能和一个策略桩，启动时发一条指令，每个子任务里制造一次疑似完成。
2. 让 agent 连接 `ws://ROBOT_SIDE_HOST:9300`。从别的机器连时用 SSH 隧道：`ssh -N -L 9300:127.0.0.1:9300 ROBOT_SIDE_HOST`。把 welcome 里的 `prompt` 作为 agent 的指令。如果机器人侧设置了 `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`，`hello` 里要带上它。
3. 在 `ledger.jsonl` 里对比 agent 和 oneshot 模型的决策，确认没问题后改用 `cognition_sys2.mode=external` 重启。从此由 agent 驱动。

一个最小的客户端。下面这段代码已经对 `tools/run_mock_body.py --auto` 实际跑通过一个完整任务，把 `decide` 换成你的 agent 即可：

```python
import json
import os

from websockets.sync.client import connect


def decide(context, pictures, refused=""):
    """Your agent: one decision for this wake (the welcome's ``prompt`` explains the fields)."""
    event = context["event"]
    if event["kind"] == "user_input" and not context["task"]:
        skill = next(iter(context["skills"]))
        return {"action": "set_goal", "skill": skill, "task": event["facts"].get("utterance", ""),
                "message": "starting " + skill, "review_after_s": 0}
    if event["facts"].get("reason") == "progress":
        return {"action": "complete", "skill": "", "task": "", "message": "done", "review_after_s": 0}
    return {"action": "continue", "skill": "", "task": "", "message": "", "review_after_s": 0}


conn = connect(os.environ.get("APEXIO_COGNITION_SYS2_GATEWAY_URL", "ws://127.0.0.1:9300"))
conn.send(json.dumps({"op": "hello", "version": 1, "client_id": "my-agent",
                      "token": os.environ.get("APEXIO_COGNITION_SYS2_GATEWAY_TOKEN", "")}))
welcome = json.loads(conn.recv())
assert welcome["op"] == "welcome", welcome  # welcome["prompt"]: the protocol, for your agent's instructions
pending, n = {}, 0


def answer(wake, decision):
    global n
    n += 1
    pending[n] = wake
    conn.send(json.dumps({"op": "decide", "id": n, "wake_id": wake["wake_id"], "decision": decision}))


for raw in conn:  # runs as long as the body does: one wake per event, nothing in between
    msg = json.loads(raw)
    if msg["op"] == "wake":
        answer(msg, decide(msg["context"], msg["pictures"]))
    elif msg["op"] == "reply":
        wake = pending.pop(msg["id"], None)
        if not msg["ok"] and msg["error"]["code"] in ("rejected", "invalid_decision"):  # the wake is still open
            answer(wake, decide(wake["context"], wake["pictures"], refused=msg["error"]["message"]))
        else:
            print(wake["context"]["event"]["kind"], "->", msg.get("result") or msg.get("error"), flush=True)
```

跑起来是这样的：

1. 操作员下指令，到达时是一次 `user_input` 唤醒，agent 回 `set_goal`。
2. 子任务做到看起来完成时，监督层先让机器人停稳，再发一次 `review`（`progress`）唤醒，agent 回 `complete`。
3. control 走到技能的结束位姿，然后清除目标。

在工具调用型的 harness 里，这三个请求就是 agent 的工具，名字在 welcome 的 prompt 里：

- `apexio_decide`：回答这次唤醒；
- `apexio_observe` 和 `apexio_status`：决策前再看一眼。

每次 `wake` 就是 agent 的新一轮对话。决策需要一些时间也没关系：身体会继续执行当前技能，状态已经变了的唤醒会被取消，不会迟到地执行。如果一直没有决策，`cognition_sys2.gateway.decision_timeout_s`（默认 60 秒）到期后关闭这次唤醒。

### 哪些事留给身体

agent 决定做什么，从不决定关节怎么动。它不能：

- 编造技能；
- 越过操作员：操作员的 hold 优先于 Cognition-Sys2；
- 在没有进行中的任务时启动子任务。

监督层负责：

- 问 agent 疑似完成之前，先让机器人停稳；
- 导航到位立即停下；
- 导航卡住时报告；
- 丢弃已被状态超越的决策；
- 某条命令迟迟没有回执时暂停任务。

完整的消息参考见 [cognition_sys2_gateway.md](../protocols/cognition_sys2_gateway.md)。决策的语义（事件、动作、完成的证据）就是 welcome 里带的那份 prompt。

## 图的源文件

图在 `docs/images/architecture/`：

- 1、3、4 是手绘的 SVG，可以直接编辑；
- 2、5 是 Mermaid（`.mmd`）。

PNG 由它们渲染而来：Mermaid 用 `mmdc -i X.mmd -o X.png -s 2 -b white -t default`，SVG 用
`rsvg-convert -z 2 -b white -o X.png X.svg`（机器上要装有 Noto Sans CJK SC 这类中文字体）。[英文页](overview.md)里的同一组图是直接写在文档里的
Mermaid：改其中一张图时，这里的源文件也要一起改，并重新渲染 PNG。
