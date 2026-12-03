# 扩展 Apexio

[English](extend.md)

把 Apexio 接到别的东西上的 agent 指引：别的工具或 benchmark（G）、别的策略（H）、别的推理模型（I）、插件和唤醒规则（J）。
先读 [AGENT_README](README_zh.md)：它的操作规则和停顿点在这里同样成立；每条路线先问什么，见它的
[选指引](README_zh.md#选指引)表。

这里每条路线都分三个阶段，每个阶段以一份用户确认过的[阶段报告](README_zh.md#阶段和阶段报告)结束：**方案**（那张表
里写的"先问"，以及路线的各项输入；停在 **STOP (plan)**）、**搭建**（路线的各步，遇到的停顿点照停）、**检查**（路线必测项的
每一项，附实测值）。

## G. 把 PerAction 包装进别的工具

**分层**：robot client 是工具自己的环境循环，它调用一个策略对象；适配就是这个对象，讲 policy 协议。模
板：`examples/benchmarks/robotwin/xpolicylab/ApexioPerAction/model.py`（约 150 行）。它只用公开接口，所以 apexio 里什么都不用改。这
个适配器：

1. 以子进程启动 `python -m apexio_peraction.cli serve core --checkpoint-dir ... --host 127.0.0.1 --port <free>`，子进程随父进程退出
   （`PR_SET_PDEATHSIG`），并反复尝试连接直到端口绑定；
2. 把握手结果与工具里的机器人比对（维度和相机键），不一致就明确报错；
3. 每个 episode 发一次 `reset`；每一步发一个 `obs`，内容是缩放到 `image_size` 的工具图像、原始指令文本、按 embodiment
   顺序拼接的状态；
4. 把返回的每个动作拆回工具的动作格式。

checkpoint 必须在该工具的机器人和动作空间上训练过（[路线 D](post_train_zh.md#d-在新机器人上后训练)）：RoboTwin 的 checkpoint 只
适配 aloha-agilex 的 14 维绝对关节。并行环境需要各起一个服务端。非 Python 工具直接讲这个协议：msgpack 帧，数组编码为
`{"__nd__": true, "d", "s", "b"}` （`apexio/wire/array_codec.py`）。

**完成标准**：工具自带的接线检查或 debug 模式通过，然后完整跑通一个短 episode。

### Review

易错点：

* 工具的观测键映射到了错误的相机，或图像是 BGR。
* 拼接 state、拆分 action 的顺序与 embodiment 的字段顺序不同。
* 工具的夹爪约定或动作类型（绝对量还是增量、关节还是末端）与训练数据不同。
* 工具在 episode 边界从不调用适配器的 `reset`。
* 握手不匹配只打了日志，没有报错。
* 工具被杀掉后，服务端变成孤儿进程留在 GPU 上。
* 多个环境共用一个服务端。

必测项：

- [ ] 握手与工具里的机器人不匹配时适配器会报错（故意用错的 checkpoint 试一次）。
- [ ] 把发出去的一帧存下来看：相机对、是 RGB。
- [ ] 每个 episode 的第一个动作接近当前状态（见[路线 E](deploy_zh.md#e-只用-peraction-驱动机器人)）。
- [ ] episode 进行中 `kill -9` 工具进程：`nvidia-smi` 里不再有 `apexio-peraction serve core`。
- [ ] 每个 episode 只发一次 `reset`（在日志里数一下）。
- [ ] 重规划步数和去噪步数与要对比的那组成绩的协议一致。
- [ ] 实时运行的工具（真机、异步模拟器）要做[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)第 3、4 节的时序检查；会为策
  略暂停的模拟器不需要。

## H. 在 Apexio 后面换一个策略

准绳：[docs/guides/extending.md](../guides/extending.md#another-world-model) 和
[docs/protocols/policy.md](../protocols/policy.md)。写一个 WebSocket 服务端：对 `ping` 回
`{"type": "pong", **handshake_payload(capabilities=[], action_dim=..., state_dim=..., gripper_dims=...)}`，对 `reset` 回
`{"type": "reset_ack"}`，对 `obs` 回 `{"type": "action", "actions": count x action_dim}`。
`tests/apexio/conftest.py` 里的 `fake_policy_server` 是一个约 40 行、能跑的例子。把 `control.policy.url` 指向它。

`capabilities: []` 时 trigger 没有预测可比，cognition_sys2 只会按时钟唤醒：设置 `cognition_sys2.period_s`。服务端每多声明一项
能力（`progress`、`predicted_state`、`vision_realized` 搭配 `vision_intent` 或 `vision_prediction`），就打开对应的 trigger 信号
（对照表在 policy 协议文档里）。

**完成标准**：control 启动、日志里有 `meta.policy_capabilities`，机器人客户端能收到 chunk。

### Review

易错点：

* 回复的动作数不是恰好 `control.policy.actions_per_chunk`（15）个，或每个不是 `model_action_dim` 个有限值：control 会报错。
* 夹爪不在模型单位里。control 发来的 state 和期望收到的动作里，夹爪都是 0 张开 .. 1 闭合，机器人单位由 control 自己换算。
* 读 state 时用了与 `control.layout.state_fields` 不同的顺序。
* 假定图像是固定尺寸：握手里没给 `image_size` 时，图像按机器人发来的原尺寸到达。
* 声明了回复里并不携带的能力。
* 忽略 `reset`。目标变化时 control 会发它。
* 第一个连接还在时又接受了第二个连接，而协议规定应回复 `busy`。

必测项：

- [ ] 照 `tests/apexio/test_control_cli.py` 的方式跑：服务端、control 和一个全零客户端；客户端能拿到 chunk，
  `apexio inspect --url ... tail policy.output` 能看到它们。
- [ ] 握手的 `layout`（以及可选的 `state_fields` / `action_fields` / `cameras`）通过 control 的检查。
- [ ] 每个声明的能力都出现在回复的 `aux` 里。
- [ ] 在机器人的控制频率下，推理延迟放得进一个控制周期。

## I. 更换推理模型

只用 profile 覆盖项（[docs/reference/profile.md](../reference/profile.md#cognition_sys2)）：
`cognition_sys2.model=... cognition_sys2.base_url=http://HOST:PORT/v1 cognition_sys2.api_key_env=MY_KEY_VAR`
（任何 OpenAI 兼容 API，或自部署的 vLLM；不支持 reasoning_effort 的模型设 `cognition_sys2.reasoning_effort=""`）。gate 模型用
`trigger.gate.enabled=true trigger.gate.base_url=... trigger.gate.model=...`。G2 profile 的注释里列了备选模型。
`APEXIO_CALL_RECORD_DIR=DIR` 会记录每次调用（请求、输出、延迟），方便对比模型。

要改由外部 agent 来决策（[docs/protocols/cognition_sys2_gateway.md](../protocols/cognition_sys2_gateway.md)）：在机器人侧
机器上运行 `apexio cognition-sys2`，先用 `cognition_sys2.mode=shadow`（oneshot 模型驱动机器人，agent 的决策只记录；
`cognition_sys2.gateway.ledger_dir` 同时保留两者），确认后再改成 `mode=external`。切到 `external` 是一个 **STOP (first motion)**：
从这以后由 agent 决定机器人跑哪个技能。把 shadow 那段的对比（每个唤醒都有决策、哪里和 oneshot 模型的不同以及为什么）给用户
看，再问；真机上 `external` 下的第一个任务要有人守着急停看着。如需 gateway token，放在 `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN`。没有机器人时，
可以用 `tools/run_mock_body.py --auto` 当作身体来试用 agent；给多模态模型一张场景图
（`--image examples/robots/agibot_g2/skills/navigate_to_sink.jpg`），否则它看到的是一张灰图，会对每个唤醒都 hold。这个演示身体
只跑 `external`，没有 hub 和 console：下面 shadow、console 和租约丢失那几项检查需要路线 F 的闭环，接着机器人、
[录制的身体](deploy_zh.md#不接机器人录制的身体)，或者一个打桩策略（`tests/apexio/conftest.py` 的
`fake_policy_server`）加一个发送场景图的客户端。

用 DeepSeek Harness 的会话当外部 Cognition-Sys2：[integrations/dsh](../../integrations/dsh/README_zh.md)，一个把会话绑到 gateway 的 DSH
插件（安装、会话、模型路由、token 和隧道都在它的 README 里）。别的 harness 照
[docs/architecture/overview_zh.md](../architecture/overview_zh.md) 里的最小客户端来接：welcome 里的 `prompt` 当作它的指令，每个唤醒是新的一轮，
`apexio_decide` / `apexio_observe` / `apexio_status` 是它的工具。

### Review

易错点：

* 把密钥写进了 profile，或运行该组件的进程里没设 `api_key_env` 指定的环境变量。
* 用了纯文本模型：trigger 发出的事件带关键帧，cognition_sys2 和 gate 都必须是多模态模型。
* 给不支持 `reasoning_effort` 的模型设了它。
* 模型比 `timeout_s`（30 秒；gate 的 `gate.timeout_s` 是 5 秒）还慢：gate 超时算作 `unsure`，所有事件都会放行。
* `mode=external` 时 cognition_sys2 没和 hub 跑在同一台机器上：每次唤醒都要跨网拉全部相机帧。应该让它跑在 hub
  旁边，只把 gateway 端口隧道出去。
* gateway 绑定到非 loopback 地址：任何连得上的人都能驱动机器人的子任务（设了 `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN` 才校验）。`gateway.host` 保持
  loopback，用 `ssh -L`。
* agent 的模型不收图像，或者 harness 到它的路由没把图像传过去：唤醒里的画面变成文字占位，agent 在盲决策。
* `gateway.port` 被别的进程占着（别人跑的 Cognition-Sys2 网关或 bridge）：换一个空闲端口，不要停掉别人的进程。
* `decision_timeout_s` 小于 agent 最慢的一轮（harness 带一次工具调用的一轮实测 5 到 11 秒）：每个唤醒都会超时。

必测项：

- [ ] 设了 `APEXIO_CALL_RECORD_DIR` 后，一次唤醒在日志里产生一行解析成功的决策，且没有错误。
- [ ] 从 console 发一条指令（`task_mode: event`；在它的页面上发，或在它的 `/ws` 上发 `{"op": "input", "text": ...}`），产生
  一个 `cognition_sys2.task` 和一条 `command`，control 对它回了 `report`。
- [ ] 日志里每次调用的延迟远低于 `timeout_s`。
- [ ] 外部 Cognition-Sys2：在 `shadow` 模式下跑一段，`ledger.jsonl` 里几乎每个 `wake` 都有对应的 `decision` 行；切到 `external`
  之前，先把它的动作和 `oneshot` 行对比一遍。
- [ ] 外部 Cognition-Sys2：任务进行中关掉 agent，机器人继续执行当前子任务（`on_lease_loss: continue`）或停住（`hold`），
  并且在 `decision_timeout_s` 之后 console 显示 `Decision failed: DecisionTimeoutError`。
- [ ] 外部 Cognition-Sys2：唤醒里的画面以图像形式到达 agent（它的会话或日志里能看到），并且一个被网关拒绝的决策回 `rejected`，在同一个
  唤醒上改正（真实模型很少编造技能；没有任务时发 `idle` 也会被拒；`integrations/dsh` 的 `test/e2e.mjs` 会发一个不存在的技能）。

## J. 加插件或唤醒规则

准绳：[docs/guides/extending.md](../guides/extending.md#plugins-and-devices)。插件是挂在 hub 上的独立进程
（`apexio.stream.transport.RemoteStream`；见 `examples/plugins/alert.py`），也可以是任何 WebSocket 设备
（`examples/plugins/esp32_door/`）。原始数据写到 `ext.<plugin>.*`；要唤醒 cognition_sys2，写一个 `payload.source` 为插件名的
`event`。hub 配了 `hub.tokens` 时，插件要先带其中一个 token 订阅才会被服务（不发命令的插件用一个 issuer 列表为空的 token）。
要发 `command` 的插件，需要在 `apexio/control/authority.yaml` 的副本里加自己的 issuer（优先级低于 `operator` 和
`cognition_sys2`），并配一个列出该 issuer 的 hub token。新的唤醒规则走同一条路：订阅 `policy.*`、`obs.state` 或 `ext.*`，做判
断，写 `event`。

插件需要一个在跑的 hub：路线 F 的那个（[部署，路线 F](deploy_zh.md#f-把机器人接入完整的-apexio-闭环)），接着机器人，或者接着
一个[录制的身体](deploy_zh.md#不接机器人录制的身体)。

* **挂在 hub 上的进程**：`python examples/plugins/alert.py --stream ws://HUB:9100`（hub 的端口；配了 `hub.tokens` 时，它的
  token 放在 `APEXIO_STREAM_TOKEN`）。在连得到 hub 的地方运行，像其他组件一样核实它的监听端口（它不开任何端口），只停自己
  起的进程。
* **设备**（`examples/plugins/esp32_door/`）：烧录用设备自己的工具链（Arduino IDE 或 `arduino-cli`、板卡包、程序里写到的库），
  也要用户动手（干簧管、用 USB 接上板子）。它的 Wi-Fi 密码和 hub token 编译进固件：由用户填进自己那份副本，绝不进仓库。设备
  经局域网连 hub，所以 hub 要监听非 loopback 地址：这是一个 **STOP (destructive)**，要写明地址，并且先配好 `hub.tokens`。
* **会发命令的插件**：被允许发 `set_goal` 或 `release` 的 issuer 会让机器人动起来。它的第一条命令在 **STOP (publish)** 之后，
  它启动的第一个目标在 **STOP (first motion)** 之后，和策略一样。

### Review

易错点：

* 插件只需要稀疏通道，却订阅了 `*` 或 `obs.image.*`：hub 每一帧都要为它多干活。
* `event` 没有 `payload.source`，或者名字不是插件名。
* 不知道机器人 step 的设备编了一个 step，而不是写 `step: -1`。
* 发命令的插件被赋予了不低于 `operator` 或 `cognition_sys2` 的 issuer 优先级。
* 把 issuer 列表为空的 token 当成无害：拿到它的人能读所有通道，也能写 `event`（cognition_sys2 会据此行动）和 `ext.*`。

必测项（各项只对适用的插件做：写入那项对会写的插件，token 那项对配了 `hub.tokens` 的 hub，命令那项对会发命令的插件；
`alert.py` 只读：hub 没配 token 时，它做最后两项）：

- [ ] `apexio inspect --url ws://HUB:9100 tail event -f`（以及 `tail ext.<plugin>.<x> -f`）能看到插件写入的内容。
- [ ] 不带 token 时 hub 回 `unauthorized`；用没列出插件 issuer 的 token 发命令得到 `not permitted`；用插件的 token 得到 `ok`。
- [ ] 杀掉插件，control 的 timeline 不受影响。
- [ ] 插件完成一次它该做的事：告警转发器在 console 发出急停时、在某个组件被故意停掉时各打印一行；门磁开门时写出
      `ext.door.state` 和一个唤醒 cognition_sys2 的 `event`。

