# Apexio Agent 指引（中文）

[English](README.md)

写给替 Apexio 用户干活的编程 Agent。用户通常只说一句话（"帮我部署到我的机器人上"、"用我的数据后训练一个模型"），这是
目标，还不是方案，也不算对任何停顿点的回答。先完整读完本页：[操作规则](#操作规则)对每类任务都成立，处在停顿点后面的步骤都在
发生的地方标了 **STOP (名字)**。然后按目标打开对应的那一份指引（[选指引](#选指引)），运行其中任何命令之前先把它读完，再按它的
阶段一个一个地做，每个阶段以一份用户确认过的[阶段报告](#阶段和阶段报告)结束。其他文件只在这份指引链接到时才读。每一步都指向作为
准绳的文件；指引与那份文件不一致时，以那份文件为准。

## 操作规则

### 事实你来查，决定由用户做

能自己查到的先查：用户给的路径、`nvidia-smi`、`ros2 topic list`、数据集的 `meta/info.json`、run 目录的 `config.yaml`。
然后请用户确认你查到的东西（"这个 checkpoint 驱动 7 个关节加一个夹爪，相机是 `head` 和 `wrist`，是这台机器人吗？"），而不是
让用户提供；新用户未必懂术语，但认得出答案。只问你查不到的：私有的东西在哪（权重、数据、现成的客户端）；物理事实（哪个相机
装在哪、夹爪往哪边是闭合、网络上哪台机器人是他的、急停在哪）；问名字，不问参数（问相机型号，不问内参：内参自己从设备、它的
SDK 或数据手册里找，并说明哪些是标称值）。运行中的部署会自己说明自己：在 `apexio-peraction serve core` 的端口上
`curl http://HOST:PORT/info`，能拿到正在 serve 的 checkpoint、embodiment 的约定，以及训练数据的指令、范围和首帧
（[Server info](../protocols/policy.md#server-info)）；control 的 `health_port` 上也有 `/info`。向用户要服务端的文件之前，
先读这些。

下面这些是用户的决定，不管数据让答案看起来多显然：

* 模型用什么训练：哪些信号做 state 和 action，用哪些相机，哪些 episode 和任务；
* 每个字段怎么解读：单位、夹爪方向、坐标系、pose100 槽位，以及由此写出的每一份字段映射；
* 客户端在动作发给机器人之前对它做什么：每个夹爪的逻辑，按任务演示里的抓取方式设计（[夹爪逻辑](deploy_zh.md#夹爪逻辑)），
  补偿控制器跟踪延迟的超前，限位；
* 一次运行发送哪条指令，从什么场景开始；
* 花什么成本：转换整个数据集、debug 之后的正式训练、全量评测；
* 机器人动不动、什么时候动、谁守着急停；
* 覆盖或删除用户的数据、配置或 checkpoint，以及把端口暴露到 loopback 以外。

每一项都由你给出建议答案，附上证据和推荐项，然后问。显然的决定确认一下只花一条消息；决定错了，赔进去的是一次训练或一次上机。
自己替用户做了这些决定的 agent，出过这样的事：把原始数据里的每一路信号都拿去训练；用一条没人确认过的指令、一条没人看过的
预测路径驱动机器人，直到它跑歪撞上急停。

### 停顿点

到了停顿点，你摆出证据、提问，然后等回答；它拦住的命令只能在回答之后运行。每条路线只会遇到它需要的那几个：

* **plan**（方案）拦住"查看"和下面各停顿点的取证之外的一切。展示路线链（比如先 D 再 E）、各项输入及其取值、你要写什么和
  跑什么、用户要做什么（守着急停、把权重拷过来），以及这条路线的停顿点。
* **fields**（选字段，后训练）拦住转换超过一两个样本 episode，以及写 embodiment。展示源数据里的每一路信号（每个 HDF5
  dataset、bag 话题、parquet 列、视频键）的形状、频率、范围，以及建议的角色——state、action、相机或丢弃——并附理由；任务和
  episode 也一样。"数据里有的全用上"不是默认值（[后训练](post_train_zh.md#用用户的数据后训练)第 3 步）。
* **mapping**（字段映射）拦住写任何字段映射：embodiment yaml 及其 `pretrain_slots`、转换器的字段表、客户端配置、
  `control.layout`、适配器里的字段顺序。每个字段一行，写明维度、单位、来源（以及 pose100 槽位），旁边放上数据里的范围，
  并问数据回答不了的事。客户端配置还规定了它对动作做什么：每个夹爪都要把数据里按任务列出的抓取（`tools/inspect_server.py
  HOST:PORT --grippers`）和建议的逻辑放在一起，写明每个数值依据的是哪个数。
* **task**（指令，部署）拦住把指令写进客户端配置或请求。展示训练指令、各自的 episode 数和一帧首帧（服务端的 `/info`：
  `data.instructions`、`data.frames`；或数据集的 `meta/tasks.parquet`）；把选中的那条用 `repr` 写回给用户。
* **long run**（长时间运行）拦住转换整个数据集、不带 `training.debug=true` 的训练、全量评测。展示样本或 debug 运行的检查
  结果、时间 / 磁盘 / GPU 的估算，以及预算（epoch、`save_steps`、`keep_last_k_checkpoints`）。
* **publish**（发布指令）拦住第一条会到达机器人执行器的命令（`--hold`、`dry_run: false`、会真正下发的 `apply`、插件的第一条命令），以及切换到
  parallel。展示[机器人动之前](deploy_zh.md#机器人动之前)里排在它前面的阶段都已通过及其证据；问谁守着急停。
* **first motion**（第一次动）拦住策略第一次驱动机器人、每条新指令的第一次运行，以及切到外部 Cognition-Sys2
  （`cognition_sys2.mode=external`，[路线 I](extend_zh.md#i-更换推理模型)）。展示指令的 `repr` 与数据集原文并排、
  实时头部画面与一段演示的首帧并排、画在实时画面上的预测路径，以及第 4 阶段的数字
  （[这个停顿点本身](deploy_zh.md#5-第一次动)）。
* **destructive**（破坏性操作）拦住覆盖或删除用户的数据、配置或 checkpoint，把端口绑定到非 loopback 地址，以及杀掉不是你
  启动的进程。展示具体会改变什么。

### 阶段和阶段报告

每份指引在开头列出它的阶段：每个阶段做什么、它的报告必须带哪些检查、停在哪个停顿点。一个阶段以一份报告结束，这份报告就是一个
停顿点：用户说报告没问题之后，下一个阶段才开始。检查就发生在报告里：一项检查只有在报告里写出实测值才算做过。每次都用这个格式：

```text
阶段 N / M：<名字> -- 完成 | 失败 | 受阻
1. 做了：  运行过的命令、写出的文件（路径）
2. 发现：  后续阶段要依赖的事实（清单、映射、选定的 checkpoint），多项时列成表
3. 检查：  本阶段列出的每项检查一行：实测值或证据的路径；
           通过 | 失败 | 没跑（以及跑它需要什么）。没有实测值就是没跑
4. 假设：  没经用户确认就当作成立的东西（相机装在哪、标称内参、某个单位）；每一条都是一个问题
5. 提问：  这份总结对吗？再加上本阶段所停的停顿点要做的决定，附你的推荐
6. 下一步：下一个阶段要跑什么、会碰到什么（文件、GPU、机器人）
```

失败或受阻的阶段在第一行就写明，并停在那里；不要把它并进下一个阶段。

### 怎么停

1. **追踪阶段。** 路线一确定，就把指引的阶段写成待办清单（用你的待办工具，或在回复里列出来），每一项注明它停在哪个停顿点：
   `阶段 3 摸清话题 -> STOP task`。
2. **停顿点就是本回合的终点。** 这条消息就是阶段报告；如果是阶段中间的停顿点，就是证据（表格、数字、存下来的图的路径）、你的
   推荐答案和问题。问题之后不再调用任何工具。绝不说"你没意见我就继续了"。
3. **只有用户的回答能让停顿点通过。** 把用户的回答按原话写进对应的那一项。第一句请求、沉默、"开始吧"、"你看着办"、"你决定"
   都不能让任何停顿点通过；一次同意只通过它回答的那个停顿点，不延续到下一个。"你看着办"的意思是少问几轮、每个提议都用推荐项，
   每个停顿点照样要问。
4. **运行任何会写入、转换、训练、发布或删除的命令之前，** 先说出拦住它的是哪个停顿点。那个停顿点还没有记录到回答，就不要运行，
   去问。回答之前，只能跑为这个停顿点产出证据的东西：转一个样本 episode 到临时目录，或者一次不发布任何指令的空跑。
5. **用户可以按名字豁免某个停顿点，** 前提是你已经说明了它拦住的是什么。publish 和 first motion 永远不能提前豁免：到了再问。

### 怎么问

* **一轮只定一个分叉。** 每轮只问决定下一个分支的一到三个问题，不要把整棵树一次抛出去。给出选项，标出推荐项，并保留"不确定"
  选项，意思是"你帮我查"。用户已经说过的不再问。术语第一次出现时用大白话解释（robot client 就是读取机器人传感器、循环下发
  指令的那个程序）。
* **每轮之后复述已确定的内容**，一两行即可，让错误的假设尽早暴露。
* **证据与回答矛盾时重新问**（数据里夹爪的闭合方向反了，某个话题里是另一台机器人的关节）：摆出证据，停下来；不要悄悄自行适配。

### 检查是你的事

用户不知道该检查什么，这是你的职责。用户只判断需要亲眼看机器人或场景才能判断的事（这是不是头部相机、夹爪合上了没有、画出来的
路径是不是朝着对的物体）。

* **每项检查都自己做**：每个阶段列出的检查、该路线 Review 里的"易错点"和"必测项"，真机还要加上
  [机器人动之前](deploy_zh.md#机器人动之前)。
  每一项都附上实测结果（一个数字、一帧存下来的图、一张投影图），而不是"看起来没问题"。
* **每个停顿点都摆出证据**：映射表旁边放上数据里的范围，开环检查的数字，存下来的帧，投影图。用户同意的是证据，不只是方案。
  你引用的每张图都要自己打开看，并说出它显示了什么：什么都没画出来的投影图是失败的检查，不是通过。
* **没跑就是没通过。** 跑不了的检查（没有标定、没有留出 episode）要写明没跑以及跑它需要什么；它把关的下一个阶段，要等用户
  针对这个缺口明确同意后才能开始。失败过、后来修好的检查，连同失败和修法一起报告，不能写成通过。
* **实测，不看配置。** 端口绑在哪里，以 `ss -ltnp` 显示的为准，不管 profile 里写的是什么。
* **检查不通过，路线就停在那里。** 到该路线的"易错点"和[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)里找原
  因；不要为了通过而放宽检查（调高限值、放宽容差、重新生成 golden 文件）。

## 选指引

| 用户想要 | 指引 | 先问 |
|---|---|---|
| 把策略跑到自己的机器人上 | [部署到机器人](deploy_zh.md)（路线 E、F） | 指引里的"确认意图"清单 |
| 用自己机器人的演示数据后训练，或用 RoboTwin 数据后训练 | [后训练](post_train_zh.md)（路线 D；RoboTwin 是 C） | 指引里的"确认意图"清单 |
| 复现 RoboTwin 成绩 | [RoboTwin 评测](robotwin_eval_zh.md)（路线 B） | 指引里的"确认意图"清单 |
| 策略能跑（真机或别的工具里），但效果差 | [排查](troubleshoot_zh.md) | 仿真还是真机、是哪条路线部署的、有没有录制 |
| 接进 LIBERO / ManiSkill / ... | [扩展，路线 G](extend_zh.md#g-把-peraction-包装进别的工具) | 哪个工具；它的观测和动作格式；它是否会为策略暂停；有没有在该工具的机器人上训练过的 checkpoint |
| 用自己的策略（pi0、OpenVLA、自研） | [扩展，路线 H](extend_zh.md#h-在-apexio-后面换一个策略) | 它的输入输出、chunk 长度、跑在哪 |
| 换个大模型，或让自己的 agent 来决策（DeepSeek Harness 的会话：`integrations/dsh`） | [扩展，路线 I](extend_zh.md#i-更换推理模型) | 端点、存密钥的环境变量名、是否支持图像；接 agent 时，是哪个 harness、跑在哪里 |
| 加传感器、发告警、加唤醒规则 | [扩展，路线 J](extend_zh.md#j-加插件或唤醒规则) | 它测什么或报什么，什么时候该唤醒 Cognition-Sys2 |
| 确认装好了 | [开发，路线 A](develop_zh.md#a-检查安装) | 有没有 GPU |
| 看录制、离线研究 trigger 或延迟 | [开发，路线 K](develop_zh.md#k-离线处理录制) | 录制目录、想回答的问题 |
| 改模型架构 | [开发，路线 L](develop_zh.md#l-修改-peraction-架构) | 改什么、保留哪些预训练权重 |

目标可以串联：新机器人一般先后训练（D），再部署（E 或 F）；新 benchmark 是 D，再接 G。串联里的下一份指引，到了那一步再读，
不要提前读。

## 开始任何路线之前

* **权重在 Hugging Face 上，不在本仓库里。** 发布的 checkpoint 就是[外部资产](#外部资产)里列出的 repo id（README 的模型表
  里也有）：用其中之一或用户给的本地路径，不要自己编别的 id 或 URL。`apexio-peraction serve core --checkpoint-dir`、
  `checkpoint init` 和 `from_pretrained` 直接接受 repo id；`train --config-dir` 需要本地副本（`hf download <repo_id>
  --local-dir <dir>`）。DINOv3 编码器是 gated 仓库：机器上要先用 Meta 已批准访问的账号 `hf auth login`，或者有一份
  本地的编码器副本。
* **装环境是一条命令，这里不再写一遍。** `bash scripts/setup_env.sh` 建出 conda 环境 `apexio`，两个包都按
  锁定版本装好（`deploy` 只装 serving 需要的）；用户自己的环境按 [Develop 路线 A](develop_zh.md#a-检查安装)
  里的分步装。不要再造第三套装法。`setup_env.sh` 要 Linux x86_64 和 conda，而且一定会装 torch（CUDA 12.8 版：
  在 GPU 上跑需要 NVIDIA 驱动 525 或更新，靠 CUDA 的小版本兼容），所以只跑 `apexio` 组件的机器（console、cognition_sys2、机器人客户端）用
  `pip install -e packages/apexio` 就够了。
* **两个包，它们之间只有一条规矩。** `apexio`（control、hub、trigger、cognition_sys2、console、wire）不依赖 torch，
  哪里都能跑；`apexio-peraction`（模型、`apexio-peraction serve core`、训练）需要 torch，实际使用需要 GPU。两个都要跑的机器上，
  它们共用一个环境。装进用户自己的环境时，先装与主机驱动匹配的 torch，*再*
  `pip install -e packages/apexio-peraction`。
* **不要为了凑合去改协议。** Robot Protocol v2 已冻结（`tests/apexio/test_wire_golden.py`），Policy Protocol 3、stream 3.0 和 checkpoint
  `format_version` 4 只允许新增（[docs/guides/extending.md](../guides/extending.md#compatibility-promises)）。在你这一侧适配协议。
* **凭据不进文件。** profile 里以 `_api_key_env` 结尾的键写的是环境变量名。stream token 放在 `APEXIO_STREAM_TOKEN`。
* **真机会动。** **STOP (publish)** 之前，什么都不能到达它的执行器；**STOP (first motion)** 之后策略才驱动它；开始时打开
  机器人自身的速度和关节限位。策略服务端只把夹爪裁剪到
  [0, 1]，不管关节、工作空间和速度限位。"没连机器人"可能只对这次运行成立，对这台机器不成立：任何东西发布之前，先找一找
  已经在线的驱动及其 ROS 域（[附近有活的机器人](deploy_zh.md#附近有活的机器人)）。

## 仓库地图

| 路径 | 内容 |
|---|---|
| `packages/apexio/apexio/wire/` | `array_codec.py`、`policy/`（Policy Protocol v3 客户端、`fit_image`、`handshake_payload`），`robot/`（Robot Protocol v2 服务端和客户端） |
| `packages/apexio/apexio/{control,hub,trigger,cognition_sys2,console,stream}/` | 运行时：`apexio <component> --profile P` |
| `packages/apexio-peraction/apexio_peraction/` | `model/`、`inference/`（推理）、`serve/`、`train/`、`data/`（LeRobot v3 读取器）、`configs/{embodiment,model,data,experiment}/` |
| `examples/` | 分两层（[examples/README.md](../../examples/README.md)）：机器人没有 robot client 时用的客户端，以及把客户端接到 Policy Protocol 或 Robot Protocol v2 的适配 |
| `examples/clients/ros/` | ROS 1 / ROS 2 机器人客户端（订阅话题，发布指令话题），两种后端都支持，带测试；`g2.yaml` 用它驱动 G2；`replay.py` 让它在一段录制的 episode 上跑，不用 ROS 也不用机器人 |
| `examples/clients/minimal_loop.py` | 给自带客户端的机器人用的最小循环，Robot Protocol v2 和 Policy Protocol 都支持，带测试 |
| `examples/benchmarks/robotwin/` | RoboTwin 后训练与闭环评测；`xpolicylab/ApexioPerAction/` 是一个 XPolicyLab 策略目录 |
| `examples/robots/agibot_g2/` | 一套完整的真机部署（AgiBot G2，机器人客户端不在本仓库）：`profile.yaml`、技能完成图、现场笔记 |
| `examples/plugins/` | 挂在 stream hub 上的 ESP32 门磁传感器和告警转发器 |
| `integrations/dsh/` | DeepSeek Harness 插件：让一个 DSH 会话通过 Cognition-Sys2 网关当机器人的 Cognition-Sys2 |
| `tools/` & `scripts/` | 下面的 agent 工具；`examples/benchmarks/robotwin/convert_to_lerobot.py`（数据转换）、`scripts/benchmarks/verify_parity.py` 和 `scripts/ci/train_smoke.sh`（GPU 检查）、`scripts/benchmarks/control_latency.py` |
| `docs/` | 各协议（`protocols/`：`robot.md`（Robot Protocol v2）、`policy.md`、`stream.md`、`cognition_sys2_gateway.md`）、`profile.md`（每个 profile 键）、`architecture/`（`overview.md`、`peraction.md`）、`extending.md`、`diagnostics.md` |
| `docs/agent/` | agent 指引，每类目标一份（[选指引](#选指引)）；`*_zh.md` 是中文版 |
| `tests/` | CPU 测试；`tests/apexio/test_control_cli.py` 是一条完整链路（脚本化的 policy 服务端、control、hub、Robot Protocol v2 客户端），也是路线 F 和 H 的模板 |

## 工具

指引要求的检查都已经写好并测过；直接运行它们，不要自己重写，把它们打印的内容放进阶段报告。每个工具的 docstring
（`python tools/<名字>.py -h`）写明了参数和文件格式。

| 工具 | 打印什么 | 用在哪 |
|---|---|---|
| `tools/check_data.py inventory` | 源数据（LeRobot v3 / v2.x、HDF5、ROS 2 bag）的每一路信号：形状、范围、频率；每路视频的编码格式、存储尺寸、关键帧间隔、解码速度 | 后训练第 1、2 阶段 |
| `tools/check_data.py check` | 按 embodiment 检查 LeRobot v3 数据集，逐项给出路线 D 的 ok / warn / fail | 后训练第 5 阶段 |
| `tools/check_data.py slots` | pose100 槽位表；带 `--init` / `--pretrained` 时附上证据 | 后训练第 3、6 阶段 |
| `tools/inspect_server.py` | 服务端的 `/info`：checkpoint、约定、指令、首帧、动作是什么；`--grippers`（数据里按夹爪和任务列出的抓取）、`--check-instruction`、`--check-state` | 部署第 2、3、4、7 阶段 |
| `tools/check_link.py` | TCP 往返时间、吞吐、每一跳所需带宽、按环节拆开的 policy 请求计时（网络、unpack、preprocess、policy、pack；服务端要带 `APEXIO_PERACTION_TIMING=1`） | 部署第 1、5 阶段 |
| `tools/evaluate_open_loop.py` | 对着服务端回放一段留出的 episode：每个字段的误差 / 保持 / 比值、夹爪时刻、投影图 | 部署第 2 阶段、后训练第 8 阶段 |
| `tools/render_action_overlay.py` | 相机文件（数据手册视场角或标定、TF、桌面、夹爪）、用标好的帧估计外参、把 chunk 按 2.5D 画到图上（路径、转动和开合的夹爪、现在的手） | 部署第 2、7、8 阶段 |
| `examples/clients/ros/report.py` | ROS 客户端的 record：延迟及其去向（fit、send、wait、服务端各环节）、`\|action - state\|`、步间隔、跟踪延迟和每个 chunk 边界处的那一步、夹爪的闭合、张开和再次抓取、三曲线 | 部署第 7 到 9 阶段、排查 |

## 外部资产

以下都不随仓库发布。带 Hugging Face id 的在第一次使用时下载到 Hugging Face 缓存；其余的，或者机器不能联网时，向用户要本地路径。

| 资产 | 用于 | 引用位置 | 许可 |
|---|---|---|---|
| 预训练 PerAction 目录（`model.safetensors`，pose100，`format_version` 4；`model/<name>.yaml`；`cognition_sys1_processor/`）：`tencent/Hy-Embodied-Apexio-1.0-{nano,s,m}-hy05`、`tencent/Hy-Embodied-Apexio-1.0-s-rynn1.1`、`tencent/Hy-Embodied-Apexio-1.0-{nano,s,m}-umt5` | `checkpoint init`、`train --config-dir`（路线 C、D） | 包 README | 见其模型卡；cognition_sys1 的权重在里面 |
| 它的模型配置写明的 cognition_sys1（RynnBrain1.1-2B、HY-Embodied-0.5 `tencent/HY-Embodied-0.5`，或裁剪过的 UMT5） | cognition_sys1，训练和部署 | `cognition_sys1.model_path` | 见其模型卡（RynnBrain 1.1、UMT5：Apache-2.0；HY-Embodied-0.5：Tencent HY Community License） |
| DINOv3 ViT-L/16 `facebook/dinov3-vitl16-pretrain-lvd1689m`（`nano`：ViT-B/16 `facebook/dinov3-vitb16-pretrain-lvd1689m`），gated | 视觉编码器，训练和部署 | `vision.model_path` | DINOv3 License（Meta），由它衍生的权重同样适用 |
| Qwen3-Embedding-0.6B `Qwen/Qwen3-Embedding-0.6B` | subgoal teacher，仅训练 | `readout.subgoal_teacher` | Apache-2.0 |
| k7 target stats（`{"mean", "var"}` 的 `.pt`） | 仅从零训练（train smoke）；预训练和每个后训练 checkpoint 都自带一份 | `vision.target_stats` | —— |
| 一个后训练出的 run 目录；已发布：`tencent/Hy-Embodied-Apexio-1.0-m-hy05-RoboTwin`（RoboTwin 2.0，14 维关节） | serve 和评测（路线 B、E、F、G） | `--checkpoint-dir` | 同它起步的那个预训练目录 |
| RoboTwin 2.0 资产和演示数据 | 路线 B、C | RoboTwin 的 `_download_assets.sh` 及其数据发布 | 见 RoboTwin |
| RAEv2：decoder 代码（`src/stage1/decoders`、`configs/decoder/ViTXL`）和权重（`stage1/imagenet/dinov3l-k7`） | 仅训练中的世界模型可视化（`training.prediction_visualizer`，默认关闭） | `training.prediction_visualizer.decoder_*` | CC BY-NC 4.0：仅限非商业用途 |

## 汇报

告诉用户：走了哪条路线、每个停顿点及其得到的回答、实际运行的命令、哪些通过哪些没通过、产出在哪里（run 目录、`eval_result/`、录制
目录）。汇报评测数字时，写明套件、任务数、每任务 episode 数，以及与[路线 B](robotwin_eval_zh.md#b-robotwin-闭环评测)
协议的任何偏差。
