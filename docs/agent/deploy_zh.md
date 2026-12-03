# 部署到机器人

[English](deploy.md)

把策略跑到用户机器人上的 agent 指引：路线 E（只用 PerAction，从机器人自己的控制循环调用）或路线 F（整套 Apexio 闭环）。先读
[AGENT_README](README_zh.md)：它的操作规则和停顿点在这里同样成立，下面每个 **STOP (名字)** 都是其中之一。机器人还没
有自己的 checkpoint 时，先做[后训练](post_train_zh.md)；策略能跑但效果差，见[排查](troubleshoot_zh.md)。

## 阶段

共九个阶段，每个阶段以一份[阶段报告](README_zh.md#阶段和阶段报告)结束，用户确认后才开始下一个。"ROS 第 N 步"指
[ROS 客户端 README](../../examples/clients/ros/README.md) 的步骤；机器人自带客户端时，通过它的 `read` / `apply`
（`examples/clients/minimal_loop.py`）做同样的事。阶段里点名的工具打印的就是该阶段报告要的东西；直接运行它们，不要自己重写。

1. **方案。** [确认意图](#确认意图)的第 1 到 4 步和第 7 步。测量每两台要跨网通信的机器之间的链路：`tools/check_link.py rtt HOST`
   （往返时间、丢失），一台机器上 `sink`、另一台上 `throughput HOST`，再用 `need --cameras N --size HxW --fit HxW` 算出每一跳
   要传多少；有线还是 Wi-Fi（全在一台机器上就没有链路可测，写明即可）。再找一找有没有已经在线的机器人
   （[附近有活的机器人](#附近有活的机器人)）。报告：路线 E 还是 F、用哪个客户端、每个进程跑在哪台机器上及其 `host:port`、
   链路实测值与每一跳所需带宽的对比（[哪一层跑在哪台机器](#哪一层跑在哪台机器)）、找到的在线机器人驱动以及这次运行怎么避开
   它、谁守着急停。停在 **STOP (plan)**；有端口绑定到非 loopback 地址时，还有 **STOP (destructive)**。
2. **离线检查 checkpoint。** [第 1、2 阶段](#机器人动之前)：先 `tools/inspect_server.py HOST:PORT`，再 `tools/evaluate_open_loop.py`。报告：
   按文件名指明的 checkpoint 及选它的理由（保留下来的各 step 的 `rel_hold`）、服务端的 `/info`（`checkpoint`、`inference`、有没
   有 `data`、动作是什么：每个字段的 `data.action_lead_s`，下一时刻的状态为 0，指令为采集端控制器的延迟）、握手返回的 layout 和
   cameras、开环检查表（每个字段的误差、保持不动的误差、比值）、夹爪开合时刻与录制的对比、预测
   路径与录制路径的投影图（路径）。
3. **摸清话题。** 确认意图第 5 步（`tools/inspect_server.py HOST:PORT --instructions --frames demos/`），以及 ROS 第 1 到 3 步
   （别的客户端：把它读观测、发指令的那几行给用户看）。报告：话题清单
   （话题、类型、频率、时间戳、单位、角色）、每个相机存一帧、数据约定（单位、范围、帧率、单步 q99.9：取自 `/info` 的 `data`，
   它为空时才读数据集）、各条指令及其 episode 数和首帧。停在 **STOP (task)**，并请用户确认每个话题的角色。
4. **字段映射。** 确认意图第 6 步，ROS 第 3b、4 步。报告：映射表（服务端字段、话题、类型、关节名、单位、换算）、在
   `messages.py` 里新加的消息类型及其测试，以及按数据里的抓取为每个夹爪设计的逻辑（[夹爪逻辑](#夹爪逻辑)：抓取表、逻辑、每个
   数值的来源）。停在 **STOP (mapping)**；配置在它之后再写。
5. **联调，不让机器人动。** 写好并加载配置，ROS 第 5 步（`--probe`），启动服务端；路线 F 先用全零客户端跑通 control 和 hub
   （它的第 3 步）。服务端要带 `APEXIO_PERACTION_TIMING=1` 启动（为下面的逐环节拆解，报告里要写明）。报告：`--probe` 的每一行（每路的频率、
   时间戳来源、age 和 offset；两台机器之间的时钟偏差）、服务端的启动
   日志和握手、客户端连上之前测的请求端到端耗时（`tools/check_link.py policy HOST:PORT --size HxW --replan R`：墙钟时间和服务端
   的 `latency_ms`，与 chunk 时长和 `replan_steps / rate_hz` 的对比）**以及逐环节的拆解**
   （[时间花在哪](#时间花在哪)：服务端之外、unpack、preprocess、policy、pack，点出最大的一环，各自对照它的预算）、客户端启动时对照 `/info` 的检查（指令、limits）及每一条警
   告、每个监听端口实际绑定的地址（`ss -ltnp`：网络能访问到什么，看实际地址，不看 profile）；路线 F 还有 `/readyz`、control
   在 `health_port` 上的 `/info`、 `meta.policy_capabilities`。失败过又修好的检查（全零客户端的 NaN、错的单位）连同失败和修法
   一起报告，不能只写通过。停在 **STOP (publish)**，等用户同意第一次 `--hold`。
6. **指令通路。** [第 3 阶段](#3-不接策略检查指令通路)，ROS 第 6 步。报告：驱动已订阅、保持不动时的漂移（测了多少秒）、按数据
   单位手动张开和闭合夹爪的结果、急停话题的测试；路线 F 还有：console 的急停、hold、release 各自收到 `status: ok`。
7. **空跑。** [第 4 阶段](#4-接实时观测不发布指令)，ROS 第 7 步：serial、`dry_run: true`、设好 `record` 和 `record_frames`、
   连续请求一分钟；然后对它跑 `examples/clients/ros/report.py` 和 `tools/render_action_overlay.py record`。报告：第 4 阶段
   每一项的实测值（发出去的帧、z-score、每个字段第一个动作的跳变与 q99.9 的对比、重复性、投影图、prompt 的 `repr`）、5 秒
   统计行（published 为 0、stale、starved）、客户端第 1 步对照 `/info` 的检查（state 范围、起始位姿、相机宽高比）、请求延迟的
   中位数和最大值与 chunk 时长的对比，以及**按环节拆开**的结果（机器人自己的客户端看到的，见[时间花在哪](#时间花在哪)，取自
   record），并说明它与第 5 阶段的是否一致。路线 F 也在这里把闭环的其余部分起来，仍然不发布任何指令
   （[F. 把机器人接入完整的 Apexio 闭环](#f-把机器人接入完整的-apexio-闭环) 第 4 步）：trigger、cognition_sys2 和 console，
   每个监听端口按第 5 阶段那样核实；安静的一分钟和受扰的一分钟（有人走进画面）里 `trigger.signal` 与阈值的对比；journal
   （`APEXIO_CALL_RECORD_DIR`）里的一次唤醒及其决策；`hub.recording.dir` 里的录制。停在 **STOP (first motion)**。
8. **第一次动，serial。** [第 5 阶段](#5-第一次动)，ROS 第 8 步：先跑几个 chunk，画三曲线（`examples/clients/ros/report.py --out`），
   再跑完整个任务。报告：跑了什么、
   怎么结束的（成功，或被谁、因为什么停下）、三曲线图（路径）、动作执行间隔（中位数、抖动）与学习步长的对比、触发过的限值，
   再测一次按环节拆开的请求延迟（机器人在动、其他进程、发热都会改变它：说明相比第 7 阶段哪一环变大了），
   以及每个动过的字段的跟踪延迟（`tracking_delay_ms`，取几次运行）、由它得出的超前（减去 `action_lead_s`）和不超前时的
   `boundary_step`（[时序](troubleshoot_zh.md#4-时序与-chunk-执行)）。停在 **STOP (publish)**，等用户同意切 parallel，同时提出
   建议的 `tracking_delay_s`。
9. **parallel。** ROS 第 9 步。报告：5 秒统计行（延迟与 `replan_steps / rate_hz` 的对比、实际生效的 replan、每个 chunk 跳过的
   过期动作数、生效的超前）、按环节拆开的延迟与该预算的对比、每个动过的字段的 `boundary_step` 和 `missing_lead_steps`、与 serial 基准对比的成功情况；然后按
   [汇报](README_zh.md#汇报)收尾。

还没接机器人时，第 1 到 5 阶段和第 7 阶段对着一个录制的身体来跑（[不接机器人：录制的身体](#不接机器人录制的身体)）；
第 6、8、9 阶段要等机器人，到时 first-motion stop 拦的是从录制的身体切到机器人那一步。

## 时间花在哪

只有一个延迟数字，只能说明请求太慢，说明不了该改哪里。第 5、7、8、9 阶段按环节汇报延迟，让问题在联调时暴露，而不是等到机器人
身上。每个环节给出中位数、p90 和最大值，点出占时最多的一环，并给出整体必须满足的预算：serial 是一个 chunk 的时长
`count / control_fps`，parallel 是 `replan_steps / rate_hz`。

| 环节 | 在哪里测 |
|---|---|
| 相机：取帧时这一帧有多旧 | `--probe` 每一路的 `age` 和 `off`（第 5 阶段） |
| 客户端：缩放到 `image_size`、编码 | 路线 E：`examples/clients/ros/report.py` 的 `latency_split_ms.fit`；路线 F：由 control 在 `policy.infer` 里完成，没有单独拆出 |
| 网络和两端的编解码 | `tools/check_link.py rtt`（只看链路）；`check_link.py policy` 的 `network + client encode / decode` 一行（墙钟时间减去服务端的总耗时）；路线 E 的 record：`latency_split_ms.network` |
| 服务端：`unpack`、`preprocess`（每个相机的 `decode`、`resize`）、`policy`（`prefix`、`denoise` 等）、`pack` | 对带 `APEXIO_PERACTION_TIMING=1` 的服务端跑 `tools/check_link.py policy`；路线 E 的 record：`latency_split_ms.stages` |
| 等待：请求线程启动、控制循环发现回复（最多晚一步） | record 的 `latency_split_ms.wait`（路线 F 的 record 只拆出 `send` / `wait`：control 那边看 `apexio inspect ... timeline`） |
| chunk 对齐：chunk 到达时已经过去的动作 | 5 秒统计行（`skipped`）、`skipped_per_chunk` |
| 控制器跟踪 | `tracking_delay_ms`（第 8 阶段） |

* 服务端的拆解在客户端连上之前测一次（第 5 阶段）：服务端只服务一个客户端，所以跑 `check_link.py policy` 时不能有别的客户端连着。
  路线 F 里 control 自己的视角是 `apexio inspect ... timeline` 里的 `policy.infer`（它前后还有 `wire.parse`、`obs.put`、
  `lock.wait`、`policy.write`、`lane.sample`）：它包含 control 的缩放、网络和服务端的全部耗时，所以要靠第 5 阶段对服务端的拆解
  来进一步划分。
* `APEXIO_PERACTION_TIMING=1` 会让每个环节都同步一次 GPU，总耗时会比不计时的服务端略高。报告里写明它是否开着；要拿最终不计时的数字，
  去掉它重启。
* record 里 `latency_ms` = `fit` + `send` + `wait`，`send` = `network` + `server`（路线 E，且服务端开了计时）。没有
  `APEXIO_PERACTION_TIMING=1` 时，拆解只到 `fit` / `send` / `wait`。
* 请求超出预算，或者某一环占掉了大部分预算，都是测到它的那个阶段的发现：点出是哪一环并询问用户，不要带到第一次动作。

## 确认意图

一轮一轮地问，直到路线、它需要的每一项输入以及它的停顿点都确定；确认意图的终点是 **STOP (plan)**。标了 **STOP** 的步骤到了
那一步再带着证据问，不要一开始就全问。

1. **策略。** 哪台机器人，用什么来驱动？
   * 一个在这台机器人数据上训练出的 PerAction run 目录：要路径。读它的 `config.yaml`（embodiment 的字段和相机、
     `data.data_root`），和用户确认它描述的就是这台机器人。服务端已经在另一台机器上运行时，
     `curl http://HOST:PORT/info` 不用文件也能报出同样的内容（[Server info](../protocols/policy.md#server-info)）：正在 serve
     的 checkpoint、embodiment、训练数据；
   * 只有演示数据：先[后训练](post_train_zh.md#用用户的数据后训练)，再回来。预训练 checkpoint 不能直接驱动一台新机器人：后训练才
     让它拥有这台机器人的字段和相机；
   * 没有演示数据：采集不在本仓库范围内，向用户说明，然后停下；
   * 别的策略（pi0、OpenVLA、自研）：[路线 H](extend_zh.md#h-在-apexio-后面换一个策略)。

   AgiBot G2 有一套完整的配置：`examples/robots/agibot_g2` 和 `examples/clients/ros/configs/g2.yaml`。
2. **用多少 Apexio。** 只要动作（路线 E：机器人拿到动作 chunk），还是整套闭环（路线 F：trigger、cognition_sys2、console、
   录制；需要一个 OpenAI 兼容的多模态模型端点，以及存放其密钥的环境变量名）。推荐先只要动作；用 ROS 客户端时，之后换成整套
   闭环可以沿用同一份配置（`backend: control` 加一个 profile）。
3. **robot client。** 是否已经有一个读取机器人传感器、循环下发指令的程序（厂商的 demo、跑别的策略时用的脚本）？
   * 有：要它的路径。读代码，找到它读观测和发指令的地方，把这几行给用户看并确认。适配用 `examples/clients/minimal_loop.py`，
     填好 `Robot.read` / `Robot.apply`；
   * 没有，用 ROS 2 或 ROS 1：用 `examples/clients/ros`。在客户端将要运行的机器上自己查 `ROS_DISTRO` 和话题列表；
     Noetic 的话，问用户选 ROS README 里两种获得 Python >= 3.10 的方式中的哪一种；
   * 没有，用厂商 SDK：要它的路径或文档；在 `client.py` 不依赖 ROS 的核心（`ObservationSynchronizer`、`RosClientRunner`）上写客户端。
4. **机器：先问清每一层落在哪台机器上**（[哪一层跑在哪台机器](#哪一层跑在哪台机器)）。robot client 在哪（机器人本体的
   机器，还是同一网络里的工作站）、`apexio-peraction serve core` 在哪（到那台机器上查 GPU 和驱动）、路线 F 还要问 `apexio control`
   在哪。常见的是 GPU 机器在局域网另一台：那就是 `server:` / `policy.url` 指过去，serve 绑网卡地址。问清两台之间是
   有线还是 Wi-Fi（带宽取决于跨网的是哪一跳，见该节），并和用户确认这些端口所在的网段（它们没有鉴权）。
5. **STOP (task)：数据约定和第一个任务。** 服务端的 `/info` 在 `data` 下都有（单位和范围、帧率、单步运动量、各条指令及其
   episode 数、每条指令一段演示的首帧头部画面，见 `frames[].url`；`tools/inspect_server.py HOST:PORT --instructions --frames
   demos/`）；只有 `data` 为空时才向用户要训练数据集
   （`data.data_root`），并按 ROS README 第 3 步读。列出各条指令、episode 数和首帧，问用户先跑哪条（推荐 episode 最多的
   那条）。`data` 描述的是 `apexio-peraction data export-deploy-info` 读的那份数据集；它不是 run 的 `data.data_root` 时（一个子集、另一份
   拷贝），其中的数量和范围都是那份数据集的：要写明，并且不给出任何没从训练数据里读到的训练集数量。把选中的原文用 Python 的 `repr` 写回给用户，让末尾空格、形近字符都显形：客户端发送的就是这个
   字符串，逐字节一致（`instruction` / `tasks`）。改写、翻译或新任务都在分布之外：用之前先向用户说明。场景按那一帧摆好；
   指令和场景到[第一次动之前的停顿点](#5-第一次动)还要再确认一次。路线 F 发出去的文本是 profile 里的 `skills.<id>.text`
   （cognition_sys2 或 console 的 `set_goal` 启动的就是它），以及 `task_mode: passthrough` 下操作员打的字：把这次运行可能发出的
   每条技能文本，和它对应的训练文本并排给用户看，逐字节一致。
6. **先摸清话题，再定映射。** ROS 机器人：自己跑 ROS README 的第 1、2 步（只读）。把话题清单连同你判断的每个话题的角色给用户
   看，每个相机存一帧给用户看，并问清你判断不了的事（哪个相机是哪个、某个指令话题背后的控制器是否自带插值）。然后
   **STOP (mapping)**：列出映射表（服务端字段：话题、类型、关节名、单位）和每个夹爪的逻辑（[夹爪逻辑](#夹爪逻辑)），得到回答后
   再写配置。
7. **安全。** 谁守着急停，机器人自身的速度和关节限位已打开，起始位姿接近演示数据的首帧。然后按[机器人动之前](#机器人动之前)
   一个阶段一个阶段地过，经过 **STOP (publish)** 和 **STOP (first motion)**：绝不直接让机器人跑起来。

终点是路线 E 或 F：用 ROS 客户端时，就是它 README 的第 4 到 9 步。

## 哪一层跑在哪台机器

先把这个定下来再写任何配置：它决定了配置里的每一个 `host:port`、图像要不要先缩，以及哪些端口会暴露在网络上。

| 进程 | 通常在哪 | 连谁 | 自己监听在 |
|---|---|---|---|
| robot client（ROS 客户端、`minimal_loop.py`、厂商客户端） | 机器人本体的机器 | `apexio-peraction serve core`（E）或 `apexio control`（F） | 不监听 |
| `apexio-peraction serve core` | 有 GPU 的机器 | —— | `127.0.0.1:8848`（`--host` / `--port` 覆盖），无鉴权 |
| `apexio control` | 机器人侧 | `policy.url` 指向 serve | `127.0.0.1:9000`（Robot Protocol v2）和 `health_port`，都在 `control.host` 上，无鉴权 |
| `apexio hub` | **必须和 control 同机** | control 的 `stream_port`（写死绑 loopback） | `127.0.0.1:9100`；跨机设 `0.0.0.0`，并配 `hub.tokens` |
| `apexio trigger` | hub 旁边 | hub | 不监听 |
| `apexio cognition-sys2`、`apexio console` | 任何连得到 hub 的地方 | hub（`--stream ws://HOST:9100`） | console `127.0.0.1:8800`：能发急停，且没有登录 |

* **硬绑定只有一条**：`apexio hub` 必须和 `apexio control` 同机，control 自己的流端口写死绑 loopback。其余每一跳都只是
  配置里的一个 `host:port`，分开部署不用改代码。
* **GPU 机器在局域网另一台**（常见）：路线 E 把客户端的 `server:` 指过去，并让 serve 绑网卡地址而不是 `127.0.0.1`；
  路线 F 把 `policy.url` 指过去，control 和 hub 留在机器人侧。两种都只让图像跨网一次。
* **带宽：看是哪一跳跨网。** 一次请求带的是每个 checkpoint 相机各一帧加 state（G2 是 head 和左右腕三路），
  15 Hz 发一次。各跳的量不同：
  * robot client -> `apexio control`（Robot Protocol v2）：原始尺寸，G2 约 2.8 MB 一帧，15 Hz 约 41 MB/s（330 Mbps）——千兆有线
    勉强，Wi-Fi 不行。这一跳跨网就设 `image_format: jpeg`，代价是多一层 JPEG 伪影
    （[观测必须和数据一样](troubleshoot_zh.md#5-观测必须和数据一样)）。
  * `apexio control` -> `apexio-peraction serve core`：control 自己按握手里的 `image_size` 做了 `fit_image`，G2 约 0.4 MB 一帧、
    约 6 MB/s（[docs/protocols/policy.md](../protocols/policy.md)）。这一跳跨网不用额外做什么。
  * robot client -> `apexio-peraction serve core`（路线 E，中间没有 control）：缩不缩由客户端自己决定，跨网时必须自己调
    `fit_image`，否则就是上面那个 41 MB/s。
  * hub -> 别的机器上的 console / cognition_sys2：`obs.image.<cam>` 是 JPEG（质量 85，实时流不缩，
    `recording.image_long_side` 只管录制文件）。这条链路队列满就丢最老的帧，不会给控制环加背压。
* **policy 协议和 Robot Protocol v2 都不校验任何东西**，默认都只绑 loopback。离开 loopback、放在别人也在用的网络上，等于把机器人
  交出去：绑到具体网卡地址，并且只在机器人的专用网段上开。hub 用 `hub.tokens`，Cognition-Sys2 网关用 `ssh -L`。
* **robot client 尽量跑在机器人本体的机器上**：它按传感器消息自己的时间戳做观测同步，`timestamp_ns` 也是它填的。放在
  工作站上时，两台机器的时钟必须同步（chrony 或 PTP），否则 ROS 客户端 `--probe` 的 `age` 列会偏（ROS README 第 5 步）。
* **一个 serve 只服务一个客户端**，第二个连接收到 `busy`。每台机器人、每个并行 episode 各起一个。

## 附近有活的机器人

"机器人没连"说的是这次运行，不是这台机器。在这里任何东西发布之前，先到客户端和工具要跑的机器上找一找已经在线的机器人：
厂商的驱动或 runner 进程（`ps`）、它连向机器人网络的连接（`ss -tnp`），ROS 2 还要看它的 `ROS_DOMAIN_ID` 和
`ROS_LOCALHOST_ONLY`（`/proc/<pid>/environ`；ROS 1 看 `ROS_MASTER_URI`）。在这台机器上开的 shell 往往也设着同一个域。在那个
域上发布的任何东西都会到达机器人：回放录制的 `ros2 bag play`（指令话题也会一起回放）、测试用的发布者、**STOP (publish)**
之前的 ROS 客户端。把找到的情况在 **STOP (plan)** 报告给用户，写明这次运行怎么避开它（换一个 `ROS_DOMAIN_ID` 并设
`ROS_LOCALHOST_ONLY=1`，或者完全不用 ROS），以及谁在那台机器人旁边；旁边没人时，就不用 ROS。

## 不接机器人：录制的身体

还没接机器人时，可以用一段录制的 episode 替它：它的帧和 state 当作机器人的送进去，回来的动作只打日志。这样能跑通执行器
之前的一切（客户端的同步、单位和限值，control、hub、trigger、cognition_sys2、console、录制），执行器之后的一概不涉及：
回放的 state 不会跟着动作走，所以它说明不了跟踪、机器人上的时序，也说明不了任务能不能成功。

* **身体。** 用 `examples/clients/ros/replay.py` 加上 ROS 客户端的配置：一个 LeRobot v3 的 episode 代替话题，循环播放，
  客户端原样运行（`--probe`、serial 或 parallel、限值、grasp、`record` 和 `record_frames`、5 秒统计行）；它不起任何 ROS
  节点，publish 也不发往任何地方（见[它的 README](../../examples/clients/ros/README.md)）。用自己的客户端时，就是一个
  `minimal_loop.py` 的 `Robot`：`read` 返回 episode 的下一帧，`apply` 只打日志；它没有第 5、7 阶段要报告的 `--probe`、
  5 秒统计行和 `record`。
* **单位。** 数据集用的是数据单位；路线 F 的客户端发机器人单位（由 `control.layout.gripper` 换算，G2：数据 0 .. 1 是机器人
  0 .. -0.9，即 `replay.py --gripper r_aperture=0,-0.9`），路线 E 的发数据单位（`replay.py` 会把配置里的 `units:` 反过来用）。
* **路线 F 第 3 步的全零客户端**：位姿字段要给一个合法的旋转（`rot6d` 为 `[1, 0, 0, 0, 1, 0]`）；全零会让服务端的相对位姿
  变成 NaN，control 回 `policy actions must be finite`。
* **技能。** 技能的 `start_pose` 会让 control 一直等到实测状态到达那里，而回放永远到不了：身体是录制时，不设起止位姿。
* **它的接缝。** 循环回放在 episode 结尾会跳变；拿到第一个目标之前，control 保持的是它最后锁存的位姿（之前跑过全零客户端
  时就是那个位姿）：逐步的数字里把这两处去掉。
* **它不是什么。** episode 来自数据集：除非它没参与训练（拿 run 的 `data.data_root` 和这份数据集自己的元数据对比），
  数字都偏乐观。第 6、8、9 阶段需要机器人。

## robot client 和适配，两层

E、F、G 都是分两层接入机器人（[examples/README.md](../../examples/README.md)）：一层是 **robot client**（机器人自带的、工具自己
的环境循环，或者 ROS 机器人没有客户端时用 `examples/clients/ros`），另一层是把它接到某个协议的**适配**：policy 协议连
`apexio-peraction serve core`（E、G），或 Robot Protocol v2 连 `apexio control`（F）。先弄清用户有没有 robot client，它决定了大部分工作量。

## 夹爪逻辑

客户端给夹爪发什么，是针对这台机器人和它的任务的一个决定：根据训练数据设计，在 **STOP (mapping)** 给用户看，得到回答后
才写进配置。它不是从示例或别的机器人客户端照搬来的默认值。之所以必须设计，有两个事实：

* 动作是下一时刻状态时，夹爪的动作是手指停在物体上的位置，不是夹多紧：宽的物体握在较低的开合度，薄的握在较高的开合度，
  把这个开合度原样发回去等于不夹。录下来的指令（遥操作的扳机，[`action` 到底是什么](troubleshoot_zh.md#9-数据)）本身就带着
  夹紧的量。
* 模型在抓取前后的指令比演示更摇摆：搬运中短暂下掉、闭合慢慢爬升、松开总是计划在几步之后，又一个 chunk 接一个 chunk 地往后推。

对每个夹爪按下面做：

1. **数据里的抓取。** `tools/inspect_server.py HOST:PORT --grippers`（取自 `/info` 的 `data.gripper_grasps`；旧的 run 用
   `apexio-peraction data export-deploy-info` 补写）：按指令列出每次抓取握住时的开合度（闭合度，0 张开 .. 1 闭合）、握得多稳、闭合和张开各用多久，
   以及这期间每只手的速度。数据里从来不动的夹爪，或者任务里不握东西的，不需要逻辑。
2. **模型怎么用它。** 在空跑的 record 里看：握住时指令的开合度、它的下掉（多深、持续几步），以及 chunk 是否在执行之前就计划了
   松开（夹爪字段的三曲线，`examples/clients/ros/report.py`；空跑时它的 `gripper` 统计的是客户端本来会发出的指令，`dry_run`）。
3. **逻辑本身，每个数值都要有理由。**
   * 不加逻辑、原样发模型的指令：动作本身带着夹紧量（录下来的指令），或者夹爪自己的控制器按力抓取。
   * 否则用事件（ROS 客户端的 `grasp`）。闭合：指令向上穿过一个比所有任务的握持开合度都低、又比张开时的噪声高的阈值，并由
     chunk 接下来的计划步确认（`close_above`、`confirm`），发到闭合极限：物体会挡住手指（发得更少就夹得更松；易碎物体要核实）。
     握住期间，开阈值以上的一切都忽略。张开：指令向下穿过握持开合度的一定比例（`open_below`，至少 `open_floor`：宽物体和薄物体
     的握持开合度差得很远，一个固定值只适合其中一种），同样要确认，并且只在手的速度不超过演示松开时的手速时才张开
     （`hand`、`still_mm_s`）。松开后一小段时间内不再抓取（`lockout_s`）。
   * `open_on_plan`（连续这么多个 chunk 都计划了松开、手也停着，就松开）只在 record 显示模型把它计划的松开一直往后推时才用，
     并且要用户同意：它替模型做了决定，搬运途中一停顿就可能把东西掉下来。
   * ROS 客户端的 `snap`（G2 客户端的单向滞回）只在越过阈值后才吸合，宽物体的握持开合度可能永远到不了。
4. **在 STOP (mapping) 给用户看**：抓取表、模型的开合度，以及逻辑和每个数值所依据的那个数。客户端启动时，阈值够不到某个任务的
   握持开合度，或者数据里用到了某个夹爪却没定逻辑，都会告警。取自示例的数值（`examples/clients/ros/configs/g2.yaml` 里注释掉的
   `grasp` 是 G2 那批演示任务的）要写明出处是那个示例，以及这份数据里仍然支持它的那个数；这份数据不支持的就重新设计。
   `grasp` 和 `snap` 逻辑在 ROS 客户端里；别的客户端要自己实现，或者原样发送模型的指令。
5. **上机核对。** 每次运行后看 `examples/clients/ros/report.py` 的 `gripper`：闭合和张开次数是否符合任务，松开后一秒内没有再次抓取，
   闭合期间的实测开合度。始终没有松开，是模型的问题；record 会显示它的 chunk 有没有计划过松开。

有一台 G2 上，杯子握在 0.54、抹布握在 0.86：阈值 0.67 的 snap 对杯子从不触发；抹布的松开，模型总是计划在 9 步之后，却始终
没有执行到。

## E. 只用 PerAction 驱动机器人

准绳：[docs/protocols/policy.md](../protocols/policy.md)。适用于用户只想要动作，不用 Apexio 的 control、trigger 和推理
模型的情况。

**分层**：robot client 是用户自己的，适配用 `examples/clients/minimal_loop.py policy`（下面这些调用外面的那层循环：chunk
对齐、跳过过期动作）；没有客户端的 ROS 机器人用 [examples/clients/ros](../../examples/clients/ros/README.md) 配
`backend: policy`，两层一起解决（观测同步、chunk 对齐、限值、单位换算、空跑）。

```bash
apexio-peraction serve core --checkpoint-dir RUN_DIR --host 127.0.0.1 --port 8848    # 模型加载并热身完才绑定端口
```

客户端在另一台机器上时（[哪一层跑在哪台机器](#哪一层跑在哪台机器)）：`--host` 写这台机器对着机器人那块网卡的地址
（不要用 `0.0.0.0`，那会在所有网卡上开放这个没有鉴权的端口），客户端的 `server:` 指过来。绑定到非 loopback 地址是
一个 **STOP (destructive)**：说明绑定的地址，以及端口会向哪个网络开放。

```python
from apexio.wire.policy import PolicyClient, fit_image
client = PolicyClient("127.0.0.1:8848")
pong = client.handshake()                 # checkpoint 的 layout（维度、字段）、cameras、image_size、control_fps
h, w = pong["image_size"]
client.send({"type": "reset"})            # 每个新 episode / 新指令时
reply = client.send({"type": "obs", "instruction": instruction, "state": state, "count": 15,
                     "images": {cam: fit_image(rgb, h, w) for cam, rgb in frames.items()}})   # 键：pong["cameras"]
actions = reply["actions"]                # count x action_dim，执行后再请求
```

* `instruction` 是用户确认过的那条指令（[部署到机器人](#部署到机器人)第 5 步），与 `meta/tasks.parquet` 逐字节一致。
* `state` 用训练数据集的顺序和单位；返回的动作也是同样的单位。机器人原生单位与数据集不同时（G2 夹爪在机器人上是 0 .. -0.9，
  数据里是 0 .. 1），在机器人侧换算，就像路线 F 里 `control.layout.gripper` 做的那样。
* 图像是 HxWx3 uint8 RGB（或 JPEG / PNG 字节），键为 `<camera>_camera`。同机时 `fit_image` 可选；跨机时按带宽算是必须的
  （[哪一层跑在哪台机器](#哪一层跑在哪台机器)）。
* 一个服务端只服务一个客户端：第二个连接会收到 `busy`。每个机器人或每个并行 episode 各起一个服务端。
* `--compile-enabled=false` 不用 CUDA graph（绑定端口前的热身更短）；`--num-denoise-steps N` 在速度和质量之间取舍；`apexio-peraction serve cognition-sys1`
  配合 `--cognition-sys1-url` 可以把 Cognition-Sys1 挪到另一张 GPU。

**完成标准**：握手与机器人一致，回复的形状正确，并且在 **STOP (first motion)** 之后，有人看护下慢速上机，表现正常。

### Review

易错点：

* BGR 图像：OpenCV 和很多相机 SDK 给的是 BGR。策略照样能跑，只是效果悄悄变差。
* 相机键接反（左右腕），或用了 checkpoint 里没有的相机键。
* state 用的是机器人原生的单位或顺序，而不是数据集的（见[路线 D](post_train_zh.md#d-在新机器人上后训练) 的约定）。
* 新 episode 或新指令时没发 `reset`：cognition_sys1 会继续用上一个 episode 的首帧和指令。
* prompt 不是确认过的训练原文：改写过、翻译过，或者留着占位文本。
* `count` 超过 checkpoint 的 chunk 长度（包内 recipe 是 15）。
* 推理加传输比执行一个 chunk 还慢，机器人在两个 chunk 之间停顿。
* 夹爪逻辑照搬示例或别的机器人的客户端，而不是按任务的抓取设计：阈值高于宽物体的握持开合度就永远不触发，只看一步就做决定会来回
  抖，手还在动时松开会把东西掉下来（[夹爪逻辑](#夹爪逻辑)）。

必测项：

- [ ] 按顺序通过[机器人动之前](#机器人动之前)的第 1 到 5 阶段，每个阶段都摆出了证据。
- [ ] 把发出去的那一帧原样存下来看一眼：相机对、颜色对。
- [ ] 返回的第一个动作在关节和位姿字段上接近当前状态。跳变很大说明单位、顺序或坐标系不匹配：不要发给机器人。
- [ ] 关掉机器人执行做一次空跑：记录一分钟的 state 和 action 并对比。
- [ ] `reply["latency_ms"]` 加往返时间小于 `count / control_fps` 秒；`APEXIO_PERACTION_TIMING=1` 可按阶段拆解
  （`tools/check_link.py policy` 会打印拆解：[时间花在哪](#时间花在哪)）。
- [ ] 第一次上机动作要慢、要短、有人看护，急停在手边。
- [ ] chunk 已按推理延迟对齐（跳过已经过时的动作），并按实测的控制器跟踪延迟超前，动作按学习到的频率执行；
  见[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)第 3、4 节。
- [ ] 策略驱动夹爪之前，先手动检查夹爪通路（张开、闭合、单位只换算一次）（那一章第 6 节）。
- [ ] 每个夹爪的逻辑都按数据里的抓取（`tools/inspect_server.py --grippers`）设计，并在 STOP (mapping) 得到确认；最初几次运行后，
  `examples/clients/ros/report.py` 的 `gripper` 显示的闭合和张开次数符合任务，松开后一秒内没有再次抓取。
- [ ] 能跑但效果差时，先按顺序过一遍那一节，再动模型。

## F. 把机器人接入完整的 Apexio 闭环

准绳：[examples/robots/agibot_g2/](../../examples/robots/agibot_g2/README.md#run)、[docs/reference/profile.md](../reference/profile.md)、
[docs/protocols/robot.md](../protocols/robot.md)。

**分层**：robot client 是机器人自带的，Robot Protocol v2 适配用 `examples/clients/minimal_loop.py control`；没有客户端的 ROS 机器人
用 [examples/clients/ros](../../examples/clients/ros/README.md) 配 `backend: control`（第 2 步）。

**需要**：一个对应该机器人 embodiment 的 checkpoint（[路线 D](post_train_zh.md#d-在新机器人上后训练)）；机器人上一个能按控制频率
发送状态和相机帧、并执行动作的进程；一个 OpenAI 兼容的推理模型端点。

1. **Profile**：复制 `examples/robots/agibot_g2/profile.yaml`，在 **STOP (mapping)** 之后为该机器人重写
   `control.layout`。`state_fields` 和 `model_action_fields` 使用 embodiment 的字段名和维度，顺序相同；每个相机写
   `policy_name: <camera>_camera`；`gripper` 给出 state / action 的下标，以及张开（模型的 0）和闭合（模型的 1）对应的机器人原始
   值；只有移动底盘才写 `base`。先从 `skills: {}` 和 `task_mode: passthrough` 开始；闭环跑通后再加技能（起止位姿是现场标定值）。
2. **机器人客户端**：通过 ROS 话题驱动的机器人，[examples/clients/ros](../../examples/clients/ros/README.md) 配
   `backend: control`（profile 从它的 `profile.yaml` 改起）就是这个客户端。机器人自带客户端时，基于
   `apexio.wire.robot.client.WebSocketClientTransport`（只依赖 numpy、msgpack、websockets、pillow）给它写一层适配：从
   `examples/clients/minimal_loop.py control` 改起（循环已写好，填 `Robot.read` / `Robot.apply`）；需要观测同步、限值、急停时
   参考 `examples/clients/ros/client.py` 的 `Runner`。每次请求：
   `client.predict(ControlRequest(request_id, history=(ObservationFrame(step, state, images, timestamp_ns, executed_action),)))`。
   `step` 必须严格递增，`timestamp_ns` 必须为正且不递减。每次 `predict` 做一次推理，返回从 `chunk.start_step` 开始的
   `chunk.actions`（每个元素是 `{"raw_action", "fields"}`，按 wire 的 `action_schema` 顺序）；执行多少步再发下一次请求由客户端决
   定。`set_goal` 发送指令（也可以由操作员在 console 里发）。
3. **不接真机先联调**：像 `tests/apexio/test_control_cli.py` 那样，用形状正确的全零图像和状态把客户端跑通 control；
   用 `minimal_loop.py` 时，就是一个 `read` 返回这些、`apply` 只打日志的 `Robot`。对着真实 checkpoint 时位姿字段要给合法的
   旋转，而且录制的 episode 比全零更适合当身体（[不接机器人：录制的身体](#不接机器人录制的身体)）。
4. **启动**（按第 4 步定下的机器分布，[哪一层跑在哪台机器](#哪一层跑在哪台机器)）：机器人侧启动 `apexio control`、
   `apexio hub`、`apexio trigger`——hub 必须和 control 同机；`apexio-peraction serve core` 在 GPU 机器上，同机还是局域网另一台，
   只体现为 `policy.url` 的取值；任何能连到 hub 的地方启动 `apexio cognition-sys2` 和 `apexio console`
   （见 G2 README 的 "Run"）。hub 要等 control 的流起来才开始监听，也就是策略预热完（`/readyz` 返回 200）之后；trigger、
   cognition_sys2 和 console 会等它 5 秒，等不到就退出，所以要在 hub 的端口开始监听之后再启动它们。cognition_sys2 的密钥放进它的
   `api_key_env` 所指的环境变量，只在那个进程的环境里。hub 上的
   插件在这之后再接（[路线 J](extend_zh.md#j-加插件或唤醒规则)）；要让外部 Cognition-Sys2 代替 cognition_sys2 的模型，见
   [路线 I](extend_zh.md#i-更换推理模型)。

**完成标准**：`control.health_port` 上的 `GET /readyz` 返回 200；console（G2 profile 里是 `http://127.0.0.1:8800`）显示
实时流；`apexio inspect --url ws://127.0.0.1:9100 timeline` 每个请求都有 `policy.infer`；从 console 下发的目标能让机器人
动起来（在 **STOP (first motion)** 之后）；场景里出现意外变化时会产生一个 `event`。

### Review

易错点：

* checkpoint 的字段名、维度、夹爪维度或相机与 `control.layout` 不一致，control 拒绝启动：读报错、改 profile，不要改
  checkpoint。
* `gripper.open` / `closed` 的机器人单位或符号写错（G2：0 张开，-0.9 闭合）。
* `timestamp_ns` 用了秒或毫秒；同一请求内 `step` 不是严格递增。
* 客户端的相机键不在 `cameras.<cam>.aliases` 里；BGR 图像（见路线 E）。
* hub、console（能发急停、没有登录）和 wire 端口（没有鉴权）放在别人也在用的网络上：它们是给机器人的开发网络用的；需要时可以配
  `hub.tokens`。
* 没有名为 `head` 的相机，又没设 `trigger.keyframe_cams`。
* trigger 阈值（`state_threshold`、`vision_threshold`）是按 G2 定的：换了机器人，要么频繁唤醒，要么从不唤醒。

必测项：

- [ ] 机器人连上之前，先用全零客户端把闭环跑通（第 3 步）。
- [ ] 按顺序通过[机器人动之前](#机器人动之前)的第 1 到 5 阶段，每个阶段都摆出了证据。
- [ ] control 日志里的 `meta.policy_capabilities` 列出了预期的 trigger 信号（`progress`、`state`、`vision`）；一个都没有时，
  cognition_sys2 只按时钟唤醒。
- [ ] 机器人上电、处于安全位姿时，从 console 依次发急停、hold、release，每条都收到 `status: ok` 的 `report`，且
  `estop_release` 不会恢复运动。在它的页面上发，或者用脚本连它的 `/ws` 发（操作码 `input` / `control` / `trigger_config`
  写在 `apexio/console/server.py` 的 docstring 里）。
- [ ] 设了 `hub.recording.dir` 并确认录制文件出现：之后每次排查都要用它。
- [ ] `apexio inspect --url ws://127.0.0.1:9100 timeline`：`policy.infer` 在一个控制周期内完成。
- [ ] 安静的一分钟和有干扰的一分钟（有人走进来）里，`trigger.signal` 的值分别落在阈值两侧；信任唤醒之前先在 console 里
  调好阈值。
- [ ] 任务进行中停掉 `apexio cognition-sys2`，机器人继续执行当前技能或保持不动。
- [ ] 有技能时：现场每个 `start_pose` / `end_pose` 都能在 `timeout_s` 内到位（`report` 从 `preparing` 变为 `ok`）。
- [ ] 客户端按学习到的频率执行 `chunk.actions[current_step - chunk.start_step]`，且实测相机延迟与数据采集时一致
  （[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)）。
- [ ] 客户端在每一个下发过的帧里都填了 `executed_action`，这样录制里就有三曲线诊断需要的预测、下发、实测三条曲线
  （空跑什么都不下发：那里它是空的）。

## 机器人动之前

[路线 D](post_train_zh.md#d-在新机器人上后训练) 和 E "易错点"里的每一条（单位、顺序、坐标系、夹爪方向、BGR、相机接反）都能正常训
练、正常 serve，不报任何错；问题要到真机上才暴露。所以新的 checkpoint、客户端或配置，绝不直接上机。按顺序过下面五个阶段：前一个
阶段通过、并把证据给用户看过，才开始下一个。第 1、2 阶段完全不碰机器人；第 3 阶段在 **STOP (publish)** 之后，只会让它保持不动；
第 4 阶段读它但不发布；到第 5 阶段、在 **STOP (first motion)** 之后，策略才驱动它。

### 1. 训练产出

这一阶段不碰机器人。中途停掉的训练，和几个 checkpoint 里选错的那个，在磁盘上都和正常的一模一样。

- [ ] 训练跑满了预算：`<run>/metrics.jsonl` 最后一行的 step 就是预算对应的那个（`min(max_steps, num_epochs × 每 epoch 的 batch 数)`）。被 OOM 或掉节点杀掉的训练，
  留下的目录照样 serve 得起来。
- [ ] **按证据选 checkpoint。** serve 加载的是目录里 step *最大*的 `checkpoint_step_<N>.safetensors`，而
  `training.keep_last_k_checkpoints`（默认 1）通常让它成为唯一的一个。读 `metrics.jsonl` 里的 `action_eval` 行：某个更早的
  step 的 `rel_hold@<k>` 明显更好时，那份权重已经被删了。把这件事告诉用户，由用户在"就用最后一步"和"设好
  `training.save_steps`、`keep_last_k_checkpoints` 重训"之间选（[预算](post_train_zh.md#用用户的数据后训练)）。
- [ ] 用 `--checkpoint-file` 按文件名 serve，并把这个名字写进汇报：往同一个目录里再训一次或者续训，"最新"就变了。
- [ ] 目录里 `config.yaml`、checkpoint、`normalization_stats.safetensors` 和 `cognition_sys1_processor/` 齐全，
  且 `config.yaml` 里的 embodiment 就是为这台机器人写的那个。
- [ ] 目录里也有 `deploy_info.json`（训练时写出；旧的 run 在训练机上用 `apexio-peraction data export-deploy-info` 补上），这样服务端的 `/info`
  会报出 `data`，机器人那一侧不需要数据集的副本。
- [ ] `apexio-peraction serve core --checkpoint-dir RUN_DIR --checkpoint-file ...` 起得来，握手返回的 `layout` 和 `cameras` 与该 embodiment 一致。

### 2. 离线，用一段录制的 episode

serve 这个 checkpoint，按机器人客户端将来发送的方式回放一段留出的 episode（run 没训练过的那种：拿它的
`data.data_root` 和 episode 与回放用的数据集对比；训练过的要写明，那样数字会偏乐观）：按视频原尺寸发帧（客户端会缩放时，用
`--client-resize` 先缩），发原始 state 和该 episode 的指令，先发一次 `reset`，然后每个 chunk 发一个 `obs`；帧 `t` 的 chunk 里
第 `k` 个动作，与录制数据的 `action[t + step * (k + 1) - 1]` 对比。在有数据集的机器上运行，并先停掉机器人客户端（服务端一次只服
务一个客户端）：

```bash
python tools/evaluate_open_loop.py --server HOST:PORT --data-root DATASET --episode N --out open_loop/ \
    [--camera cam.yaml --field l_hand_pose_root]          # 投影图：见下面"把预测路径投影到图像上"
```

它按动作字段打印 chunk 的误差、保持上一个录制动作不动的误差及二者的比值，并给出每个夹爪在录制里和在 chunk 里越过 0.5 的时刻；
`open_loop/` 里留下 `report.json`、各个 chunk 和投影图，供汇报使用。

做投影图时，挑一段固定相机看得到手的 episode（G2 的头部相机看不到在水槽前缘的手）：`evaluate_open_loop.py` 会打印有多少张图一个
路径点都没画出来。

通过标准：在这段 episode 里有运动的每个字段，比值都明显小于 1；夹爪闭合、张开的时刻与录制相差不过几步；
[投影图](#把预测路径投影到图像上)上预测的手部路径和录制的手部路径去往同一个地方。比值接近 1 说明策略在原地不动；某个字段整体
偏移、缩放或镜像，说明单位、顺序、坐标系或夹爪方向有错（[路线 D](post_train_zh.md#d-在新机器人上后训练)）。在这一阶段失败的，是
模型、数据或部署侧预处理的问题，上机解决不了。

### 3. 不接策略，检查指令通路

在策略进入回路之前：这一阶段不需要服务端，而且指令通路本身没验证过时，第 4 阶段记下来的动作什么也说明不了。先过
**STOP (publish)**：第 1、2 阶段已通过、机器人处于安全位姿、谁守着急停。然后：`--hold`（机器人保持不动），通过同一个话题、
同样的单位手动让夹爪张开再闭合，测试急停话题（ROS 客户端的第 6 步）。用别的客户端时，通过它的 `apply` 做同样三件事。

### 4. 接实时观测，不发布指令

机器人客户端空跑（ROS 客户端设 `dry_run: true`，即它的第 7 步；`minimal_loop.py` 则用一个只打日志的 `apply`），机器人静止在
接近演示首帧的起始位姿，场景按第一个任务摆好。连续请求一分钟：

- [ ] 把发出去的帧存下来（ROS 客户端的 `record_frames`）给用户看：每个键下是对的相机、是 RGB、是当前画面（有人在画面里
  挥手，下一帧存图里就能看到）。
- [ ] state 用的是数据的单位且在数据范围内：[归一化](troubleshoot_zh.md#8-归一化)里的 z-score 检查没有 |z| > 3（在别的机器上用
  `tools/inspect_server.py HOST:PORT --check-state state.json`），ROS 客户端第 1 步对照 `/info` 的检查也没有警告。
- [ ] 所有动作都是有限值，夹爪按数据单位在 [0, 1] 内。
- [ ] 每个 chunk 的第一个动作与当前 state 的差，在每个字段上都不超过数据里的单步运动量（q99.9，见 ROS README 第 3 步）。
  跳得更大说明单位、顺序或坐标系有错：停下。
- [ ] 场景不动时，反复请求得到的 chunk 相近。
- [ ] 每次请求带的都是确认过的指令：客户端实际发送的 prompt（它的配置，或一行日志）与某条训练原文逐字节一致
  （`tools/inspect_server.py HOST:PORT --check-instruction "TEXT"` 会指出每个形近字符）。
- [ ] 把预测的手部路径[投影](#把预测路径投影到图像上)到实时头部画面上：场景不动时取几个 chunk，有人挪动物体后再取几个；路径
  朝着任务里的物体去，并跟着物体变。路径不理会物体在哪，说明策略看到的和训练时不一样（相机、裁剪、颜色，或起始状态在数据
  分布之外）。
- [ ] 延迟放得进 chunk（[时序与 chunk 执行](troubleshoot_zh.md#4-时序与-chunk-执行)）。

### 5. 第一次动

**STOP (first motion)。** 策略驱动机器人之前，在一条消息里把下面这些给用户看，然后等用户回答：

* 将要发送的指令，用 `repr` 打印，旁边放上它所抄自的训练原文（`/info` 的 `data.instructions`，或 `meta/tasks.parquet`）；
* 实时头部画面，旁边放上该指令某段演示的首帧（`/info` 的 `data.frames`）：场景相同，机器人起始位姿相近；
* 第 4 阶段的投影图（chunk 的路径和夹爪，浅蓝色的"现在的手"盖在真实夹爪上），场景不动时的和挪动物体后的，并问用户：这个任务里
  手应该往这里去、这样转、在这里闭合吗？
* 第 4 阶段的数字：每个字段第一个动作的跳变与数据单步 q99.9 的对比、state 的 z-score、延迟。

做不出来的投影图汇报为没跑，并写明缺什么（内参、外参、正运动学）；由用户针对这个缺口明确决定。路径没有朝着物体去，这个停顿点
的答案就是"不行"：回到第 2 阶段和[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)，而不是上机。

用户同意后，机器人自身限位打开、有人守着急停：serial 模式，设好客户端的单步 `limits`（约为数据单步 q99.9 的 1.5 倍），用确认
过的指令，只跑几个 chunk，然后停下（ROS 客户端没有步数上限：由守急停的人或 Ctrl+C 结束）。下一次运行之前，把下发的和实测的
画出来对比（[三曲线诊断](troubleshoot_zh.md#2-三曲线诊断)：`examples/clients/ros/report.py rec.jsonl --config CONFIG.yaml --out
report/`）：手臂跟上了指令，指令就是 chunk 本身。然后 serial 跑完整个任务，再带
着 serial 的结果过 **STOP (publish)**，然后切 parallel（ROS 客户端的第 8、9 步）。换一条指令，也要先单独空跑、做投影图并过
**STOP (first motion)**，再让它驱动机器人。

### 把预测路径投影到图像上

一张图就能看出 chunk 是不是往任务需要的地方去，顺带检查了位姿的坐标系。位姿字段的每个动作，前三维是 xyz，是绝对量，坐标系
与同名的 state 字段相同（服务端会用请求里的 state 合成 `relative` 字段）。需要一个固定相机的内参 `K`、`dist`，以及从该
坐标系到相机光学坐标系的 4x4 变换 `T_cam_base`。用户通常两样都不知道：不要问用户要，自己找。按下面的顺序，取第一个可行的：

* **内参。**
  1. 从驱动或设备读：ROS 的 `camera_info`（`k`、`d`；全为 0 表示没标定过）、RealSense 的 `rs-enumerate-devices -c`、厂商
     SDK 给出的相机参数。
  2. 由相机型号和数据手册上该型号在当前工作模式下的视场角推算（`render_action_overlay.py camera --fov`，`dist` 取 0）。型号先自己查（`lsusb`、
     `v4l2-ctl --list-devices`、驱动节点的名字），查不到再问用户（拍一张标签照片就行）。这是标称值：汇报时要说明。

  `K` 只对应一个分辨率：同宽高比、尺寸为 `w x h` 的帧，`fx`、`cx` 乘 `w / W`，`fy`、`cy` 乘 `h / H`。宽高比不同就是裁剪过，
  `cx`、`cy` 也要跟着平移。
* **外参。**
  1. 机器人的 URDF 里有这台相机时，从 TF 读：`tf2_echo <camera>_optical_frame base_link`（ROS 1：`tf_echo`）。
  2. 从 URDF 或厂商的安装图纸读。
  3. 用机器人自己的画面估计（`render_action_overlay.py fit`）。从数据集或实时画面里挑 6 到 10 帧，手在画面里的位置和远近各不相同；在每帧
     里标出手的工具点，把标好的帧给用户看，请用户确认标得对不对。3D 点就是这些帧里实测的手部位姿（`points.json` 可以直接给
     9 维位姿，工具按 `tcp` 移到工具点）。重投影误差只有几个像素（拟合时没用到的帧上也是，工具两样都打印），对这项检查就够了。
     拟合要先有 `K`：标点挤在画面一角时，分不清是镜头更广还是相机更远（G2 头部相机上，30 cm 范围内的 12 个标点，视场角从 60
     度到 90 度都能拟合到 2 px 以内），所以标点要铺开到整个画面，并把拟合打印的相机位置和 URDF 对一下。

* **场景和夹爪**（可选，写在同一个相机文件里）：`table_z` 是桌面在位姿坐标系里的高度（手碰到桌面时实测的 z），画阴影和竖线用；
  夹爪的 `approach` 轴（指向物体的那根工具轴）、`jaw` 轴（手指张开的方向）、`max_open`（米）和 `tcp`（米，指尖中间那一点沿
  `approach` 离位姿原点多远：位姿就是这一点时为 0，手腕或法兰位姿约等于夹爪长度），从机器人的 URDF 或工具坐标系里读，再用下面
  的校验确认。

剩下的由 `tools/render_action_overlay.py` 完成（文件格式见它的 docstring）：

```bash
python tools/render_action_overlay.py camera --size 640 480 --fov 87 58 --tf X Y Z QX QY QZ QW \
    --table-z 0.75 --approach z --jaw y --max-open 0.08 --tcp 0 --out cam.yaml      # 或 --intrinsics FX FY CX CY
python tools/render_action_overlay.py fit --camera cam.yaml --points points.json      # 没有 TF：用标好的帧估计 T_cam_base
python tools/render_action_overlay.py draw --camera cam.yaml --image head.jpg --paths paths.json --out overlay.png
python tools/render_action_overlay.py record --camera cam.yaml --record rec.jsonl --frames frames/ --info SERVER_HOST:8848 \
    --field l_hand_pose_root --gripper l_hand_pose_root=l_aperture --out overlays/   # 一次运行，每个 chunk 一张图
```

chunk 按 2.5D 画：沿工具点的一根管子，从 chunk 开始的紫色渐变到结束的黄色，越远越细；沿管子按画面间距放上简化的夹爪（柄、掌、
两根手指），显示每一处怎么转、开合多少，逐渐变实，最后一个画实；桌面上有路径的阴影和到桌面的虚线（高度）。请求时实测的手画成
浅蓝色夹爪。`record` 还会把它之前的三段 chunk 淡化画出，每段在实测的手处画一个点：淡化的尾巴偏离下一段的起点，就是 chunk 衔接
处的跳变。`tools/evaluate_open_loop.py --camera` 在预测旁边用绿色画出录制，同一步之间连虚线并标出毫米数（第 2 阶段）。

先验证投影本身：浅蓝色夹爪是按实测位姿画的，所以它必须盖住图里真实的夹爪，手指对手指、朝向一致。`evaluate_open_loop.py` 和
`render_action_overlay.py` 会打印有多少张图里一个路径点都没落进画面；一张都没画出路径时，这些投影图什么都没检查到（外参、位姿坐标系或
字段错了，或者手不在这个相机的视野里）：这项检查要报失败。复用以前运行留下的相机文件或标点时，要写明出处，并把标好的帧
重新给用户看。整体偏了一截，说明变换或坐标系
错了；转了个角度或镜像，说明 `approach` / `jaw` 轴或旋转约定错了；先修好再看预测路径。用标称内参
时，靠近画面边缘偏几个像素是镜头畸变，不是坐标系的问题。关节字段的
手部位置要对每个预测关节向量做正运动学：机器人的 URDF（ROS：`robot_description` 参数）配一个已安装的运动学库、厂商 SDK 的
FK，或 MoveIt 的 `compute_fk` 服务。这些都没有时，第 2、4 阶段仍做数值检查，并汇报投影图没跑。投影到固定相机上：腕部相机会
跟着手动。

每个 chunk 画在它的请求所依据的那一帧上。离线（第 2 阶段）就是该 episode 的第 `t` 帧。实时运行 ROS 客户端时设好 `record:` 和
`record_frames:`：record 里每个 chunk 行都写明了发出请求时的 step（`requested`），`record_frames` 里存着那一步按原样发出去的
图像（`<step>_<camera>.jpg`），`render_action_overlay.py record` 就是按这个配对的。用 `backend: control` 时，hub 的录制里两样都有
（`policy.output`、`obs.image.<cam>`，后者缩到了 `recording.image_long_side`：`camera_at` 会按它缩放 `K`）。

