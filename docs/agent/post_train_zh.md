# 用用户的数据后训练

[English](post_train.md)

后训练 PerAction 的 agent 指引：真机演示数据走路线 D，RoboTwin 数据走路线 C。先读 [AGENT_README](README_zh.md)：它的
操作规则和停顿点在这里同样成立，下面每个 **STOP (名字)** 都是其中之一。训练产出的离线检查是
[机器人动之前](deploy_zh.md#机器人动之前)的第 1、2 阶段；部署它见[部署到机器人](deploy_zh.md)。

## 阶段

共八个阶段，每个阶段以一份[阶段报告](README_zh.md#阶段和阶段报告)结束，用户确认后才开始下一个。"第 N 步"指
[确认意图](#确认意图)里的步骤。路线 C（RoboTwin）跳过第 3、4 阶段：它的 embodiment 已经有了，`examples/benchmarks/robotwin/convert_to_lerobot.py`
负责转换。阶段里点名的工具打印的就是该阶段报告要的东西；直接运行它们，不要自己重写。

1. **摸底和方案。** 第 1、2、6、7 步（`tools/check_data.py inventory PATH`、`du -sh`、`nvidia-smi`、`nproc`）。报告：数据的
   格式（是否 LeRobot v3，不是的话是什么）、大小和所在的盘（本地盘还是网络挂载）、episode 数、每个 episode 的帧数、帧率；每个
   相机的存储尺寸、编码格式、关键帧间隔和解码速度，以及它们合起来的解码代价（第 2 步）；权重的路径；GPU、CPU 核数和剩余磁盘。
   停在 **STOP (plan)**。
2. **选字段。** 第 3 步，依据清单里的信号。报告：源数据里的每一路信号及其形状、频率、范围和建议的角色；建议的任务和 episode。停
   在 **STOP (fields)**。
3. **约定和槽位。** 第 4 步，[路线 D](#d-在新机器人上后训练) 第 2、3 步。报告：字段表（维度、单位、范围、夹爪方向、坐标系、
   旋转表示、每个动作是什么：指令及其超前量，还是下一时刻的状态、静止帧占比），以及 pose100 槽位表（对草拟的 yaml 跑
   `tools/check_data.py slots --embodiment E`）。停在 **STOP (mapping)**；
   embodiment 在它之后再写。
4. **转一个样本。** 用第 5 步转一两个 episode；数据已经是 LeRobot v3 时跳过。报告：第 5 步的每项检查在样本上的实测值（数量、
   每个视频的帧数、随机帧上的数值、并排存图的路径、指令的字节），以及推算到整个数据集的时间和大小。停在 **STOP (long run)**，
   等用户同意转换整个数据集。
5. **整个数据集。** 转换、再跑一遍第 5 步的检查、路线 D 必测项里关于数据的各项（`tools/check_data.py check DATASET
   --embodiment E --stats S --frames-out frames/`），以及 `data stats`。报告：与源数据对比的
   数量、上述每一项的实测值（维度之和、夹爪范围、`fps / 15`、rot6d 的两列、每个相机解码的一帧、统计量里的离群值），以及
   `data stats` 打印的最小 std。
6. **debug 运行。** `checkpoint init`、第 8、9 步、一次带 `training.input_timing_steps=20` 的 `training.debug=true` 运行，
   并把它的 checkpoint serve 一次。报告：100 维里继承了几维（这些维上 init 与预训练逐值相等：`tools/check_data.py slots
   --embodiment E --init INIT --pretrained $PRE/model.safetensors`）、debug 运行的 loss、输入耗时（`<run>/input_timing/rank0.json` 里每步的
   `data_sec` 对比 `compute_sec`，前几行是热身：`data_sec` 接近或超过 `compute_sec`，说明 GPU 在等解码，见第 2 步）、它的
   checkpoint 的握手、run 目录里的 `deploy_info.json`（指令数、首帧数；没写出时报那条警告），以及建议的预算：全局 batch、
   学习率、epoch、预计小时数（预算的步数乘以 `<run>/metrics.jsonl` 里第 20 步那条记录的 `sec_per_step`）、`save_steps`、
   `keep_last_k_checkpoints`、磁盘。GPU 在等时，一并给出选项：CPU 还有空闲核时调大 `training.dataset_num_workers`（每卡 8）、
   把数据放到本地盘，或者把视频转小（第 5 步）。停在 **STOP (long run)**。
7. **正式长跑。** [路线 C](#c-在-robotwin-上后训练) 第 4 步或路线 D 第 6 步。报告（提前停下时也要报）：最后一步与预算的对比、
   loss、各次评测的 `rel_hold@<k>` 和指令互换比值、保留下来的 checkpoint。
8. **验收产出。** [第 1、2 阶段](deploy_zh.md#机器人动之前)（对一段留出的 episode 跑 `tools/evaluate_open_loop.py`）。报告：同部署指引的
   第 2 阶段。部署它从 [部署到机器人](deploy_zh.md)的第 1 阶段开始。

## 确认意图

一轮一轮地问，直到路线、它需要的每一项输入以及它的停顿点都确定；确认意图的终点是 **STOP (plan)**。标了 **STOP** 的步骤到了
那一步再带着证据问，不要一开始就全问。

1. **数据是哪台机器人采的，模型要在哪里跑？** RoboTwin：路线 C，再接 B。真机：路线 D，再
   接[部署到机器人](deploy_zh.md#部署到机器人)。要数据路径。
2. **格式和数据量。** 先自己看。LeRobot v3 指的是读取器要打开的这套目录结构：`meta/info.json`、`meta/tasks.parquet`、
   `meta/episodes/chunk-*/file-*.parquet`、`data/chunk-*/file-*.parquet` 和 `videos/<key>/chunk-*/file-*.mp4`（由 LeRobot
   自己写出时，`codebase_version` 是 v3.x）。其他格式都要转换：RoboTwin 的 HDF5（已有 `examples/benchmarks/robotwin/convert_to_lerobot.py`）、
   老版本 LeRobot（v2.x 有 `meta/episodes.jsonl`，每个 episode 一个 `episode_*.parquet`；LeRobot 自带 v2.1 到 v3.0 的转换器）、
   rosbag、用户自定义的 HDF5 或目录。量一下数据：`du -sh`、episode 数、每个 episode 的帧数、相机及分辨率、存的是原始帧还是
   已经是视频（`ros2 bag info` / `rosbag info`、`h5ls -r`）。尽早告诉用户：数据还不是 LeRobot v3、它有多大，以及怎么转换会在
   第 5 步对样本计时之后再定。

   **解码代价。** 训练在 CPU 上按视频的存储尺寸解码，解出来的大部分又扔掉：默认的 dataloader 每个样本、每个相机取相隔 1 秒的
   两帧，从第一帧之前的关键帧一直解到第二帧，约 `fps + keyframe_interval / 2` 帧，再把这两帧缩到 256x192（`fit_image`）。
   所以代价随每帧像素数（1920x1080 是 256x192 的 42 倍）、帧率、关键帧间隔和相机数一起涨。`inventory` 对每路视频打印
   `codec`、存储尺寸 `size`、`keyframe_interval` 和 `decode_fps`（这台机器上一个训练解码器每秒解出的帧数）；一个 DataLoader
   worker 每秒最多交出约 `1 / sum((fps + keyframe_interval / 2) / decode_fps)` 个样本（对各相机求和），每张卡有
   `training.dataset_num_workers`（8）个 worker，前提是 CPU 核够用。某个相机的存储尺寸超过 640x480（模型看到的像素的 6 倍
   以上），或关键帧间隔超过 `2 x fps`（x264 和 x265 默认是 250）时，带着这些数字告诉用户：训练可能要等解码，而这在转换时
   顺手解决最省事（第 5 步）。到底等不等，在 debug 运行里实测（第 6 阶段）。数据在网络盘上时，读盘也会加进等待。
3. **STOP (fields)：和用户一起选字段。** 原始数据里的东西通常比模型该拿到的多：关节速度和力矩、深度流、主臂和从臂各一份、部署时
   不会装在机器人上的相机、标志位和时间戳。把源数据里的每一路信号都列出来（每个 HDF5 dataset、bag 话题、parquet 列或向量里的
   一段维度、视频键），写明形状、频率、范围，以及建议的角色——state、action、相机或丢弃——每行附理由。推荐：任务需要、且
   机器人能实时上报和执行的，通常是手部位姿（或关节）和夹爪，任务要动躯干或底盘时再加上它们；相机选一直装在机器人上的那几路；
   其余默认丢弃，除非用户要。在实测值旁边找发给机器人的东西（遥操作或主臂的目标、控制器的设定值或 `command` 话题），有的话就
   建议把它作为对应字段的 action：它就是策略将来要发的东西，并且比实测状态超前控制器的延迟，否则这段延迟要由部署来补
   （[时序](troubleshoot_zh.md#4-时序与-chunk-执行)）。能不能用在第 4 步判断；没有的话，action 用下一时刻的状态。
   每个 state 字段都要 robot client 实时按同样的单位提供，每个 action 字段都要它下发，每个相机都多
   一路跨网的图像流（[哪一层跑在哪台机器](deploy_zh.md#哪一层跑在哪台机器)），训练时每个样本也多解一路视频（第 2 步）。
   episode 也一样问：用哪些任务，失败、中断或标定用的
   episode 要不要。数据已经是 LeRobot v3 时：相机不写进 `cameras` 就是丢弃；state 字段放进 `masked_state`（归一化后置零，模型读
   不到）； action 字段只能重写数据才能去掉。用户同意之前，最多转一两个样本 episode，也不写 embodiment。
4. **STOP (mapping)：选中字段的约定。** 从数据本身起草字段表（路线 D 的检查项）：每个维度在数据里有名字就写名字，以及它的范围和
   可能的单位；夹爪及其范围；相机及其分辨率；帧率；每个动作是什么；静止帧占比；指令。指令能用，是指在用它转换的样本上
   （`tools/check_data.py check` 的 "action source"）：它覆盖整个 episode，频率不低于状态，有采集时间戳，没有断档（遥操作松开、
   话题掉线）；它和状态在同一坐标系、同一单位，或者只差一个已知的换算；做过最佳时移之后，在自由运动中它和实测状态贴得很近（接触和
   夹爪抓住物体时除外），而且各 episode 的时移稳定。不能用（时移后仍有残差、带偏移、在工作空间边缘被截断、超前量飘忽）：这个字段
   用下一时刻的状态，并说明原因。给用户看，只问数据回答不了的：没有名字的维度是什么、每个夹爪往哪边是闭合、每个相机装在哪、位姿的坐标系和旋转表示、`action` 是目标值还是增量。用户
   同意后再写 embodiment。转换器按这张表的顺序和单位写数据（夹爪缩放到 [0, 1]，旋转写成 rot6d）。这张字段表还要再对
  一版 pose100 槽位：哪些维度继承预训练权重、哪些从零学、哪些可以丢掉或换槽位，和字段表一起让用户确认（路线 D 第 3 步）。
5. **转换**（第 2 步判断需要转换时）。以 `examples/benchmarks/robotwin/convert_to_lerobot.py` 为模板写转换器，只转选中的字段（问用户数据是什么
   程序录的，要它的文档），先转一两个 episode，计时，让它们通过下面的检查，再推算整个数据集需要的时间和输出大小：
   * **数据量小**（在这台机器上约一小时内能转完，且剩余磁盘放得下，看 `df -h`）：**STOP (long run)**，问用户要不要现在全部
     转换。用户同意后转换，再对整个数据集重跑一遍检查。
   * **数据量大**：**STOP (long run)**：告诉用户训练前必须先把整个数据集转成 LeRobot v3，附上估算，并给出选项：用户在数据所在的
     机器上运行这个已检查过的转换器（推荐；模板的布局是每个 episode、每个相机一个视频文件，可以按 episode 并行编码），你在这里后
     台跑，或者先转一个子集。转好的子集可以先跑 debug；统计量要在整个数据集上重新算。

   检查项：episode 数和帧数与源数据一致；每个视频的帧数等于它所在 episode 的 `length`；随机抽几帧，state 和 action 按字段表
   换算后与源数据的值相同；每个相机解码一帧，和源数据的同一帧并排存图，确认是同一个相机、是 RGB；`meta/tasks.parquet` 里的
   指令与源数据逐字节一致；然后是路线 D 的检查和 `data stats`。

   **尺寸和关键帧。** 存储尺寸和关键帧间隔由转换器决定，不多花一遍转换，所以第 2 步标出问题时，写转换器之前带着解码代价问
   用户：保持录制尺寸，还是把视频写小、用短的关键帧间隔。标出问题时推荐：每个相机保持宽高比（训练和部署都先中心裁成 4:3，
   宽高比变了视野就变了）；尺寸裁成 4:3 后比 256x192 留些余量（1280x720 或 1920x1080 转成 640x360）；关键帧间隔不超过
   `fps` 帧（模板用 `g` 8）。数据已经是 LeRobot v3 时，这要重新编码到一个新目录：**STOP (long run)**，以 debug 运行的输入
   耗时为证据（第 6 阶段）；覆盖用户的原数据属于 **STOP (destructive)**。部署端什么都不用变：相机保持录制时的模式，服务端
   会缩放收到的图（[观测必须和数据一样](troubleshoot_zh.md#5-观测必须和数据一样)）；这时 `/info` 里的 `video_size` 是存储
   尺寸，不是相机的，内参按实际使用的那一帧的尺寸缩放（[把预测路径投影到图像上](deploy_zh.md#把预测路径投影到图像上)）。
6. **权重。** 预训练目录：用已发布的（问用哪个尺寸和哪个 Cognition-Sys1，见[外部资产](README_zh.md#外部资产)），
   `train --config-dir` 要先用 `hf download <repo_id> --local-dir <dir>` 拷到本地；或者用户给的本地路径。以及它的模型
   配置写明的那几个编码器（hub id 第一次使用时下载，DINOv3 要先用已获批准的账号 `hf auth login`）。
7. **算力。** GPU 和节点数（自己查 `nvidia-smi`）、CPU 核数（`nproc`：视频在它们上面解码，第 2 步）、环境
   （`scripts/setup_env.sh` 还是用户自己的）、输出要用的磁盘。`*-hy05` 权重的 Cognition-Sys1（3.8B 参数）跟着一起训，
   它的 fp32 权重、梯度和 AdamW 状态就要约 61 GB，所以单张 64 GB 卡无论 batch 多小都会显存不足；用 `hsdp_zero2` 跨 2 张
   或更多卡分片（2 × 64 GB：`nano` / `s-hy05` 用 `batch_size=4`；8 × 64 GB：`m-hy05` 用默认 8，每卡 42 GB）。RynnBrain
   和 UMT5 的权重单卡放得下。
8. **预算。** 默认 `min(35000 steps, 10 epochs)`（`training.max_steps=35000`、`training.num_epochs=10`，先到者结束；
   RoboTwin 为 50 epoch 且不设 step 上限）、是否用 swanlab、验证集（数据少时调小
   `data.val_every`）。推荐用包里的默认值：全局 batch 64（8 卡 × `training.batch_size=8`）、
   `training.learning_rate=3.5e-5`；全局 batch 变小时按 `5e-5 * sqrt(batch / 128)` 缩放。`training.max_steps` 保持 35000。
9. **这次训练留下什么。** `training.save_steps`（10000）和 `training.keep_last_k_checkpoints`（1）通常让最后一步成为唯一的
   checkpoint，而 `metrics.jsonl` 会留下每一步的动作评测：某个更早的 step 评测更好时，它看得见却部署不了，只能重训。
   这件事要在长跑之前问，不是跑完再说：是用默认值，还是调小 `save_steps`、调大 `keep_last_k_checkpoints`，好按 `rel_hold`
   来选（[机器人动之前](deploy_zh.md#机器人动之前)的第 1 阶段）——每多留一个 checkpoint 就是多一整份权重的磁盘占用。

终点是路线 C 或 D：先跑 debug，然后 **STOP (long run)**，带上 debug 的结果和第 8、9 步的预算，再正式长跑；之后做产出验收
和开环检查（[机器人动之前](deploy_zh.md#机器人动之前)的第 1、2 阶段），再进入部署的问题。

## C. 在 RoboTwin 上后训练

准绳：[packages/apexio-peraction/README.md](../../packages/apexio-peraction/README.md#post-train-robotwin-example)。

**需要**：GPU（示例为每节点 8 卡）、`[train]` 额外依赖、RoboTwin 2.0 的 HDF5 演示数据（或 XPolicyLab 导出的 LeRobot 数据），
以及[外部资产](README_zh.md#外部资产)里的：预训练目录（它的模型配置写明了需要的 cognition_sys1、DINOv3 和
Qwen3-Embedding）。

1. `python examples/benchmarks/robotwin/convert_to_lerobot.py ROBOTWIN_HDF5_ROOT DATA [--tasks ...] [--episodes N]`。它保留每一帧（不裁空闲段），
   适合冒烟用的小数据集；如果用户要转换整个发布数据做正式训练，要告诉用户这一点，这是一个 **STOP (long run)**。
2. `apexio-peraction data stats --embodiment robotwin_joint14 --data-root DATA --stats-out stats.safetensors`。
3. `apexio-peraction checkpoint init $PRE/model.safetensors init.safetensors --embodiment robotwin_joint14`。
4. `torchrun ... -m apexio_peraction.cli train --config-dir $PRE model=$M embodiment=robotwin_joint14 data=robotwin ...`，带上包
   README 里的全部覆盖项，包括 `'training.init_weights_new_prefixes=[readout.]'`。RoboTwin 跑 `training.num_epochs=50 training.max_steps=null`（其他
   body 默认 `min(35000 steps, 10 epochs)`）。先带 `training.debug=true` 跑一次，然后 **STOP (long run)**，带上它的结果，再
   正式跑。

**完成标准**：`training.output_path`（默认 `outputs/peraction/`）下出现一个 run 目录，内含 `config.yaml`、
`checkpoint_step_<N>.safetensors`、`normalization_stats.safetensors`，以及 VLM 版 Cognition-Sys1（不含 UMT5）的
`cognition_sys1_processor/`；然后
用[路线 B](robotwin_eval_zh.md#b-robotwin-闭环评测) 评测它。

### Review

易错点：

* `train` 没带 `--config-dir $PRE model=$M`，或 `checkpoint init --model` 指向了别的模型配置（两者都必须是预训练目录里的那
  份），或漏了 `init_weights_new_prefixes`：权重严格加载，缺键或多键都会让训练停下。
* 统计量文件来自另一个数据集或另一个 embodiment。
* `training.batch_size` 是每张卡的：全局 batch = `batch_size` × 卡数 × `gradient_accumulation_steps`（默认 8 × 8 = 64）。
* `num_epochs` 和 `max_steps` 都为 null 会报错。默认预算是 `min(35000 steps, 10 epochs)`（`max_steps=35000`、
  `num_epochs=10`，先到者结束；`max_steps` 按 batch 计数），全局 64 时 `learning_rate=3.5e-5`；RoboTwin 是
  `num_epochs=50 max_steps=null`；全局 batch 变小按 `5e-5 * sqrt(batch / 128)` 缩放。
* swanlab 默认关闭。`project.swanlab.project=NAME` 打开它（主机要先 `swanlab login`）；`<run>/metrics.jsonl` 无论如何都会写。
* 多节点时每个节点都要带 torchrun 的 `--nnodes` / `--node_rank` / `--master_addr`，从同一个工作目录启动；
  `training.output_path` 要放在所有节点以同一路径挂载的同一个文件系统上：可续训状态由各 rank 各写一部分，续训时再各自读回。
  有节点看不到 run 目录时，训练在开始时就停下（`ranks [...] do not see .../config.yaml`）。Hydra 自己的
  `outputs/<日期>/<时间>_node<N>/` 只放这次启动的日志（每个节点、每个启动秒一个目录，每行带 `[rank N]`），run 本身在
  `training.output_path` 下。
* `checkpoint init` 生成的 `init.safetensors` 记录了预训练目录的路径（processor 和自带的编码器从那里读）：训练机看不到这个
  路径时训练会停下（`was sliced from ..., which is gone`）。在训练机上做切片。

必测项：

- [ ] 转换器最后一行（`wrote DATA: N episodes, F frames, I instructions`）与所选任务和 episode 数一致，且每个 episode
  都有 `instructions.json`。
- [ ] 在一个转换后的 episode 上，数值上 `action[t] == state[t + 1]` 成立。
- [ ] 正式长跑前，先跑一次 `training.debug=true`（20 步，第 10 步存 checkpoint），跑完并能 serve 它的 checkpoint。
- [ ] `<run>/metrics.jsonl` 里的 loss 在前几百步下降。
- [ ] 有验证集（`data.val_every`，0 表示关闭）并设 `training.eval_steps=N` 时，训练中的动作评测报告的 `rel_hold@<k>`
  小于 1（比原地不动强）。开 `training.action_eval.instruction_swap=true` 时，`eval_action_swap_ratio@<k>` 明显大于 1
  （接近 1 说明策略不看指令，多任务套件会因此大幅掉分）。
- [ ] run 目录里三个文件齐全，`config.yaml` 的 embodiment 是 `robotwin_joint14`，serve 后握手报告 `action_dim` 14、
  `state_dim` 14 和三个相机。

## D. 在新机器人上后训练

准绳：[packages/apexio-peraction/README.md](../../packages/apexio-peraction/README.md#a-new-robot) 和
[docs/architecture/peraction.md](../architecture/peraction.md#the-100-d-whole-body-slot-layout-pose100)。不改代码：新机器人就是三个
yaml 文件。

**需要**：机器人的演示数据；向用户确认模型用哪些信号和相机（在停顿点上选定，[后训练](#用用户的数据后训练)第 3 步）、每个
state / action 维度的含义、单位和顺序，夹爪方向，以及相机。另需路线 C 的资产。

1. **数据**：LeRobot v3，含 `observation.state`、`action`，每个相机一路视频。每个字段上，录下了并且能用的话
   （[确认意图](#确认意图)第 4 步），`action[t]` 是 `t` 时刻发给机器人的指令，否则是下一时刻的状态，`action[t] == state[t + 1]`。
   需要时写一个转换器，只转 **STOP (fields)** 选中的字段，以 `examples/benchmarks/robotwin/convert_to_lerobot.py` 为模板。每个动作相对状态的超前量随
   run 一起带到部署（`/info` 的 `data.action_lead_s`）。
2. **Embodiment** `apexio_peraction/configs/embodiment/<name>.yaml`（文件名就是它的 `name`），在 **STOP (mapping)** 之后
   写。**真机最好用末端位姿（eef，复制 `agibot_g2_eef.yaml`）， RoboTwin 用关节空间（joint，复制 `robotwin_joint14.yaml`）：这个组合是比较好的配置**——eef
   是“当前手部坐标系下的手部位姿”，能吸收演示平台与实际上机机器人之间的标定和运动学差异；joint 是 RoboTwin 的演示数据和
   `--action-type joint` 评测使用的空间，换掉就没法和公开数字对比。真机不要习惯性退回原始关节，benchmark 也不要改成 eef。只有关
   节数据的机器人，先用正运动学换出手部位姿再后训练。填写：
   * `state` / `action`：按向量顺序写 `[name, dim, kind]`。位姿是 9 维 xyz + rot6d。kind 取值：
     `pose aperture wrench se2 vel joint other`。
   * `grippers`（1 维动作字段）；录制成 0 张开 .. 1 闭合的那些写进 `invert`，让所有夹爪都是 1 张开 .. 0 闭合。
   * `relative`：动作在当前手部坐标系下表达的位姿字段。关节保持绝对量。
   * `pretrain_slots`：把每个字段映射到 pose100 槽位（`left_arm_joints`、`left_eef_pose`、`left_gripper`、`left_dex_hand`、`right_*`、`torso_joints`、`torso_lift`、
     `head_joints`、`mobile_base`、`head_pose`、`head_imu`）。维度更短的关节字段占用槽位的前几维。没映射的字段从零开始。
   * `cameras`：`video`（LeRobot 视频键），腕部相机那样做 2x2 合并时写 `merge: true`，写
     `pretrain: head | left_wrist | right_wrist` 可保留该相机的预训练权重。任意相机组合都可以，只有头部相机也行。
3. **STOP (mapping)：维度表，哪些维度进模型、各自继承 pose100 的哪几维，写 `pretrain_slots` 之前**。只把 yaml 写对
   不够：`pretrain_slots` 决定哪几维从预训练权重起步、哪几维从零学，写错了训练照样跑完，只是把先验变成噪声。pose100 的
   布局（`train/pretrain_slicing.py` 的 `SLOTS`）：每侧基址左 0 / 右 40，joints +0:7、xyz +7:10、rot6d +10:16、
   aperture +16、hand +17:29；torso joints 29:34、torso lift 39:40、head joints 74:77、mobile base 77:80、head pose 80:89、
   head IMU 89:95。
   * **用代码出表，不要手抄**：`tools/check_data.py slots --embodiment E`（基于 `build_slot_map`，它给出 body 维 -> pose100 维）；
     改 `--embodiment` 表就变。
   * 每个字段一行，四列：数据维度 `[start:stop]`、字段、pose100 槽位（具体维）或"无"、继承 / 零列（零行）。
   * 表里点明"零列 / 零行"说的是**初始化来源**，不是不训练：全部 state / action 维都进模型、都会被更新，只是没有预训练
     先验（输出行全零在归一化空间等于该维的数据均值）。
   * **停下来问用户三件事**：哪些维度要**丢掉**（从 `state` / `action` 里删字段，维度总和随之变）；哪些字段要**换槽位**
     （例如 `base_velocity_body -> mobile_base`（77:80）、`torso_pose_root -> head_pose`（80:89），形状对得上就能换）；
     是否接受"不继承、从零学"的那几维。用户点头之后再往下写。
   * 形状必须对得上：9 维 pose 槽（xyz + rot6d）只收 9 维 pose 字段；joint 槽可以比字段长（6 关节占 7 维槽的前 6 维）；
     aperture 是 1 维槽；`mobile_base` 是 3 维槽。其他长度没有槽位，`checkpoint init` 直接报错。
   * 摆证据：`checkpoint init` 之后，`tools/check_data.py slots --embodiment E --init init.safetensors --pretrained
     $PRE/model.safetensors` 检查继承的列 / 行与预训练逐值相等、其余全零，并报出"100 维里继承了 N 维"。
   * 这一步定下就固定：改 `pretrain_slots` 要重跑 `checkpoint init` 并重训，不能中途改。
4. **Model**：预训练目录里的 `model/<name>.yaml`；相机不同时在命令行改 `cognition_sys1.system_prompt`，让它说出机器人的相机。
5. **Data** `configs/data/<robot>.yaml`：`defaults: [base]`（同 `robotwin.yaml`）；机器人有 `relative` 位姿时用
   `defaults: [g2]`，带上它的 `state_aug`。
6. 依次 `data stats`、`checkpoint init --embodiment <name>`，再
   `train --config-dir $PRE model=$M embodiment=<name> data=<robot> ...`，同路线 C；真机后训练用包里的默认值：
   `num_epochs=10` 与 `max_steps=35000`（先到者结束）、每卡 `batch_size=8`、全局 64 时 `learning_rate=3.5e-5`
   （batch 变小按 `5e-5 * sqrt(batch / 128)` 缩放）。先带 `training.debug=true` 跑一次，然后 **STOP (long run)**，带上它的结果，再正式跑。

**完成标准**：训练写出 run 目录，并且 `apexio-peraction serve core --checkpoint-dir RUN_DIR` 握手返回的 `layout` 和 `cameras` 与 embodiment
一致，并且在一个留出的 episode 上通过开环检查（[机器人动之前](deploy_zh.md#机器人动之前)的第 2 阶段）。

### Review

易错点（以下每一条训练都不会报错，但上机会失败）：

* 原始数据里有什么就全转、全训（关节速度、力矩、主臂、部署时不在机器人上的相机）：之后 robot client 要把每一路都实时
  提供出来，否则模型读到的就是占位值（[观测同步](troubleshoot_zh.md#3-观测同步)）。
* 夹爪方向：经过 `invert` 后，每个夹爪都必须是 1 张开 .. 0 闭合。
* 单位：用了度而不是弧度，用了毫米而不是米。
* 位姿用四元数或欧拉角，而不是 9 维 xyz + rot6d（旋转矩阵的前两列）；或者坐标系与用户以为的不同（`agibot_g2_eef.yaml` 的注释演示了
  一次怎么核对）。
* `action` 是增量、和状态不在同一坐标系或单位、是有断档、带偏移或被截断的指令，或者就是状态本身（转换器早了一帧）：
  `check_data` 的 action source 既不是下一时刻的状态，也不是指令。
* 录下了能用的指令，却用了下一时刻的状态：部署时就要补上控制器的整个延迟。
* yaml 里的字段顺序与数据里的向量顺序不同。
* 左右相机或左右臂接反。
* 数据集帧率不是 `target_fps`（15）的整数倍：步长是 `round(fps / 15)` 帧，所以 20 或 25 fps 的数据学到的是 20 Hz 或
  12.5 Hz 的动作，机器人也必须按这个频率执行。
* 数据里的夹爪不在 [0, 1]（米、度、机器人原始量程）：`invert` 是 `1 - x`，部署时还会裁到 [0, 1]。
* 演示开头结尾有长时间静止：机器人学会站着不动。
* yaml 文件不在已安装包的 `configs/` 目录里：`apexio-peraction train` 按名字选择它们。

必测项：

- [ ] 转换超出样本之前，用户已选定 state、action、相机字段和 episode，且 embodiment 里正好是这些。
- [ ] 各字段维度之和等于数据里 `observation.state` 和 `action` 的长度。
- [ ] 每一列夹爪值都在 [0, 1] 内，且 `meta/info.json` 的 `fps` 除以 15 是整数（否则把机器人的控制频率设成它实际对应的频率）。
- [ ] 统计量里每个维度的 `min` / `max` / `q01` / `q99` 没有显示出离群行。
- [ ] `tools/check_data.py check` 的 action source 在每个共有字段上都是 `ok`：下一时刻的状态，或各 episode 超前量稳定的指令
  （它的毫秒数就是采集端控制器的延迟）；用户知道是哪一种。
- [ ] 在一个抓取 episode 里，`invert` 之后夹爪值在张开和闭合之间的变化方向符合预期。
- [ ] 每个 rot6d 位姿的两列都是单位长度且相互正交。
- [ ] 每个相机的 `video` 键在数据集中存在，解码出的一帧看起来正确（RGB、是预期的那个相机）。
- [ ] `pretrain_slots` 覆盖了所有应从预训练权重起步的字段。
- [ ] 维度 -> 槽位对照表给过用户确认：要丢的维度已从 `state` / `action` 删掉，要换的槽位已换；`checkpoint init` 后
      继承的列 / 行与 `$PRE/model.safetensors` 逐值相等，其余全零（报出继承了 100 维里的几维）。
- [ ] 正式长跑前，`data stats` 成功，`training.debug=true` 跑通，再对它的 checkpoint 跑 `apexio-peraction serve core` 成功。
- [ ] debug 运行的输入耗时：热身之后 `data_sec` 明显小于 `compute_sec`，或者用户选择了带着等待训练（第 6 阶段）。
- [ ] 训练中的动作评测（见路线 C）在留出的 episode 上报告的 `rel_hold@<k>` 小于 1。
- [ ] 在留出的 episode 上做开环检查：返回的 chunk 跟得上录制的后续动作。
- [ ] 第一次上机前，已和用户一起过一遍[跑得起来但效果差](troubleshoot_zh.md#跑得起来但效果差)：相机延迟和控制频率现在对齐，比上
  机后再排查省事得多。

