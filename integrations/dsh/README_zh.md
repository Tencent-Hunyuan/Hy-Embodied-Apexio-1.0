# @apexio/dsh

[English](README.md)

一个 [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（DSH）插件，把一个 DSH 会话变成机器人的 Cognition-Sys2：
机器人侧 Cognition-Sys2 网关（[docs/protocols/cognition_sys2_gateway.md](../../docs/protocols/cognition_sys2_gateway.md)）的每个唤醒（wake）连同相机画面，作为一条消息
送进这个会话，会话里的 Agent 用 `apexio_decide` 作答。监督逻辑（任务状态、完成判定、到达停车、卡住检查、丢弃过期决策）
都留在机器人侧；Agent 决定下一个跑哪个技能，从不决定关节怎么动。

## 它做什么

- **连接**：一条 WebSocket 连到 `gatewayUrl`，先发 `hello`（token、`version: 1`、`client_id: dsh:<主机名>/<sessionId>`），
  收到 `welcome` 才算持有租约。断线后按 1、2、5、10、30 秒重连；`busy`（已有别的客户端持有租约）、`unauthorized`
  只记日志并重试。
- **唤醒**：绑定的 Agent 空闲时用 followup 送达，运行中用 steer，全部走一个串行队列；按 `wake_id` 去重，
  `redelivery` 会如实标注。Host 重启后，仍排在会话里的唤醒会再送一次。
- **画面**：`image_url` 的 data URL（PNG、JPEG、WebP、GIF）存进 DSH 附件库，成为图像块；`input_audio` 换成一行文字；
  附件库拒收的画面换成文字说明，唤醒照常送达。
- **取消**：`wake_cancelled` 以一条说明注入（不唤醒 Agent），并关闭当前唤醒。
- **提示词**：`welcome` 里的 `prompt`（协议、站点说明、工具规则）注册为只作用于绑定 Agent 的系统提示词段；
  没有系统提示词服务时，附在第一个唤醒前面。
- **工具**，只注册在绑定的 Agent 上：
  - `apexio_decide`：`action`（`continue reply set_goal resume idle hold complete`）、`skill`、`task`、`message`、
    `review_after_s`（0..300）；`wake_id` 省略时答当前唤醒。
  - `apexio_status`：任务、子任务和控制状态。
  - `apexio_observe`：最新的相机画面，`cams` 可选（如 `["head"]`）。

  工具原样返回网关的 `result`；网关报错时工具以 `code: message` 失败（如 `rejected: unknown skill: ...`），
  Agent 改正后再决策。
- **转发你打的字**（`relayUserMessages`，默认开）：你在绑定会话里亲手输入的消息（来源 `user`），在 Agent 读到时
  经 `instruct` 作为操作员指令发给机器人，随后作为 `user_input` 唤醒回来。插件自己的唤醒、定时任务、子 Agent 的
  提示词都不转发。

## 安装

需要 Node.js 24.9 及以上、DSH `>=0.2.2-rc.1 <0.3.0`（在 0.2.2-rc.1 和 0.2.2-rc.5 上实测过），以及 `dsh plugin`
要用的 `pnpm`（`corepack enable pnpm`）。插件自己没有 npm 依赖，用的是加载它的那份 DSH 的 `@deepseek-ai/*` 包。

```bash
npm install -g @deepseek-ai/dsh@0.2.2-rc.5      # 或上面范围内的任意版本
dsh plugin --profile web add file:/插件的绝对路径/integrations/dsh
```

`file:` 会把目录复制进 profile：改了插件之后要重新执行一次同样的 `add`。Web 界面的 Plugins 页会列出这个 bundle；
也可以让 Agent 用插件管理器工具安装（`install_bundle`，target 填这个目录）。`corepack enable pnpm` 会写进 Node 自己的
`bin`；用 `corepack enable --install-directory DIR pnpm` 并把 `DIR` 加进 `PATH`，就不会写到那里。

启动 profile：`dsh --profile web --host 127.0.0.1 --port 3080 --no-open`（除 `--no-open` 外都是默认值），它会打印带访问
token 的 Web 界面地址。想试一试又不碰自己的 DSH，就让 `dsh plugin` 和 `dsh` 都用临时目录作 `DSH_HOME`（默认 `~/.dsh`）和
`DSH_AGENTS_HOME`（默认 `~/.agents`，DSH 也会读它）。

## 配置

1. **会话。** 给机器人建一个专用会话并取得它的 id（在会话里运行 `echo $DSH_SESSION_ID`）；或者让插件来建：给一个还
   不存在的 `sessionId`（`session-` 加一个 UUID），再把 `workspace` 设成一个目录，插件就在那里建会话，标题为
   "Apexio robot"。`workspace` 为空时插件从不建会话。用一个空目录：绑定的 Agent 是普通的 DSH Agent，在这个工作区里
   有文件和 shell 工具。
2. **插件这一行**，写在 profile 的 `cordis.patch.yml`（`$DSH_HOME/profiles/<profile>/cordis.patch.yml`，`DSH_HOME`
   默认是 `~/.dsh`）里，`config` 要写全：

   ```yaml
   - id: apexio-dsh
     config:
       gatewayUrl: ws://127.0.0.1:9300
       sessionId: <机器人会话的 id>
       relayUserMessages: true
       workspace: ''
   ```

   `sessionId` 为空时插件不连接，只在日志里提示。
3. **模型。** 绑定 Agent 的模型必须能看图（唤醒带相机画面）并且能调用工具。`@deepseek-ai/dsh-llm-pi-ai` 的任何路由
   都可以；密钥放在环境变量或 DSH 的凭据文件里，不写进 patch。以 OpenAI 兼容端点为例：

   ```yaml
   - id: llm-pi-ai
     config:
       providers:
         my-gateway:
           apiKeyEnv: MY_GATEWAY_API_KEY
           api: openai-responses        # Azure OpenAI 的 /openai/v1 在 chat completions 上拒绝「工具 + 推理」
           baseURL: https://HOST/openai/v1
           models:
             - {id: MODEL, input: [text, image]}
   - id: agent-default-model
     config: {provider: my-gateway, model: MODEL}
   ```

   用 gpt-6-astra 时，DSH 带一次工具调用的一轮要 5 到 11 秒：机器人侧的 `cognition_sys2.gateway.decision_timeout_s`（默认 60 秒）
   要远大于最慢的一轮，否则每个唤醒都会超时。

4. **token。** 机器人侧从 `APEXIO_COGNITION_SYS2_GATEWAY_TOKEN` 读网关 token；插件解析 DSH 里同名的凭据。可以写进
   `~/.dsh/.credentials.yaml`（权限 600，改动即生效）：

   ```yaml
   version: 1
   refs:
     APEXIO_COGNITION_SYS2_GATEWAY_TOKEN: <与机器人侧相同的随机串>
   ```

   也可以写进 `~/.dsh/.env`（`APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=...`），或在启动 DSH 前导出（这两种在启动时读取）。没有 token
   插件不连接；机器人侧也要设，否则网关允许任何客户端拿租约。

## SSH 隧道

网关跑在机器人侧（hub 旁边），只监听 `127.0.0.1`。在运行 DSH 的机器上：

```bash
ssh -N -L 9300:127.0.0.1:9300 ROBOT_SIDE_HOST
```

`gatewayUrl` 保持 `ws://127.0.0.1:9300`。隧道断了插件会自己重连；同一时刻只有一个客户端持有租约。

## 从 shadow 切到 external

机器人侧的 `cognition_sys2.mode`：

1. `shadow`：oneshot 模型驱动机器人，本插件拿到同样的唤醒，决策只记录（工具返回 `status: "shadow"`，唤醒里写着
   `mode: shadow`）。设了 `cognition_sys2.gateway.ledger_dir` 时，`ledger.jsonl` 里每个唤醒同时带两边的决策，可以离线对比。
2. 对比之后、并且用户同意了，再改成 `external` 并重启 cognition_sys2：此后只执行本插件的决策。没有客户端持有租约时
   不会启动新子任务（唤醒最多等 `decision_timeout_s`）；租约丢失时按 `on_lease_loss`（`continue` / `hold`）处理。

两种模式之间插件不用改：模式由网关在 `welcome` 里告知。

## 没有机器人时试一试

```bash
APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=... python tools/run_mock_body.py --port 9300 --auto \
    --image examples/robots/agibot_g2/skills/navigate_to_sink.jpg
```

这是一个带两个技能的身体，启动时发一条指令，每个子任务里制造一次完成候选。不加 `--image` 时相机是一张纯灰图，
多模态模型看不到台面，会对每个唤醒都 hold。图片不会变，所以谨慎的模型会让擦拭子任务一直跑下去而不判完成：
这是监督在起作用，不是故障。

## 测试

```bash
mkdir -p ~/dsh-test && npm install --prefix ~/dsh-test @deepseek-ai/dsh@0.2.2-rc.5
DSH_ROOT=~/dsh-test node --import ./test/dsh-resolve.mjs --test 'test/*.test.mjs'
APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=... DSH_ROOT=~/dsh-test node --import ./test/dsh-resolve.mjs test/e2e.mjs ws://127.0.0.1:9300
```

`DSH_ROOT` 是一个其 `node_modules` 里有 DSH 的 `@deepseek-ai/*` 包的目录（npm 安装、源码 checkout，或从桌面版
`app.asar` 里解出的 `dsh/` 目录）；`test/dsh-resolve.mjs` 从这里解析插件的 peer 依赖。`test/e2e.mjs`（不在 `--test` 里运行）用真实插件对一个
在线网关（不加 `--image` 的 `tools/run_mock_body.py --auto`）跑一遍，Agent 是替身，决策是脚本写好的。

## 已知限制

- 每个唤醒的画面都存进 DSH 附件库，而附件库从不删除：长时间运行会占满磁盘。
- 绑定的会话若被删除或无法恢复，唤醒投递失败只记在 Host 日志里，不会出现在任何会话中。
- `wake_id` 去重记在内存里（最近 256 个）；Host 重启后，Agent 读到但还没决策的唤醒会作为 redelivery 再来一次
  （`decide` 对同一 `wake_id` 幂等，重复决策返回 `duplicate`）。
- 模型不支持图像时，DSH 会把画面换成文字占位：Agent 就看不到机器人了。
- 可选插件加载失败或在等某个服务时，DSH 只给一个警告，`web` profile 也不打印插件日志：收不到唤醒时，先看会话
  有没有建出来（设了 `workspace` 时），再看机器人侧的 ledger 里有没有租约。
