/** Host plugin: binds one DSH session's Agent to the apexio Cognition-Sys2 gateway (docs/protocols/cognition_sys2_gateway.md). */
import { hostname } from 'node:os'
import z from '@deepseek-ai/schemastery'
import { createUserMessage } from '@deepseek-ai/dsh-llm'
import { defineTool } from '@deepseek-ai/dsh-tools'

export const inject = ['agents', 'credentials']
export const Config = z.object({
  gatewayUrl: z.string().default('ws://127.0.0.1:9300').description('Cognition-Sys2 gateway WebSocket URL (an SSH tunnel end).'),
  sessionId: z.string().default('').description("The DSH session whose Agent is the robot's Cognition-Sys2."),
  relayUserMessages: z.boolean().default(true).description('Forward what you type in that session to the robot as an operator instruction.'),
  workspace: z.string().default('').description('Directory of the workspace to create the session in when sessionId does not exist yet; empty: never create.'),
})

/** Credential ref of the gateway token, the same name as the gateway's default `gateway.token_env`. */
export const TOKEN_REF = 'APEXIO_COGNITION_SYS2_GATEWAY_TOKEN'
export const SESSION_TITLE = 'Apexio robot'
const SOURCE = 'apexio-dsh'
const VERSION = 1
const REQUEST_TIMEOUT_MS = 30_000 // the gateway blocks a decide up to 10 s while the session settles
const BACKOFF_MS = [1000, 2000, 5000, 10_000, 30_000]
const SEEN_LIMIT = 256
const ACTIONS = ['continue', 'reply', 'set_goal', 'resume', 'idle', 'hold', 'complete']
const IMAGE_DATA_URL = /^data:(image\/(?:png|jpeg|webp|gif));base64,(.*)$/s

export function apply(ctx, config) {
  const sessionId = config.sessionId?.trim()
  const relay = config.relayUserMessages ?? true
  const log = ctx.logger
  if (!sessionId) {
    log.warn('apexio-dsh: set sessionId in the plugin config to bind a session; the gateway stays disconnected')
    return
  }

  let ws, leased = false, mode = '', prompt = '', attempt = 0, timer, stopped = false
  let nextId = 0, openWake
  const pending = new Map()
  const seen = new Set()
  const installed = new Map() // bound Agent -> its agent-scoped fibers
  const promptShown = new WeakMap() // Agent -> prompt already prefixed to a wake (no systemPrompt service)
  let queue = Promise.resolve()

  // One serial queue for every write into the bound session; never from a session/agent event callback.
  const enqueue = (job) => {
    queue = queue.then(job).catch((error) => log.error(`apexio-dsh: ${error?.message ?? error}`))
    return queue
  }

  // ---------------------------------------------------------------- gateway connection
  async function connect() {
    timer = undefined
    if (stopped) return
    let token
    try {
      token = (await ctx.credentials.resolve(TOKEN_REF))?.value
    } catch (error) {
      log.warn(`apexio-dsh: reading credential ${TOKEN_REF} failed: ${error?.message ?? error}`)
    }
    if (stopped) return
    if (!token) {
      log.warn(`apexio-dsh: credential ${TOKEN_REF} is not set; retrying`)
      return retry()
    }
    let socket
    try {
      socket = ws = new WebSocket(config.gatewayUrl)
    } catch (error) {
      log.error(`apexio-dsh: cannot open ${config.gatewayUrl}: ${error?.message ?? error}`)
      return retry()
    }
    socket.onopen = () => socket.send(JSON.stringify({ op: 'hello', version: VERSION, token, client_id: `dsh:${hostname()}/${sessionId}` }))
    socket.onmessage = (event) => { if (ws === socket) onFrame(event.data) }
    socket.onerror = () => {} // a close always follows
    socket.onclose = () => {
      if (ws !== socket) return
      ws = undefined
      if (leased) log.warn('apexio-dsh: lost the gateway lease')
      leased = false
      failPending('the gateway connection closed')
      retry()
    }
  }

  function retry() {
    if (stopped || timer !== undefined) return
    timer = setTimeout(connect, BACKOFF_MS[Math.min(attempt++, BACKOFF_MS.length - 1)])
  }

  function failPending(reason) {
    for (const [id, entry] of pending) {
      clearTimeout(entry.timeout)
      entry.reject(new Error(reason))
      pending.delete(id)
    }
  }

  function onFrame(data) {
    let msg
    try {
      msg = JSON.parse(data)
    } catch {
      return log.warn('apexio-dsh: ignored a non-JSON gateway frame')
    }
    switch (msg?.op) {
      case 'welcome':
        leased = true
        attempt = 0
        mode = String(msg.mode ?? '')
        prompt = String(msg.prompt ?? '')
        openWake = undefined // the gateway re-sends its open wake right after the welcome
        log.info(`apexio-dsh: holding the gateway lease (${mode})`)
        enqueue(async () => {
          const agent = await resolveAgent()
          install(agent)
          if (config.workspace) greet(agent)
        })
        return
      case 'error': // busy, unauthorized, bad_hello, version: the gateway closes; onclose backs off
        return log.warn(`apexio-dsh: gateway refused the hello: ${msg.code}: ${msg.message}`)
      case 'wake':
        return void enqueue(() => deliverWake(msg))
      case 'wake_cancelled':
        return void enqueue(() => deliverCancel(msg))
      case 'reply': {
        const entry = pending.get(msg.id)
        if (entry === undefined) return
        pending.delete(msg.id)
        clearTimeout(entry.timeout)
        return entry.resolve(msg)
      }
    }
  }

  /** One gateway request; resolves the gateway's `result`, rejects with its `code: message`. */
  function call(op, fields) {
    if (!leased) return Promise.reject(new Error('not connected to the Cognition-Sys2 gateway (no lease)'))
    const id = ++nextId
    return new Promise((resolve, reject) => {
      const timeout = setTimeout(() => {
        pending.delete(id)
        reject(new Error(`the gateway did not answer ${op} within ${REQUEST_TIMEOUT_MS / 1000} s`))
      }, REQUEST_TIMEOUT_MS)
      pending.set(id, { resolve, reject, timeout })
      ws.send(JSON.stringify({ op, id, ...fields }))
    }).then((reply) => {
      if (reply.ok) return reply.result
      throw new Error(`${reply.error?.code}: ${reply.error?.message}`)
    })
  }

  // ---------------------------------------------------------------- the bound Agent
  async function resolveAgent() {
    const live = ctx.agents.get(sessionId)
    if (live !== undefined) return live
    const controller = ctx.get('sessionController')
    if (controller === undefined) throw new Error(`session ${sessionId} is not live and this Host has no session controller to resume it`)
    let found = await controller.resolveAgent(sessionId)
    if ('error' in found && found.error?.code === 'session/not-found' && config.workspace) {
      // The Web client's own create path: a blank Session under that id, attached to the workspace of that directory.
      const workspace = await ctx.get('workspaceRegistry').create(config.workspace)
      await controller.create({ sessionId, workspaceId: workspace.id })
      await controller.rename({ sessionId, title: SESSION_TITLE })
      log.info(`apexio-dsh: created session ${sessionId} in ${config.workspace}`)
      found = await controller.resolveAgent(sessionId)
    }
    if ('error' in found) throw new Error(`cannot open session ${sessionId}: ${found.error?.message ?? found.error}`)
    return found.agent
  }

  function install(agent) {
    if (agent?.id !== sessionId || installed.has(agent)) return
    installed.set(agent, [
      agent.ctx.inject(['tools'], (scope) => {
        for (const tool of tools) scope.tools.register(tool)
        scope.on('agent/inbox/claimed', ({ agent: subject, message }) => {
          // Scoped listeners also see descendants: a subagent's first prompt is source "user" but written by a model.
          if (!relay || subject?.id !== sessionId || message.source?.kind !== 'user') return
          const text = message.content.filter((part) => part.type === 'text').map((part) => part.text).join('\n').trim()
          if (text) call('instruct', { text }).catch((error) => log.warn(`apexio-dsh: relaying your message failed: ${error.message}`))
        })
      }),
      agent.ctx.inject(['systemPrompt'], (scope) => {
        scope.systemPrompt.section({ name: 'apexio-dsh:gateway', order: 9500, interpolate: false, text: () => prompt })
      }),
    ])
  }

  function remember(id) {
    seen.add(id)
    if (seen.size > SEEN_LIMIT) seen.delete(seen.values().next().value)
  }

  /** A session this plugin created stays blank, and the Web sidebar hides blank sessions: open it with one look. */
  function greet(agent) {
    const boundary = ctx.agents.turnBoundaryOf?.(agent.session)
    if (boundary === undefined || boundary.openTurnStartSeq !== null || boundary.lastTurn !== 0) return
    if ([...agent.inbox.nextTurn, ...agent.inbox.nextStep].some((m) => m.source?.kind === SOURCE && m.source.greeting)) return
    agent.followup(createUserMessage({
      content: [{ type: 'text', text: `[apexio] This session is bound to the robot (gateway mode: ${mode}). Call apexio_status once and tell me in two or three sentences whether the robot is connected and what it is doing.${mode === 'external' ? '' : ' Only look: do not try to control the robot.'}` }],
      source: { kind: SOURCE, greeting: true },
    }))
  }

  async function deliverWake(wake) {
    const id = String(wake.wake_id)
    const agent = await resolveAgent()
    install(agent)
    openWake = id
    const queued = [...agent.inbox.nextTurn, ...agent.inbox.nextStep].find((m) => m.source?.kind === SOURCE && m.source.wakeId === id)
    if (queued !== undefined || seen.has(id)) {
      // Not sent by this plugin run: a resumed Agent keeps its pending input without driving it; wake it once.
      if (!seen.has(id) && queued !== undefined && agent.status === 'idle' && agent.inbox.remove(queued.id)) agent.followup(queued)
      remember(id)
      return log.info(`apexio-dsh: wake ${id} was already delivered`)
    }
    remember(id)
    const head = [`[apexio wake] wake_id: ${id}`, `mode: ${mode}${mode === 'shadow' ? ' (your decision is recorded, not executed)' : ''}`]
    if (wake.redelivery) head.push('redelivery: true (the gateway sent this wake again to a new connection; it is still undecided)')
    head.push('Answer it with exactly one apexio_decide call.', 'context:', JSON.stringify(wake.context ?? {}, null, 2))
    const content = [{ type: 'text', text: head.join('\n') }, ...(await toContent(wake.pictures))]
    if (prompt && agent.ctx.get('systemPrompt') === undefined && promptShown.get(agent) !== prompt) {
      promptShown.set(agent, prompt)
      content.unshift({ type: 'text', text: prompt })
    }
    const message = createUserMessage({ content, source: { kind: SOURCE, wakeId: id } })
    if (agent.status === 'idle') agent.followup(message)
    else agent.steer(message)
  }

  async function deliverCancel(msg) {
    const id = String(msg.wake_id)
    if (openWake === id) openWake = undefined
    const agent = ctx.agents.get(sessionId)
    if (agent === undefined) return
    agent.inject(createUserMessage({
      content: [{ type: 'text', text: `[apexio] wake ${id} was cancelled (${msg.reason}). Do not decide it; wait for the next wake.` }],
      source: { kind: SOURCE, cancelledWakeId: id },
    }))
  }

  /** Gateway content parts -> DSH content: data-URL images become stored image blocks, audio becomes a note. */
  async function toContent(parts) {
    const out = (Array.isArray(parts) ? parts : []).map((part) => {
      if (part?.type === 'text') return { type: 'text', text: String(part.text ?? '') }
      if (part?.type === 'image_url') {
        const match = IMAGE_DATA_URL.exec(part.image_url?.url ?? '')
        return match ? { type: 'image', mediaType: match[1], data: match[2] } : { type: 'text', text: '[camera image omitted: not an inline image data URL]' }
      }
      if (part?.type === 'input_audio') return { type: 'text', text: `[operator audio (${part.input_audio?.format ?? 'unknown format'}) omitted: this agent cannot hear audio; ask for text if it matters]` }
      return { type: 'text', text: `[unsupported content part ${JSON.stringify(part?.type)} omitted]` }
    })
    if (!out.some((part) => part.type === 'image')) return out
    try {
      const attachments = ctx.get('attachments')
      if (attachments === undefined) throw new Error('no attachment store is mounted')
      return await attachments.admitPromptContent(out)
    } catch (error) {
      log.warn(`apexio-dsh: camera images not stored: ${error?.message ?? error}`)
      return out.map((part) => (part.type === 'image' ? { type: 'text', text: `[camera image omitted: ${error?.message ?? error}]` } : part))
    }
  }

  // ---------------------------------------------------------------- tools (bound Agent only)
  const json = { schema: { type: 'json' }, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value, null, 2) }] }
  const tools = [
    defineTool({
      name: 'apexio_decide',
      description: 'Answer the open robot wake with one decision. Every wake gets exactly one decide; "continue" is a decision too. A rejected decide keeps the wake open: correct it and decide again.',
      parameters: {
        action: { type: 'string', enum: ACTIONS, required: true },
        skill: { type: 'string', description: 'Skill for set_goal; one of the wake context skills.' },
        task: { type: 'string' },
        message: { type: 'string', description: 'What the robot says to the operator.' },
        review_after_s: { type: 'number', description: 'Look again after this many seconds, 0..300 (0: no review).' },
        wake_id: { type: 'string', description: 'Omit to answer the open wake.' },
      },
      output: json,
      async execute({ wake_id = openWake, ...decision }) {
        if (wake_id === undefined) throw new Error('no open wake: never decide without a wake')
        const result = await call('decide', { wake_id, decision })
        if (openWake === wake_id) openWake = undefined // every ok result closes (or already closed) it
        return result
      },
    }),
    defineTool({
      name: 'apexio_status',
      description: 'Read the robot task, sub-task and control state (the wake context fields, without an event).',
      parameters: {},
      output: json,
      execute: () => call('status', {}),
    }),
    defineTool({
      name: 'apexio_observe',
      description: 'Look at the latest camera frames, each labelled with its age.',
      parameters: { cams: { type: 'array', items: { type: 'string' }, description: 'Camera names, such as "head"; omit for every camera.' } },
      output: {
        schema: { type: 'json' },
        render: (_args, value) => [{ type: 'text', text: `observed at t_ns ${value.t_ns}` }, ...value.content],
      },
      async execute({ cams }) {
        const result = await call('observe', cams === undefined ? {} : { cams })
        return { t_ns: result.t_ns, content: await toContent(result.parts) }
      },
    }),
  ]

  // ---------------------------------------------------------------- lifecycle
  ctx.on('agent/created', ({ agent }) => install(agent))
  ctx.on('agent/disposed', ({ agent }) => { installed.delete(agent) })
  install(ctx.agents.get(sessionId))
  if (config.workspace) enqueue(async () => install(await resolveAgent())) // create the session now, not at the first welcome
  ctx.effect(() => {
    void connect()
    return () => {
      stopped = true
      clearTimeout(timer)
      const socket = ws
      ws = undefined
      leased = false
      socket?.close()
      failPending('the apexio-dsh plugin stopped')
      for (const fibers of installed.values()) for (const fiber of fibers) void fiber.dispose()
      installed.clear()
    }
  })
}
