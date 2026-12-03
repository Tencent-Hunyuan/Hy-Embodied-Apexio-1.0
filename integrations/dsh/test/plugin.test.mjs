import assert from 'node:assert/strict'
import { beforeEach, afterEach, mock, test } from 'node:test'
import { Config, TOKEN_REF, apply } from '../index.js'

const SESSION = 'bound-session'
const JPEG = 'data:image/jpeg;base64,/9j/AA=='
const flush = async () => { for (let i = 0; i < 5; i++) await new Promise((resolve) => setImmediate(resolve)) }

class FakeWS {
  static all = []
  constructor(url) {
    this.url = url
    this.sent = []
    FakeWS.all.push(this)
    queueMicrotask(() => this.onopen?.())
  }
  send(text) { this.sent.push(JSON.parse(text)) }
  close() { queueMicrotask(() => this.onclose?.({})) }
  receive(msg) { this.onmessage({ data: JSON.stringify(msg) }) }
  ops() { return this.sent.map((m) => m.op) }
  static get last() { return FakeWS.all.at(-1) }
}

function listenerSet() {
  const map = new Map()
  return {
    on(name, fn) {
      if (!map.has(name)) map.set(name, new Set())
      map.get(name).add(fn)
      return () => map.get(name).delete(fn)
    },
    emit(name, payload) { for (const fn of map.get(name) ?? []) fn(payload) },
  }
}

function fakeAgent(id, { systemPrompt = true } = {}) {
  const tools = new Map(), sections = [], events = listenerSet(), fibers = []
  const agent = {
    id,
    status: 'idle',
    calls: [],
    inbox: {
      nextTurn: [], nextStep: [],
      remove(messageId) {
        for (const list of [this.nextTurn, this.nextStep]) {
          const index = list.findIndex((m) => m.id === messageId)
          if (index >= 0) return list.splice(index, 1).length === 1
        }
        return false
      },
    },
    followup(m) { agent.calls.push(['followup', m]); agent.inbox.nextTurn.push(m); agent.status = 'running' }, // agent-loop wakeDriver sets running synchronously
    steer(m) { agent.calls.push(['steer', m]); agent.inbox.nextStep.push(m) },
    inject(m) { agent.calls.push(['inject', m]); agent.inbox.nextStep.push(m) },
    tools, sections, events, fibers,
    ctx: {
      get: (name) => (name === 'systemPrompt' && systemPrompt ? {} : undefined),
      inject(names, callback) {
        if (names.includes('systemPrompt') && !systemPrompt) return { dispose() {} }
        callback({
          tools: { register: (tool) => tools.set(tool.name, tool) },
          systemPrompt: { section: (section) => sections.push(section) },
          on: events.on,
        })
        const fiber = { disposed: false, dispose() { fiber.disposed = true } }
        fibers.push(fiber)
        return fiber
      },
    },
  }
  return agent
}

function fakeHost({ agents = [], token = 'secret', controller, attachments } = {}) {
  const live = new Map(agents.map((agent) => [agent.id, agent]))
  const events = listenerSet(), logs = [], cleanups = []
  const services = { sessionController: controller, attachments }
  const ctx = {
    logger: Object.fromEntries(['info', 'warn', 'error'].map((level) => [level, (text) => logs.push([level, text])])),
    on: events.on,
    effect(fn) { cleanups.push(fn()) },
    credentials: { resolve: async (ref) => (ref === TOKEN_REF && token ? { value: token, source: 'test' } : undefined) },
    agents: { get: (id) => live.get(id) },
    get: (name) => services[name],
  }
  return { ctx, live, events, logs, stop: () => cleanups.forEach((cleanup) => cleanup()) }
}

const storingAttachments = () => ({
  admitted: [],
  async admitPromptContent(content) {
    this.admitted.push(content)
    return content.map((part, n) => (part.type === 'image' ? { type: 'image', attachment: { attachmentId: `sha256:${n}`, mediaType: part.mediaType } } : part))
  },
})

async function connected(options = {}, config = {}) {
  const host = fakeHost(options)
  apply(host.ctx, { gatewayUrl: 'ws://127.0.0.1:9399', sessionId: SESSION, relayUserMessages: true, ...config })
  await flush()
  const ws = FakeWS.last
  ws.receive({ op: 'welcome', version: 1, lease_id: 'L', mode: 'external', prompt: 'PROTOCOL', status: {} })
  await flush()
  return { ...host, ws }
}

const wake = (id, extra = {}) => ({ op: 'wake', wake_id: id, t_ns: 1, redelivery: false, context: { event: { kind: 'user_input' } }, pictures: [], ...extra })
const textOf = (message) => message.content.filter((p) => p.type === 'text').map((p) => p.text).join('\n')

beforeEach(() => {
  FakeWS.all = []
  globalThis.WebSocket = FakeWS
  mock.timers.enable({ apis: ['setTimeout'] })
})
afterEach(() => mock.timers.reset())

test('Config defaults', () => {
  assert.deepEqual(Config({ sessionId: 's' }), { gatewayUrl: 'ws://127.0.0.1:9300', sessionId: 's', relayUserMessages: true, workspace: '' })
})

test('loads as a Cordis plugin: injects, validates Config, connects, disposes', async () => {
  const { Context } = await import('@deepseek-ai/cordis')
  const plugin = await import('../index.js')
  const ctx = new Context()
  ctx.provide('agents')
  ctx.provide('credentials')
  ctx.set('agents', { get: () => undefined })
  ctx.set('credentials', { resolve: async () => ({ value: 'tok' }) })
  const fiber = ctx.plugin(plugin, { sessionId: 'abc' })
  await flush()
  assert.equal(FakeWS.last.url, 'ws://127.0.0.1:9300')
  assert.equal(FakeWS.last.sent[0].token, 'tok')
  await fiber.dispose()
  const bad = ctx.plugin(plugin, { sessionId: 3 })
  await flush()
  assert.equal(FakeWS.all.length, 1)
  await bad.dispose()
})

test('hello carries the credential token, version and client id', async () => {
  const { ws, stop } = await connected({ agents: [fakeAgent(SESSION)] })
  const hello = ws.sent[0]
  assert.equal(hello.op, 'hello')
  assert.equal(hello.version, 1)
  assert.equal(hello.token, 'secret')
  assert.match(hello.client_id, new RegExp(`^dsh:.+/${SESSION}$`))
  stop()
})

test('no sessionId: stays disconnected', async () => {
  const host = fakeHost()
  apply(host.ctx, { gatewayUrl: 'ws://x', sessionId: ' ' })
  await flush()
  assert.equal(FakeWS.all.length, 0)
  assert.match(host.logs[0][1], /sessionId/)
})

test('wake: idle agent gets a followup, running agent a steer; images stored, audio described', async () => {
  const agent = fakeAgent(SESSION)
  const attachments = storingAttachments()
  const { ws, stop } = await connected({ agents: [agent], attachments })
  ws.receive(wake('w1', {
    pictures: [
      { type: 'text', text: 'Camera head, 0.1 s ago' },
      { type: 'image_url', image_url: { url: JPEG } },
      { type: 'input_audio', input_audio: { data: 'AAAA', format: 'wav' } },
      { type: 'image_url', image_url: { url: 'https://example.com/x.jpg' } },
    ],
  }))
  await flush()
  assert.equal(agent.status, 'running')
  ws.receive(wake('w2', { redelivery: true }))
  await flush()
  assert.deepEqual(agent.calls.map(([kind]) => kind), ['followup', 'steer'])
  const [first, second] = agent.calls.map(([, m]) => m)
  assert.equal(first.role, 'user')
  assert.ok(first.id)
  assert.deepEqual(first.source, { kind: 'apexio-dsh', wakeId: 'w1' })
  assert.match(textOf(first), /wake_id: w1/)
  assert.match(textOf(first), /"kind": "user_input"/)
  assert.doesNotMatch(textOf(first), /redelivery/)
  assert.deepEqual(attachments.admitted[0][1], { type: 'image', mediaType: 'image/jpeg', data: '/9j/AA==' })
  assert.deepEqual(first.content.find((p) => p.type === 'image').attachment.attachmentId, 'sha256:1')
  assert.match(textOf(first), /audio \(wav\) omitted/)
  assert.match(textOf(first), /not an inline image data URL/)
  assert.match(textOf(second), /redelivery: true/)
  stop()
})

test('image admission failure degrades to a text note', async () => {
  const agent = fakeAgent(SESSION)
  const attachments = { admitPromptContent: async () => { throw new Error('TOO_MANY_IMAGES') } }
  const { ws, stop } = await connected({ agents: [agent], attachments })
  ws.receive(wake('w1', { pictures: [{ type: 'image_url', image_url: { url: JPEG } }] }))
  await flush()
  const [, message] = agent.calls[0]
  assert.ok(message.content.every((p) => p.type === 'text'))
  assert.match(textOf(message), /camera image omitted: TOO_MANY_IMAGES/)
  stop()
})

test('duplicate wake_id is delivered once', async () => {
  const agent = fakeAgent(SESSION)
  const { ws, stop } = await connected({ agents: [agent] })
  ws.receive(wake('w1'))
  ws.receive(wake('w1', { redelivery: true }))
  await flush()
  assert.equal(agent.calls.length, 1)
  stop()
})

test('wake_cancelled injects a note without waking and closes the open wake', async () => {
  const agent = fakeAgent(SESSION)
  const { ws, stop } = await connected({ agents: [agent] })
  ws.receive(wake('w1'))
  ws.receive({ op: 'wake_cancelled', wake_id: 'w1', reason: 'state_changed' })
  await flush()
  assert.deepEqual(agent.calls.map(([kind]) => kind), ['followup', 'inject'])
  assert.match(textOf(agent.calls[1][1]), /w1 was cancelled \(state_changed\)/)
  await assert.rejects(agent.tools.get('apexio_decide').execute({ action: 'continue' }, {}), /no open wake/)
  assert.equal(ws.ops().filter((op) => op === 'decide').length, 0)
  stop()
})

test('reconnect with backoff; the redelivered open wake is not delivered twice', async () => {
  const agent = fakeAgent(SESSION)
  const { ws, stop } = await connected({ agents: [agent] })
  ws.receive(wake('w1'))
  await flush()
  ws.close()
  await flush()
  assert.equal(FakeWS.all.length, 1)
  mock.timers.tick(1000)
  await flush()
  const second = FakeWS.last
  assert.notEqual(second, ws)
  assert.equal(second.sent[0].op, 'hello')
  second.receive({ op: 'welcome', version: 1, mode: 'external', prompt: 'PROTOCOL', status: {} })
  second.receive(wake('w1', { redelivery: true }))
  await flush()
  assert.equal(agent.calls.length, 1)
  // the redelivered wake is the open one again
  const decide = agent.tools.get('apexio_decide').execute({ action: 'continue' }, {})
  await flush()
  const request = second.sent.find((m) => m.op === 'decide')
  assert.equal(request.wake_id, 'w1')
  second.receive({ op: 'reply', id: request.id, ok: true, result: { status: 'applied' } })
  assert.deepEqual(await decide, { status: 'applied' })
  stop()
})

test('a resumed Agent with the wake still pending is woken once (Host restart)', async () => {
  const agent = fakeAgent(SESSION)
  const queued = { id: 'm1', role: 'user', content: [], source: { kind: 'apexio-dsh', wakeId: 'w1' } }
  agent.inbox.nextTurn.push(queued)
  const { ws, stop } = await connected({ agents: [agent] })
  ws.receive(wake('w1', { redelivery: true }))
  await flush()
  assert.deepEqual(agent.calls, [['followup', queued]])
  assert.equal(agent.inbox.nextTurn.length, 1)
  stop()
})

test('busy: logged, closed by the gateway, retried after a growing backoff', async () => {
  const host = fakeHost({ agents: [fakeAgent(SESSION)] })
  apply(host.ctx, { gatewayUrl: 'ws://x', sessionId: SESSION })
  await flush()
  for (const delay of [1000, 2000]) {
    FakeWS.last.receive({ op: 'error', code: 'busy', message: 'held by dsh:other/s' })
    FakeWS.last.close()
    await flush()
    const count = FakeWS.all.length
    mock.timers.tick(delay - 1)
    await flush()
    assert.equal(FakeWS.all.length, count)
    mock.timers.tick(1)
    await flush()
    assert.equal(FakeWS.all.length, count + 1)
  }
  assert.ok(host.logs.some(([level, text]) => level === 'warn' && /busy: held by dsh:other\/s/.test(text)))
  host.stop()
})

test('missing token: no connection, retried', async () => {
  const host = fakeHost({ token: '' })
  apply(host.ctx, { gatewayUrl: 'ws://x', sessionId: SESSION })
  await flush()
  assert.equal(FakeWS.all.length, 0)
  assert.ok(host.logs.some(([, text]) => text.includes(TOKEN_REF)))
  host.stop()
})

test('tools and prompt section only on the bound Agent; results and errors are the gateway\'s', async () => {
  const agent = fakeAgent(SESSION)
  const other = fakeAgent('other-session')
  const { ws, events, stop } = await connected({ agents: [agent, other] })
  events.emit('agent/created', { agent: other })
  assert.deepEqual([...agent.tools.keys()], ['apexio_decide', 'apexio_status', 'apexio_observe'])
  assert.equal(other.tools.size, 0)
  assert.equal(agent.sections[0].text(), 'PROTOCOL')
  assert.equal(agent.sections[0].interpolate, false)

  ws.receive(wake('w9'))
  await flush()
  const decide = agent.tools.get('apexio_decide').execute({ action: 'set_goal', skill: 'wipe_stains', message: 'go' }, {})
  await flush()
  const request = ws.sent.find((m) => m.op === 'decide')
  assert.deepEqual(request.decision, { action: 'set_goal', skill: 'wipe_stains', message: 'go' })
  ws.receive({ op: 'reply', id: request.id, ok: false, error: { code: 'rejected', message: 'unknown skill' } })
  await assert.rejects(decide, /rejected: unknown skill/)
  await assert.rejects(agent.tools.get('apexio_decide').execute({ action: 'jump' }, {}))

  const status = agent.tools.get('apexio_status').execute({}, {})
  await flush()
  ws.receive({ op: 'reply', id: ws.sent.at(-1).id, ok: true, result: { mode: 'external', open_wake_id: 'w9' } })
  assert.deepEqual(await status, { mode: 'external', open_wake_id: 'w9' })
  stop()
  assert.ok(agent.fibers.every((fiber) => fiber.disposed))
})

test('observe converts frames to image blocks', async () => {
  const agent = fakeAgent(SESSION)
  const { ws, stop } = await connected({ agents: [agent], attachments: storingAttachments() })
  const tool = agent.tools.get('apexio_observe')
  const pending = tool.execute({ cams: ['head'] }, {})
  await flush()
  const request = ws.sent.at(-1)
  assert.deepEqual(request.cams, ['head'])
  ws.receive({ op: 'reply', id: request.id, ok: true, result: { t_ns: 7, parts: [{ type: 'text', text: 'Camera head' }, { type: 'image_url', image_url: { url: JPEG } }] } })
  const value = await pending
  assert.equal(value.content[1].type, 'image')
  assert.equal(tool.output.render({}, value).length, 3)
  stop()
})

test('tools fail cleanly without a lease', async () => {
  const agent = fakeAgent(SESSION)
  const host = fakeHost({ agents: [agent] })
  apply(host.ctx, { gatewayUrl: 'ws://x', sessionId: SESSION })
  await flush()
  await assert.rejects(agent.tools.get('apexio_status').execute({}, {}), /no lease/)
  host.stop()
})

test('relay: only human messages of the bound Agent itself become instruct', async () => {
  const agent = fakeAgent(SESSION)
  const child = fakeAgent('child-session')
  const { ws, stop } = await connected({ agents: [agent] })
  const claimed = (subject, source, text) => agent.events.emit('agent/inbox/claimed', { agent: subject, message: { id: 'x', role: 'user', source, content: [{ type: 'text', text }] }, turn: 1 })
  claimed(agent, { kind: 'user', rpcId: 'r1' }, '把杯子放到水槽右边')
  claimed(agent, { kind: 'apexio-dsh', wakeId: 'w1' }, 'wake text')
  claimed(agent, { kind: 'schedule' }, 'reminder')
  claimed(child, { kind: 'user' }, 'subagent prompt written by a model')
  claimed(agent, { kind: 'user' }, '   ')
  const instructs = ws.sent.filter((m) => m.op === 'instruct')
  assert.deepEqual(instructs.map((m) => m.text), ['把杯子放到水槽右边'])
  stop()
})

test('relayUserMessages: false relays nothing', async () => {
  const agent = fakeAgent(SESSION)
  const { ws, stop } = await connected({ agents: [agent] }, { relayUserMessages: false })
  agent.events.emit('agent/inbox/claimed', { agent, message: { source: { kind: 'user' }, content: [{ type: 'text', text: 'hi' }] } })
  assert.equal(ws.sent.filter((m) => m.op === 'instruct').length, 0)
  stop()
})

test('workspace set: a missing session is created there, titled, and bound at startup', async () => {
  const agent = fakeAgent(SESSION)
  const calls = []
  let exists = false
  const controller = {
    async resolveAgent(id) {
      calls.push(['resolve', id])
      return exists ? { agent } : { error: Object.assign(new Error(`session "${id}" not found`), { code: 'session/not-found' }) }
    },
    async create(request) { calls.push(['create', request]); exists = true; return { sessionId: request.sessionId } },
    async rename(request) { calls.push(['rename', request]) },
  }
  const registry = { async create(path) { calls.push(['workspace', path]); return { id: 'ws-1', path } } }
  const host = fakeHost({ controller })
  host.ctx.get = (name) => ({ sessionController: controller, workspaceRegistry: registry })[name]
  apply(host.ctx, { gatewayUrl: 'ws://127.0.0.1:9399', sessionId: SESSION, relayUserMessages: false, workspace: '/w' })
  await flush()
  assert.deepEqual(calls, [['resolve', SESSION], ['workspace', '/w'], ['create', { sessionId: SESSION, workspaceId: 'ws-1' }],
    ['rename', { sessionId: SESSION, title: 'Apexio robot' }], ['resolve', SESSION]])
  assert.equal(agent.tools.size, 3)                     // bound before any gateway welcome
  host.stop()

  const other = fakeHost({ controller: { resolveAgent: async () => ({ error: { code: 'session/not-found', message: 'gone' } }), create: assert.fail } })
  apply(other.ctx, { gatewayUrl: 'ws://127.0.0.1:9399', sessionId: SESSION, relayUserMessages: false, workspace: '' })
  await flush()
  FakeWS.last.receive({ op: 'welcome', version: 1, lease_id: 'L', mode: 'shadow', prompt: '', status: {} })
  await flush()
  assert.ok(other.logs.some(([level, text]) => level === 'error' && /cannot open session/.test(text)))   // no workspace: never created
  other.stop()
})

test('a blank plugin-managed session is greeted once after the welcome; a used one or an unmanaged one is not', async () => {
  const run = async (config, boundary) => {
    const agent = fakeAgent(SESSION)
    agent.session = {}
    const host = fakeHost({ agents: [agent] })
    host.ctx.agents.turnBoundaryOf = () => boundary
    apply(host.ctx, { gatewayUrl: 'ws://127.0.0.1:9399', sessionId: SESSION, relayUserMessages: false, ...config })
    await flush()
    for (let i = 0; i < 2; i++) {      // a reconnect welcome while the greeting is still queued: no second one
      FakeWS.last.receive({ op: 'welcome', version: 1, lease_id: 'L', mode: 'shadow', prompt: 'P', status: {} })
      await flush()
    }
    host.stop()
    return agent.calls.filter(([, m]) => m.source?.greeting)
  }
  const blank = { openTurnStartSeq: null, lastTurn: 0 }
  const greeted = await run({ workspace: '/w' }, blank)
  assert.equal(greeted.length, 1)
  assert.equal(greeted[0][0], 'followup')
  assert.match(greeted[0][1].content[0].text, /apexio_status[\s\S]*do not try to control/)
  assert.equal((await run({ workspace: '/w' }, { openTurnStartSeq: null, lastTurn: 3 })).length, 0)
  assert.equal((await run({ workspace: '' }, blank)).length, 0)
})

test('session not live: resumed through the session controller; unknown session is an error', async () => {
  const agent = fakeAgent(SESSION)
  const resolved = []
  const controller = { async resolveAgent(id) { resolved.push(id); return { agent } } }
  const { ws, stop, logs } = await connected({ controller })
  ws.receive(wake('w1'))
  await flush()
  assert.deepEqual(resolved, [SESSION, SESSION]) // welcome binds, the wake resolves again (not yet live in the fake)
  assert.equal(agent.calls.length, 1)
  assert.equal(agent.tools.size, 3)
  stop()

  const missing = await connected({ controller: { resolveAgent: async () => ({ error: new Error('session "bound-session" not found') }) } })
  missing.ws.receive(wake('w2'))
  await flush()
  assert.ok(missing.logs.some(([level, text]) => level === 'error' && /cannot open session bound-session/.test(text)))
  assert.ok(logs.every(([level]) => level !== 'error'))
  missing.stop()
})

test('without a systemPrompt service the prompt is prefixed to the first wake only', async () => {
  const agent = fakeAgent(SESSION, { systemPrompt: false })
  const { ws, stop } = await connected({ agents: [agent] })
  ws.receive(wake('w1'))
  ws.receive(wake('w2'))
  await flush()
  assert.equal(agent.calls[0][1].content[0].text, 'PROTOCOL')
  assert.doesNotMatch(textOf(agent.calls[1][1]), /PROTOCOL/)
  stop()
})
