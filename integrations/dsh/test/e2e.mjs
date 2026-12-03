// Manual end-to-end run against a live Cognition-Sys2 gateway (not part of `npm test`):
//   APEXIO_COGNITION_SYS2_GATEWAY_TOKEN=... node --import ./test/dsh-resolve.mjs test/e2e.mjs ws://127.0.0.1:9300
// The real plugin and gateway, a stand-in Host/Agent, and a scripted "model" that answers each wake with a decide.
import assert from 'node:assert/strict'
import { apply } from '../index.js'

const url = process.argv[2] ?? 'ws://127.0.0.1:9300'
const token = process.env.APEXIO_COGNITION_SYS2_GATEWAY_TOKEN
assert.ok(token, 'set APEXIO_COGNITION_SYS2_GATEWAY_TOKEN')
const log = (...args) => console.log(new Date().toISOString().slice(11, 23), ...args)

const tools = new Map(), sections = [], claimedListeners = []
const agent = {
  id: 'e2e-session', status: 'idle',
  inbox: { nextTurn: [], nextStep: [], remove: () => false },
  followup: (m) => think('followup', m), steer: (m) => think('steer', m), inject: (m) => think('inject', m),
  ctx: {
    get: (name) => (name === 'systemPrompt' ? {} : undefined),
    inject(names, callback) {
      callback({ tools: { register: (t) => tools.set(t.name, t) }, systemPrompt: { section: (s) => sections.push(s) }, on: (n, f) => n === 'agent/inbox/claimed' && claimedListeners.push(f) })
      return { dispose() {} }
    },
  },
}
const stored = []
const attachments = {
  async admitPromptContent(content) {
    return content.map((part) => {
      if (part.type !== 'image') return part
      const bytes = Buffer.from(part.data, 'base64')
      assert.equal(bytes.toString('base64'), part.data, 'canonical base64')
      assert.ok(bytes[0] === 0xff && bytes[1] === 0xd8, 'JPEG bytes')
      stored.push(bytes.length)
      return { type: 'image', attachment: { attachmentId: `sha256:${stored.length}`, mediaType: part.mediaType, bytes: bytes.length } }
    })
  },
}
const logs = []
const ctx = {
  logger: Object.fromEntries(['info', 'warn', 'error'].map((level) => [level, (text) => { logs.push([level, text]); log(level, text) }])),
  on: () => () => {},
  effect(fn) { ctx.stop = fn() },
  credentials: { resolve: async () => ({ value: token, source: 'env' }) },
  agents: { get: (id) => (id === agent.id ? agent : undefined) },
  get: (name) => (name === 'attachments' ? attachments : undefined),
}

const decided = []
let finished
const done = new Promise((resolve) => { finished = resolve })

async function think(kind, message) {
  const text = message.content.filter((p) => p.type === 'text').map((p) => p.text).join('\n')
  const images = message.content.filter((p) => p.type === 'image').length
  log(kind, text.split('\n')[0], `(${images} images)`)
  if (kind === 'inject' || message.source.kind !== 'apexio-dsh') return
  const head = message.content[0].text
  const context = JSON.parse(head.slice(head.indexOf('context:\n') + 'context:\n'.length))
  const event = context.event ?? {}
  log('  event', JSON.stringify(event).slice(0, 200), 'skill', context.current_skill ?? context.subtask?.skill)
  const subtask = JSON.stringify(context.subtask ?? '')
  let decision
  if (event.kind === 'user_input') decision = { action: 'set_goal', skill: 'wipe_stains', task: event.facts?.utterance ?? event.text, message: '开始擦台面' }
  else if (event.kind === 'review' && /navigate|home|待命/.test(subtask)) decision = { action: 'complete', message: '已回到待命点' }
  else if (event.kind === 'review' && /wipe|擦/.test(subtask)) decision = { action: 'set_goal', skill: 'navigate_to_home_position', message: '台面擦好了，回待命点' }
  else decision = { action: 'continue' }
  try {
    if (decided.length === 0) {
      const status = await tools.get('apexio_status').execute({}, {})
      log('  status open_wake_id', status.open_wake_id)
      const seen = await tools.get('apexio_observe').execute({}, {})
      log('  observe blocks', seen.content.map((p) => p.type).join(','))
      await assert.rejects(tools.get('apexio_decide').execute({ action: 'set_goal', skill: 'fly_away' }, {}), /rejected|invalid/)
      log('  unknown skill rejected, wake stays open')
    }
    const result = await tools.get('apexio_decide').execute(decision, {})
    log('  decide', JSON.stringify(decision), '->', result.status, result.detail ?? '')
    decided.push([decision.action, result.status])
    if (decision.action === 'complete' && result.status === 'applied') setTimeout(finished, 500)
  } catch (error) {
    log('  decide failed', error.message)
  }
}

apply(ctx, { gatewayUrl: url, sessionId: agent.id, relayUserMessages: true })
// What a person types in the bound session reaches the robot as an operator instruction, and comes back as a wake.
setTimeout(() => {
  for (const f of claimedListeners) f({ agent, message: { source: { kind: 'user', rpcId: 'e2e' }, content: [{ type: 'text', text: '把水槽旁边的台面擦干净，然后回待命点' }] } })
}, 1500)
const timeout = setTimeout(() => finished('timeout'), 90_000)
const outcome = await done
clearTimeout(timeout)
ctx.stop()
log('outcome', outcome ?? 'ok', 'decisions', JSON.stringify(decided), 'images stored', stored.length, 'prompt chars', sections[0]?.text().length)
assert.equal(outcome, undefined)
assert.ok(sections[0].text().includes('apexio_decide'))
assert.ok(stored.length > 0)
assert.ok(decided.every(([, status]) => status === 'applied'))
assert.ok(logs.every(([level]) => level !== 'error'))
process.exit(0)
