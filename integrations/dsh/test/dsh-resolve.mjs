// Test-only: resolve the peer `@deepseek-ai/*` packages from a DSH installation, as the DSH launcher does at runtime.
// DSH_ROOT: a directory whose node_modules holds the DSH packages, e.g. the `dsh/` directory extracted from
// `DeepSeek Harness.app/Contents/Resources/app.asar` (the packages are not unpacked anywhere else).
import { registerHooks } from 'node:module'
import { pathToFileURL } from 'node:url'

if (!process.env.DSH_ROOT) throw new Error('set DSH_ROOT to a directory whose node_modules holds @deepseek-ai/* (see README.md, Test)')
const root = pathToFileURL(process.env.DSH_ROOT.replace(/\/?$/, '/')).href

registerHooks({
  resolve(specifier, context, next) {
    if (specifier.startsWith('@deepseek-ai/') && !context.parentURL?.startsWith(root)) {
      return next(specifier, { ...context, parentURL: `${root}package.json` })
    }
    return next(specifier, context)
  },
})
