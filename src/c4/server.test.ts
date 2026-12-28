// Tests of the diagram service's HTTP API and of how its process starts.
import assert from 'node:assert/strict'
import type { AddressInfo } from 'node:net'
import { spawn, spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync, symlinkSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { fileURLToPath } from 'node:url'
import { after, it } from 'node:test'
import { createC4Server } from './server.ts'
import { Workspace } from './workspace.ts'

const server = createC4Server().listen(0, '127.0.0.1')
await new Promise((resolve) => server.once('listening', resolve))
after(() => server.close())

const post = async (path: string, body: unknown) => {
  const { port } = server.address() as AddressInfo
  return fetch(`http://127.0.0.1:${port}${path}`, { method: 'POST', body: JSON.stringify(body) })
}

it('answers a repeated /model without parsing the workspace again', async () => {
  const open = Workspace.open
  let opens = 0
  Workspace.open = (sources) => (opens++, open.call(Workspace, sources))
  const body = { sources: { 'model.c4': 'specification { element system }\nmodel { a = system }\nviews { view index { include * } }\n' } }
  const first = await post('/model', body)
  assert.equal(first.status, 200)
  const second = await post('/model', body)
  assert.deepEqual(await second.json(), await first.json())
  assert.equal(opens, 1)
  assert.equal((await post('/model', { sources: { 'bad.txt': '' } })).status, 422)
  assert.equal((await post('/model', { sources: {}, snapshots: [] })).status, 422)
})

it('refuses an /apply entry that is no object or names no known operation', async () => {
  for (const entry of [null, 'layout', [], {}]) {
    assert.equal((await post('/apply', { sources: {}, ops: [entry] })).status, 422, JSON.stringify(entry))
  }
  for (const name of ['rename', 'toString']) {
    const answer = await post('/apply', { sources: {}, ops: [{ op: name }] })
    assert.equal(answer.status, 422)
    assert.deepEqual(await answer.json(), { error: `Unknown operation: ${name}` })
  }
})

it('refuses to start without a port', () => {
  const { C4_SERVICE_PORT: _port, ...env } = process.env
  const start = spawnSync(process.execPath, [fileURLToPath(new URL('./server.ts', import.meta.url))], { env, encoding: 'utf8', timeout: 20_000 })
  assert.equal(start.status, 1)
  assert.match(start.stderr, /C4_SERVICE_PORT is not set/)
})

it('listens only when run as the entry, also through a symlinked directory', async () => {
  const folder = mkdtempSync(`${tmpdir()}/c4-`)
  const link = `${folder}/c4`
  symlinkSync(fileURLToPath(new URL('.', import.meta.url)), link)
  // A child that never prints `ready`, or listens when it should not, is killed: the test fails instead of hanging.
  const run = (args: string[]) => new Promise<string>((resolve) => {
    const child = spawn(process.execPath, args, { env: { ...process.env, C4_SERVICE_PORT: '0' }, timeout: 20_000 })
    let out = ''
    child.stdout.on('data', (chunk) => { out += chunk; if (args[0] === `${link}/server.ts`) child.kill() })
    child.on('close', () => resolve(out))
  })
  try {
    assert.match(await run([`${link}/server.ts`]), /"event":"ready"/)
    assert.equal(await run(['--input-type=module', '-e', `await import(${JSON.stringify(`${link}/server.ts`)})`]), '')
  } finally {
    rmSync(folder, { recursive: true, force: true })
  }
})
