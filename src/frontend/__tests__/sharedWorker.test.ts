// vitest.runner.ts keeps the test files of one worker apart: a file that leaves changes behind, then one that looks for them.
// @vitest-environment node
import { execFile } from "node:child_process"
import path from "node:path"
import { expect, test } from "vitest"

const frontend = path.resolve(__dirname, "..")

/** What a vitest of their own prints for the sample files. */
function runSamples(): Promise<string> {
  const args = ["run", "--config", path.join(__dirname, "shared-worker/vitest.config.ts")]
  const inherited = Object.entries(process.env).filter(([name]) => !name.startsWith("VITEST") && name !== "FORCE_COLOR")
  const env = { ...Object.fromEntries(inherited), NO_COLOR: "1" } as unknown as NodeJS.ProcessEnv
  return new Promise((resolve) => {
    execFile(path.join(frontend, "node_modules/.bin/vitest"), args, { cwd: frontend, env }, (_error, stdout, stderr) => resolve(stdout + stderr))
  })
}

test("undoes what a file leaves behind, and fails that file for what cannot be undone", { timeout: 60_000 }, async () => {
  const output = await runSamples()

  expect(output).toMatch(/Tests +4 passed \(4\)/)
  expect(output).toMatch(/Test Files +1 failed \| 1 passed \(2\)/)
  expect(output).toMatch(/FAIL +1-leaking\.sample\.ts/)
  expect(output).toContain("a frame failed")
  expect(output).toContain("changed permanentGlobal for good")
})
