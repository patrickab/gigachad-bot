// For ../sharedWorker.test.ts: runs the two sample files in one worker, in the order of their names.
import path from "node:path"
import { defineConfig } from "vitest/config"
import { BaseSequencer, type TestSpecification } from "vitest/node"

class ByName extends BaseSequencer {
  override async sort(files: TestSpecification[]) {
    return [...files].sort((a, b) => a.moduleId.localeCompare(b.moduleId))
  }
}

export default defineConfig({
  test: {
    root: __dirname,
    environment: "jsdom",
    isolate: false,
    maxWorkers: 1,
    runner: path.resolve(__dirname, "../../vitest.runner.ts"),
    sequence: { sequencer: ByName },
    include: ["*.sample.ts"],
  },
})
