/**
 * What a test run leaves behind: nothing, however it ends. Each case starts a `bun test` of its own with the preload
 * (`test-preload.ts`) in a temp dir of its own; its watcher cleans up after that run while this one goes on.
 */
import { expect, test } from "bun:test";
import { existsSync, mkdtempSync, readdirSync, readFileSync, rmdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { until } from "./task/core-test-kit.ts";

// The process left behind gets no `env` and keeps bringing its folder back, as a runner's late writes do.
const LEAKING_TEST = `import { test } from "bun:test";
import { chmodSync, mkdirSync, mkdtempSync, renameSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
test("leaks", async () => {
  const folder = mkdtempSync(join(tmpdir(), "leak-"));
  const checkout = join(folder, "checkout");
  mkdirSync(checkout);
  writeFileSync(join(checkout, "file"), "");
  chmodSync(checkout, 0o555);
  const writer = Bun.spawn(["sh", "-c", 'while :; do mkdir -p "$1"; sleep 0.05; done', "sh", join(folder, "late")], { detached: true, stdio: ["ignore", "ignore", "ignore"] });
  writer.unref();
  writeFileSync("report.tmp", JSON.stringify({ pid: writer.pid, folder }));
  renameSync("report.tmp", "report.json");
  if (process.env.LEAK_HANGS === "1") await Bun.sleep(600_000);
});
`;

test.each([
  { ending: "ends by itself", isKilled: false },
  { ending: "is killed", isKilled: true },
])("a run that $ending leaves no folder and no process", async ({ isKilled }) => {
  const caseDir = mkdtempSync(join(tmpdir(), "c-"));
  // Directly in `/tmp`, whatever `TMPDIR` is: the preload leaves a temp dir with a long path (`MAX_TEMP_DIR_BYTES`).
  const childTempDir = mkdtempSync("/tmp/t");
  writeFileSync(join(caseDir, "leak.test.ts"), LEAKING_TEST);
  const run = Bun.spawn(["bun", "test", "--preload", join(import.meta.dirname, "test-preload.ts"), "./leak.test.ts"], {
    cwd: caseDir,
    env: { ...process.env, TMPDIR: childTempDir, LEAK_HANGS: isKilled ? "1" : "0" },
    stdio: ["ignore", "ignore", "ignore"],
  });
  const reportPath = join(caseDir, "report.json");
  await until(() => existsSync(reportPath));
  const { pid, folder } = JSON.parse(readFileSync(reportPath, "utf8")) as { pid: number; folder: string };
  expect(folder).toStartWith(childTempDir);
  if (isKilled) run.kill("SIGKILL");
  expect(await run.exited).toBe(isKilled ? 137 : 0);

  await until(() => !existsSync(`/proc/${pid}`));
  await until(() => !existsSync(folder) && readdirSync(childTempDir).length === 0);
  rmdirSync(childTempDir);
});
