// What a program loads by importing `harness-bridge/pi`: the client without the code of the background service, which
// runs in a process of its own. Read from the module registry of a fresh process, since this one shares its registry
// with other tests.
import { expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { join } from "node:path";
import { promisify } from "node:util";

const LIST_LOADED_MODULES = `await import("harness-bridge/pi"); console.log(Object.keys(require.cache).join("\\n"));`;
const PACKAGE_ROOT = join(import.meta.dir, "../..");

test("importing harness-bridge/pi loads no module of the service", async () => {
  const { stdout } = await promisify(execFile)(process.execPath, ["-e", LIST_LOADED_MODULES], { cwd: PACKAGE_ROOT });
  const loadedModules = stdout.trim().split("\n");

  expect(loadedModules).toContain(join(PACKAGE_ROOT, "src/pi/client.ts"));
  expect(loadedModules.filter((path) => path.includes("/src/pi/service/"))).toEqual([]);
});
