/** Factory routes against a stand-in `factory` CLI and core in a scratch dir (never the installed package). */
import { afterAll, beforeAll, describe, expect, test } from "bun:test";
import { chmod, mkdir, mkdtemp, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { handleFactory } from "../src/factory.ts";

/**
 * The stand-in `core.ts`: two actions, one per error path, a refusal with `detail`, the runner environment it was
 * given, and a throw that is no `FactoryError`.
 */
const STUB_CORE = `
export class FactoryError extends Error {
  constructor(code, message, detail) {
    super(message);
    this.code = code;
    if (detail !== undefined) this.detail = detail;
  }
}
export const ACTIONS = {
  "repos.list": { summary: "The registered repositories", params: { type: "object", required: [], properties: {} }, mutates: false },
};
export async function callAction(name, params, options) {
  if (name === "repos.list") return { repos: ["/git/repo"], params: params ?? null };
  if (name === "runner.env") return options.env;
  if (name === "remove unmerged") throw new FactoryError("refused", "task 6f1c has unmerged work", { force: true });
  if (name === "tasks.remove") return undefined;
  if (name === "crash") throw new Error("disk full");
  const [code, ...words] = name.split(" ");
  if (code === "unknown") throw new FactoryError("invalid", \`unknown action "\${name}"\`);
  throw new FactoryError(code, words.join(" "));
}
`;

let scratch: string;
let core: string;
let cli: string;
const savedCli = process.env.AGENT_FACTORY_CLI;

/** Make the stand-in CLI run `body` (a shell script) and count its runs in `<scratch>/cli-runs`. */
async function writeCli(body: string): Promise<void> {
  await writeFile(cli, `#!/bin/sh\necho run >> "${join(scratch, "cli-runs")}"\n${body}\n`);
  await chmod(cli, 0o755);
}

async function cliRuns(): Promise<number> {
  const runs = Bun.file(join(scratch, "cli-runs"));
  return (await runs.exists()) ? (await runs.text()).split("\n").filter(Boolean).length : 0;
}

beforeAll(async () => {
  scratch = await mkdtemp(join(tmpdir(), "pi-host-factory-"));
  core = join(scratch, "agent-factory", "src", "core.ts");
  cli = join(scratch, "factory");
  process.env.AGENT_FACTORY_CLI = cli;
  await Bun.write(join(scratch, "agent-factory", "package.json"), "{}");
});

afterAll(async () => {
  if (savedCli === undefined) delete process.env.AGENT_FACTORY_CLI;
  else process.env.AGENT_FACTORY_CLI = savedCli;
  await rm(scratch, { recursive: true, force: true });
});

/** Call the factory router (this file's import of it unless `router` is given) and return status and JSON body. */
async function call(
  method: string,
  path: string,
  body?: string,
  router = handleFactory,
): Promise<{ status: number; json: Record<string, unknown> }> {
  const url = new URL(`http://pi-host${path}`);
  const response = await router(new Request(url, { method, ...(body === undefined ? {} : { body }) }), url);
  if (!response) throw new Error(`factory did not handle ${method} ${path}`);
  return { status: response.status, json: (await response.json()) as Record<string, unknown> };
}

function callAction(action: string, params?: unknown, router = handleFactory): Promise<{ status: number; json: Record<string, unknown> }> {
  return call("POST", "/factory/call", JSON.stringify({ action, params }), router);
}

describe("factory routes", () => {
  /** Both routes answer 503 `factory_plugin_missing` naming the package's repository and `reason`. */
  async function expectMissing(reason: string): Promise<void> {
    for (const answer of [await call("GET", "/factory/actions"), await callAction("repos.list")]) {
      expect(answer.status).toBe(503);
      expect(answer.json.error).toBe("factory_plugin_missing");
      expect(answer.json.message).toContain("https://github.com/patrickab/agent-factory");
      expect(answer.json.message).toContain(reason);
    }
  }

  test("without the factory CLI both routes answer 503 naming the package's source", async () => {
    await expectMissing(cli);
  });

  test("a failing CLI is a missing factory", async () => {
    await writeCli('echo "broken install" >&2; exit 3');
    await expectMissing("exited with 3: broken install");
  });

  test("a CLI printing no absolute path is a missing factory, the answer shows what it printed", async () => {
    await writeCli('echo "warning: something"; echo "src/core.ts"');
    await expectMissing('printed no absolute path: "warning: something\\nsrc/core.ts"');
  });

  test("a CLI naming a core that does not exist is a missing factory", async () => {
    await writeCli(`echo "${core}"`);
    await expectMissing(core);
  });

  test("call and actions go to the core the CLI names, its errors map to their status", async () => {
    await Bun.write(core, STUB_CORE);

    const actions = await call("GET", "/factory/actions");
    expect(actions.status).toBe(200);
    expect(Object.keys(actions.json.actions as object)).toEqual(["repos.list"]);

    expect(await callAction("repos.list", { repo: "/x" })).toEqual({ status: 200, json: { result: { repos: ["/git/repo"], params: { repo: "/x" } } } });
    expect(await callAction("tasks.remove")).toEqual({ status: 200, json: { result: null } });
    const statuses = { invalid: 400, not_found: 404, busy: 409, refused: 409, failed: 500 };
    for (const [code, status] of Object.entries(statuses)) {
      expect(await callAction(`${code} it went wrong`)).toEqual({ status, json: { error: code, message: "it went wrong" } });
    }
    expect(await callAction("unknown")).toEqual({ status: 400, json: { error: "invalid", message: 'unknown action "unknown"' } });
    expect(await callAction("crash")).toEqual({ status: 500, json: { error: "failed", message: "disk full" } });
    expect(await callAction("remove unmerged")).toEqual({
      status: 409,
      json: { error: "refused", message: "task 6f1c has unmerged work", detail: { force: true } },
    });
  });

  test("the core's path is asked once and kept across calls", async () => {
    const runs = await cliRuns();
    await writeCli("exit 1");
    expect((await call("GET", "/factory/actions")).status).toBe(200);
    expect((await callAction("repos.list")).status).toBe(200);
    expect(await cliRuns()).toBe(runs);
  });

  test("a body without an action is invalid, a wrong method is refused, other paths are not the factory's", async () => {
    expect((await call("POST", "/factory/call", "not json")).json.error).toBe("invalid");
    expect((await call("POST", "/factory/call", JSON.stringify({ params: {} }))).status).toBe(400);
    expect((await call("GET", "/factory/call")).status).toBe(405);
    expect((await call("POST", "/factory/actions")).status).toBe(405);
    const url = new URL("http://pi-host/factory/draft");
    expect(await handleFactory(new Request(url), url)).toBeUndefined();
  });
});

/** The stand-in core of the package tests: its actions come from a second module of its package. */
const PACKAGE_CORE = `
import { ACTIONS } from "./actions.ts";
export { ACTIONS };
export class FactoryError extends Error {}
export async function callAction() {
  return "ok";
}
`;

const PACKAGE_ACTIONS = `export const ACTIONS = { "repos.list": {} };\n`;

describe("a factory package changed after the import", () => {
  let packages = 0;

  /**
   * A fresh package (core, second module, `package.json`, `bun.lock`, `node_modules`, `.git`, `.runs`), the CLI naming
   * its core, and a fresh instance of the router: a `factory_restart_required` sticks for its module's lifetime.
   */
  async function freshPackage(): Promise<{ root: string; router: typeof handleFactory }> {
    packages += 1;
    const root = join(scratch, `package-${packages}`);
    await Bun.write(join(root, "src", "core.ts"), PACKAGE_CORE);
    await Bun.write(join(root, "src", "actions.ts"), PACKAGE_ACTIONS);
    await Bun.write(join(root, "package.json"), "{}");
    await Bun.write(join(root, "bun.lock"), "{}");
    for (const ignored of ["node_modules", ".git", ".runs"]) await Bun.write(join(root, ignored, "file"), "x");
    await writeCli(`echo "${join(root, "src", "core.ts")}"`);
    const { handleFactory: router } = (await import(`../src/factory.ts?package=${packages}`)) as typeof import("../src/factory.ts");
    return { root, router };
  }

  /** Both routes answer 503 `factory_restart_required` naming both ways to restart pi-host. */
  async function expectRestartRequired(router: typeof handleFactory): Promise<void> {
    for (const answer of [await call("GET", "/factory/actions", undefined, router), await callAction("repos.list", undefined, router)]) {
      expect(answer.status).toBe(503);
      expect(answer.json.error).toBe("factory_restart_required");
      expect(answer.json.message).toContain("gigachad-bot-pi-host.service");
      expect(answer.json.message).toContain("run-pi-host.sh");
    }
  }

  test("an unchanged package keeps answering from the loaded core, ignored directories do not count", async () => {
    const { root, router } = await freshPackage();
    const runs = await cliRuns();
    for (let round = 0; round < 2; round += 1) {
      expect(await call("GET", "/factory/actions", undefined, router)).toEqual({ status: 200, json: { actions: { "repos.list": {} } } });
      expect(await callAction("repos.list", undefined, router)).toEqual({ status: 200, json: { result: "ok" } });
      for (const ignored of ["node_modules", ".git", ".runs"]) await writeFile(join(root, ignored, "added"), "y");
    }
    expect(await cliRuns()).toBe(runs + 1);
  });

  const changes: Record<string, (root: string) => Promise<unknown>> = {
    "the second module changes": (root) => writeFile(join(root, "src", "actions.ts"), PACKAGE_ACTIONS.replace("repos.list", "repos.add")),
    "core.ts changes": (root) => writeFile(join(root, "src", "core.ts"), `${PACKAGE_CORE}\nexport const VERSION = 2;\n`),
    "a file is added": (root) => writeFile(join(root, "src", "added.ts"), ""),
    "a file is removed": (root) => rm(join(root, "bun.lock")),
    "the package is moved": (root) => rename(root, `${root}-moved`),
  };
  for (const [change, apply] of Object.entries(changes)) {
    test(`${change}: both routes answer 503 factory_restart_required, and stay so`, async () => {
      const { root, router } = await freshPackage();
      expect((await call("GET", "/factory/actions", undefined, router)).status).toBe(200);

      await apply(root);
      await expectRestartRequired(router);
      await expectRestartRequired(router);
    });
  }

  test("a package changed during the first import answers 503 on the first call", async () => {
    const { root, router } = await freshPackage();
    const selfChanging = `${PACKAGE_CORE}\nawait Bun.write(${JSON.stringify(join(root, "src", "added.ts"))}, "");\n`;
    await writeFile(join(root, "src", "core.ts"), selfChanging);

    await expectRestartRequired(router);
  });

  test("a restart stays required after the package is changed back", async () => {
    const { root, router } = await freshPackage();
    expect((await call("GET", "/factory/actions", undefined, router)).status).toBe(200);
    await mkdir(join(root, "docs"));
    await writeFile(join(root, "docs", "added.md"), "");
    await expectRestartRequired(router);

    await rm(join(root, "docs"), { recursive: true });
    await expectRestartRequired(router);
  });
});

/** The stand-in core of the restart tests: `hold` answers once the test resolves `globalThis.heldFactoryCall`. */
const HOLDING_CORE = `
export const ACTIONS = { hold: {} };
export class FactoryError extends Error {}
export async function callAction(name) {
  if (name === "hold") await globalThis.heldFactoryCall;
  return "ok";
}
`;

describe("POST /factory/restart", () => {
  let routers = 0;

  /** A fresh router instance (a pending restart sticks for its module's lifetime) over the holding core, and its restarts. */
  async function freshRouter(): Promise<{ route: (method: string, path: string, body?: string) => ReturnType<typeof call>; restarts: () => number }> {
    routers += 1;
    const corePath = join(scratch, `restart-${routers}`, "src", "core.ts");
    await Bun.write(corePath, HOLDING_CORE);
    await Bun.write(join(scratch, `restart-${routers}`, "package.json"), "{}");
    await writeCli(`echo "${corePath}"`);
    const { handleFactory: router } = (await import(`../src/factory.ts?restart=${routers}`)) as typeof import("../src/factory.ts");
    let restartCount = 0;
    const restart = (): void => {
      restartCount += 1;
    };
    return {
      route: (method, path, body) => call(method, path, body, (request, url) => router(request, url, restart)),
      restarts: () => restartCount,
    };
  }

  /** Let the restart timer of the router run. */
  const nextTick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 10));

  test("with no call in flight it answers 202 and restarts at once, a second request restarts nothing more", async () => {
    const { route, restarts } = await freshRouter();
    expect(await route("POST", "/factory/restart")).toEqual({ status: 202, json: { pendingCalls: 0 } });
    await nextTick();
    expect(restarts()).toBe(1);

    expect(await route("POST", "/factory/restart")).toEqual({ status: 202, json: { pendingCalls: 0 } });
    await nextTick();
    expect(restarts()).toBe(1);
    expect((await route("GET", "/factory/restart")).status).toBe(405);
  });

  test("with a call in flight it restarts once that call ended, new factory requests answer 503 meanwhile", async () => {
    const { route, restarts } = await freshRouter();
    let release = (): void => {};
    (globalThis as { heldFactoryCall?: Promise<void> }).heldFactoryCall = new Promise<void>((resolve) => {
      release = resolve;
    });
    const held = route("POST", "/factory/call", JSON.stringify({ action: "hold" }));
    await nextTick();

    expect(await route("POST", "/factory/restart")).toEqual({ status: 202, json: { pendingCalls: 1 } });
    for (const answer of [await route("POST", "/factory/call", JSON.stringify({ action: "hold" })), await route("GET", "/factory/actions")]) {
      expect(answer.status).toBe(503);
      expect(answer.json.error).toBe("factory_restart_required");
    }
    await nextTick();
    expect(restarts()).toBe(0);

    release();
    expect(await held).toEqual({ status: 200, json: { result: "ok" } });
    await nextTick();
    expect(restarts()).toBe(1);
  });

  test("without a restart handed in the route is no factory route", async () => {
    const url = new URL("http://pi-host/factory/restart");
    expect(await handleFactory(new Request(url, { method: "POST" }), url)).toBeUndefined();
  });
});
