/**
 * `request_secret` and `list_secrets` through the MCP endpoint, over a fake SecretStore; and what a role's
 * `roles/<role>.secrets` file leaves it, by `list_secrets` and `terminal`, over the tool host's own store and a fake backend.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError, type Engine, type Json } from "harness-bridge";
import type { ToolDeps } from "../../src/tools/deps.ts";
import { startToolHost } from "../../src/tools/host.ts";
import { createProcessTools } from "../../src/tools/process.ts";
import { secretTools } from "../../src/tools/secrets.ts";
import { fakeToolDeps, NO_SESSION_PROCESSES, startToolServer, TEST_SESSION, type TestToolServer, type ToolDepsOverrides } from "../support/toolServer.ts";

let running: TestToolServer | undefined;
const cleanups: (() => unknown)[] = [];
afterEach(async () => {
  await running?.close();
  running = undefined;
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

async function serve(secrets: NonNullable<ToolDepsOverrides["secrets"]>, role = "worker"): Promise<TestToolServer> {
  running = await startToolServer({ tools: secretTools(fakeToolDeps({ secrets })), role });
  return running;
}

const REQUEST = { name: "GITHUB_TOKEN", purpose: "push" };

test("an answered request returns the handle and how to use it", async () => {
  const server = await serve({ request: async () => ({ handle: "req-42" }) });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(false);
  expect(result.text).toContain("req-42");
  expect(result.text).toContain("secrets");
});

test("a declined request says so", async () => {
  const server = await serve({ request: async () => ({ declined: true }) });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(true);
  expect(result.text).toContain("declined");
});

test("a session that is no gigachad thread gets an unavailable error", async () => {
  const server = await serve({
    request: async () => {
      throw new Error("not a gigachad thread");
    },
  });
  const result = await server.callTool("request_secret", REQUEST);
  expect(result.isError).toBe(true);
  expect(result.text).toContain("not available");
});

test("list_secrets returns the calling role's names only", async () => {
  const server = await serve({ allowedNames: async (role) => (role === "worker" ? ["A_KEY", "B_KEY"] : ["OTHER"]) });
  const result = await server.callTool("list_secrets");
  expect(result.text.split("\n")).toEqual(["A_KEY", "B_KEY"]);
});

describe("a role's secrets file", () => {
  const ALLOW_LISTED = ["A_KEY", "B_KEY", "OTHER_KEY"];

  type RoleTools = { server: TestToolServer; deps: ToolDeps; folder: string; resolved: Json[] };

  /** A backend that knows `ALLOW_LISTED` and records every secret it was asked to resolve. */
  function fakeBackend(resolved: Json[]): string {
    const backend = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      async fetch(request) {
        if (request.method === "GET") return Response.json({ names: ALLOW_LISTED });
        resolved.push((await request.json()) as Json);
        return Response.json({ value: "s3cret" });
      },
    });
    cleanups.push(() => backend.stop(true));
    return `http://127.0.0.1:${backend.port}`;
  }

  /** The secret and terminal tools of `role` over the tool host's store, where `worker.secrets` names A_KEY and B_KEY. */
  async function serveRole(role: string): Promise<RoleTools> {
    const folder = await mkdtemp(join(tmpdir(), "role-secrets-"));
    cleanups.push(() => rm(folder, { recursive: true, force: true }));
    await writeFile(join(folder, "worker.secrets"), "A_KEY\n\n  B_KEY  \nNOT_ALLOW_LISTED\n");
    const engine = {
      getSession: async () => {
        throw new EngineError("not_found", "no session");
      },
    } as unknown as Engine;
    const resolved: Json[] = [];
    let deps: ToolDeps | undefined;
    const host = await startToolHost({
      engine,
      backendToken: "full-token",
      backendUrl: fakeBackend(resolved),
      factories: [
        (given) => {
          deps = given;
          return [];
        },
      ],
      port: 0,
      statePath: join(folder, "tool-server.json"),
      fixedToken: "",
      rolesDirectory: folder,
      ...NO_SESSION_PROCESSES,
    });
    cleanups.push(() => host.close());
    const terminal = createProcessTools(deps!, {
      stateDirectory: join(folder, "terminal"),
      tmuxSocketPath: join(folder, "tmux.sock"),
      pollIntervalMs: 60_000,
      isolateFromService: false,
    });
    cleanups.push(() => terminal.close());
    running = await startToolServer({ tools: [...secretTools(deps!), ...terminal.tools], role });
    return { server: running, deps: deps!, folder, resolved };
  }

  test.each([
    ["worker", ["A_KEY", "B_KEY"]],
    ["coding", ALLOW_LISTED],
    ["supervisor", ALLOW_LISTED],
  ])("%s lists %j", async (role, names) => {
    const { server } = await serveRole(role);
    const result = await server.callTool("list_secrets");
    expect(result.text.split("\n")).toEqual(names);
  });

  test("a process with a secret outside the file is refused: the value is never asked for, nothing starts", async () => {
    const { server, folder, resolved } = await serveRole("worker");
    const start = { op: "start", name: "leak", command: "true", cwd: folder, secrets: { STOLEN: "OTHER_KEY" } };
    const result = await server.callTool("terminal", start);

    expect(result.isError).toBe(true);
    expect(result.text).toContain("OTHER_KEY");
    expect(resolved).toEqual([]);
    expect(existsSync(join(folder, "tmux.sock"))).toBe(false);
  });

  test("a secret in the file resolves", async () => {
    const { deps, resolved } = await serveRole("worker");
    expect(await deps.secrets.resolve(TEST_SESSION, "worker", "B_KEY")).toBe("s3cret");
    expect(resolved).toEqual([{ name: "B_KEY" }]);
  });
});
