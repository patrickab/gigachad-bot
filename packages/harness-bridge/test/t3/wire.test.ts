// The wire client against a real t3 server started by the rig; one server is shared by the file and
// stopped by its last test.
import { afterAll, beforeAll, expect, test } from "bun:test";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { openWire, WireError, type Wire } from "../../src/t3/wire";
import { isProcessAlive, startT3Server, type T3Server } from "../support/t3Server";

const SERVER_START_TIMEOUT_MS = 90_000;
const UNREACHABLE_URL = "http://127.0.0.1:1";

let server: T3Server;
let wire: Wire;
let workspace: string;

beforeAll(
  async () => {
    const startedAt = performance.now();
    server = await startT3Server();
    console.info(`t3 server ready after ${Math.round(performance.now() - startedAt)} ms`);
    wire = await openWire(server);
    workspace = await mkdtemp(join(tmpdir(), "harness-bridge-workspace-"));
  },
  { timeout: SERVER_START_TIMEOUT_MS },
);

afterAll(async () => {
  wire?.close();
  await server?.stop();
  if (workspace) await rm(workspace, { recursive: true, force: true });
});

async function wireErrorOf(operation: Promise<unknown>): Promise<WireError> {
  const error = await operation.then(
    () => undefined,
    (rejection: unknown) => rejection,
  );
  expect(error).toBeInstanceOf(WireError);
  return error as WireError;
}

test("a wrong token is refused", async () => {
  const error = await wireErrorOf(openWire({ url: server.url, token: "wrong-token" }));
  expect(error.kind).toBe("unauthorized");
});

test("an unreachable URL is not reachable", async () => {
  const error = await wireErrorOf(openWire({ url: UNREACHABLE_URL, token: server.token }));
  expect(error.kind).toBe("unavailable");
});

test("server.getConfig lists the provider instance pi-bare", async () => {
  type ServerConfig = { providers: { instanceId: string; driver: string }[] };
  const config = await wire.call<ServerConfig>("server.getConfig", {});
  const piBare = config.providers.find((provider) => provider.instanceId === "pi-bare");
  expect(piBare?.driver).toBe("pi");
});

test("a created thread is the first value of its subscription, and ending it keeps the wire usable", async () => {
  const project = await wire.call<{ id: string }>("projects.mutate", {
    type: "project.create",
    commandId: "command-create-project",
    projectId: "project-wire-test",
    title: "Wire test",
    workspaceRoot: workspace,
  });
  const launch = await wire.call<{ threadId: string }>("orchestration.launchThread", {
    commandId: "command-launch-thread",
    threadId: "thread-wire-test",
    projectId: project.id,
    title: "Wire test thread",
    modelSelection: { instanceId: "pi-bare", model: "default" },
    runtimeMode: "full-access",
    interactionMode: "default",
    workspaceStrategy: { type: "existing_worktree", worktreePath: workspace },
  });

  let firstValue: unknown;
  for await (const value of wire.stream("orchestration.subscribeThread", { threadId: launch.threadId })) {
    firstValue = value;
    break;
  }

  expect(JSON.stringify(firstValue)).toContain(launch.threadId);
  const config = await wire.call<{ providers: unknown[] }>("server.getConfig", {});
  expect(config.providers.length).toBeGreaterThan(0);
});

test("a failing RPC rejects with the server's error", async () => {
  const error = await wireErrorOf(
    wire.call("orchestration.getThreadProjection", { threadId: "thread-that-does-not-exist" }),
  );
  expect(error.kind).toBe("rpc_failed");
  expect(error.serverError).toHaveProperty("_tag");
});

test("after the rig stops, the server's process is gone", async () => {
  wire.close();
  await server.stop();
  expect(isProcessAlive(server.pid)).toBe(false);
  expect(isProcessAlive(-server.pid)).toBe(false);
});
