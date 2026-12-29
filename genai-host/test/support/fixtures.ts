/**
 * Test support around genai-host's subjects: throwaway folders, environment variables, a served or called engine
 * bridge and fakes of what stands beside it. What a test or its `beforeEach` sets up here is undone when the test ends;
 * none of it may run in a `beforeAll`.
 */
import { onTestFinished } from "bun:test";
import { createHash } from "node:crypto";
import { chmodSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { EngineError } from "harness-bridge";
import { EVENTS_PATH, type EngineBridge, type EngineSocketData } from "../../src/engine/index";
import type { ThreadConfig } from "../../src/engine/roleDefinition";
import { writeAtomically } from "../../src/json";

export function temporaryFolder(prefix = "genai-host-"): string {
  const folder = mkdtempSync(join(tmpdir(), prefix));
  onTestFinished(() => rmSync(folder, { recursive: true, force: true }));
  return folder;
}

const environmentBefore = new Map<string, string | undefined>();

/** Sets `name`, or unsets it with `undefined`, until the test ends. */
export function setEnvironment(name: string, value: string | undefined): void {
  if (!environmentBefore.has(name)) {
    environmentBefore.set(name, process.env[name]);
    onTestFinished(() => {
      assignEnvironment(name, environmentBefore.get(name));
      environmentBefore.delete(name);
    });
  }
  assignEnvironment(name, value);
}

function assignEnvironment(name: string, value: string | undefined): void {
  if (value === undefined) delete process.env[name];
  else process.env[name] = value;
}

type RouteHandler = (request: Request, url: URL) => Response | undefined | Promise<Response | undefined>;

/** Hands `handle` a request for `path` without a server, a POST if it has a `body`. */
export async function requestRoute(handle: RouteHandler, path: string, body?: unknown): Promise<Response> {
  const url = new URL(`http://genai-host${path}`);
  const init = body === undefined ? {} : { method: "POST", body: JSON.stringify(body) };
  const response = await handle(new Request(url, init), url);
  if (!response) throw new Error(`No route for ${path}`);
  return response;
}

export function callBridge(bridge: EngineBridge, method: string, args: unknown[]): Promise<Response> {
  return requestRoute(bridge.handle, "/engine/call", { method, args });
}

/** Serves `bridge` over HTTP and its event socket until the test ends. */
export function serveBridge(bridge: EngineBridge) {
  const server = Bun.serve<EngineSocketData>({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request, current) {
      const url = new URL(request.url);
      if (url.pathname === EVENTS_PATH) return bridge.upgrade(request, url, current);
      return (await bridge.handle(request, url)) ?? new Response("not found", { status: 404 });
    },
    websocket: bridge.websocket,
  });
  onTestFinished(() => void server.stop(true));
  const address = `127.0.0.1:${server.port}`;
  const call = (method: string, args: unknown[]) =>
    fetch(`http://${address}/engine/call`, { method: "POST", body: JSON.stringify({ method, args }) });
  return { address, call };
}

const THREAD_CONFIG_ROUTE = /^\/api\/internal\/tools\/threads\/([^/]+)\/config$/;

/**
 * A backend answering threads' config route from `records` until the test ends, which takes one new record per thread
 * and adds it to `posts`. Answers its URL.
 */
export function fakeThreadConfigBackend(records: Map<string, ThreadConfig>, posts: ThreadConfig[] = []): string {
  const server = Bun.serve({
    hostname: "127.0.0.1",
    port: 0,
    async fetch(request) {
      const threadId = THREAD_CONFIG_ROUTE.exec(new URL(request.url).pathname)?.[1];
      if (threadId === undefined) return new Response("not found", { status: 404 });
      const record = records.get(threadId);
      if (request.method === "GET") return record ? Response.json(record) : Response.json({ detail: "no record" }, { status: 404 });
      if (record) return Response.json({ detail: "exists" }, { status: 409 });
      const created = (await request.json()) as ThreadConfig;
      posts.push(created);
      records.set(threadId, created);
      return Response.json(created, { status: 201 });
    },
  });
  onTestFinished(() => void server.stop(true));
  return `http://127.0.0.1:${server.port}`;
}

/**
 * Makes `AGENT_FACTORY_CLI` a command that prints `answer` (an object as JSON) and exits with `exitCode`. Answers the
 * arguments of its last call.
 */
export function fakeFactoryCommand(answer: string | object, exitCode = 0): () => Promise<string[]> {
  const folder = temporaryFolder("fake-factory-");
  const command = join(folder, "factory");
  const argumentsFile = join(folder, "arguments");
  const output = typeof answer === "string" ? answer : JSON.stringify(answer);
  writeFileSync(command, `#!/bin/sh\nprintf '%s\\n' "$@" > '${argumentsFile}'\nprintf '%s\\n' '${output}'\nexit ${exitCode}\n`);
  chmodSync(command, 0o755);
  setEnvironment("AGENT_FACTORY_CLI", command);
  return async () => (await Bun.file(argumentsFile).text()).trimEnd().split("\n");
}

export function missingFactoryCommand(): void {
  setEnvironment("AGENT_FACTORY_CLI", join(temporaryFolder("fake-factory-"), "missing"));
}

/** The data of the first `message` event of a stream, which may stay open. */
export async function firstStreamMessage<Message>(response: Response): Promise<Message> {
  let received = "";
  for await (const chunk of response.body!.pipeThrough(new TextDecoderStream())) {
    received += chunk;
    const data = /event: message\ndata: (.*)\n\n/.exec(received)?.[1];
    if (data !== undefined) return JSON.parse(data) as Message;
  }
  throw new Error("The event stream ended without a message");
}

export async function rejectionCode(promise: Promise<unknown>): Promise<string> {
  const error = await promise.then(
    () => undefined,
    (reason: unknown) => reason,
  );
  if (!(error instanceof EngineError)) throw new Error(`expected an EngineError, got ${String(error)}`);
  return error.code;
}

/** The file name the threads store gives a thread's transcript. */
export const hashed = (name: string) => createHash("sha256").update(name).digest("hex");

/** Writes a file of the threads store. */
export function writeJson(path: string, content: object): Promise<void> {
  return writeAtomically(path, JSON.stringify({ version: 1, ...content }));
}
