// What only the OMP adapter does: forwarding unchanged, reading the gateway's SSE and errors, finding, starting and stopping OMP.
// The services are the fake `omp` of `fakeOmp.ts`, real processes on loopback ports; a test that starts them proves that close ends them.
import { afterEach, expect, test } from "bun:test";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Completer, CompletionChunk, CompletionRequest, StreamFailure } from "../../src/index";
import { createOmpBridge, type OmpAddresses } from "../../src/omp/index";
import { createOmpHome, type OmpHome, OWN_GATEWAY_COMPLETION, type RunningOmpGateway, startOmpGateway } from "./ompHome";

const REQUEST: CompletionRequest = { model: "anthropic/claude", messages: [{ role: "user", content: "hello" }] };
const STREAM_REQUEST: CompletionRequest = { ...REQUEST, stream: true };
const NO_ABORT = new AbortController().signal;

const cleanups: (() => void | Promise<void>)[] = [];
afterEach(async () => {
  for (const cleanup of cleanups.splice(0).reverse()) await cleanup();
});

function gatewayAnswering(answer: (request: Request) => Response | Promise<Response>): RunningOmpGateway {
  const gateway = startOmpGateway(answer);
  cleanups.push(() => gateway.close());
  return gateway;
}

const chunkSaying = (content: string) => ({
  id: "chunk",
  object: "chat.completion.chunk",
  created: 0,
  model: "claude",
  choices: [{ index: 0, delta: { content }, finish_reason: null }],
});
const frame = (value: unknown) => `data: ${typeof value === "string" ? value : JSON.stringify(value)}\n\n`;

async function openChunks(completer: Completer): Promise<AsyncIterator<CompletionChunk | StreamFailure>> {
  const result = await completer.complete(STREAM_REQUEST, NO_ABORT);
  if (result.type !== "stream") throw new Error("expected a stream");
  return result.chunks[Symbol.asyncIterator]();
}

async function remainingValues(chunks: AsyncIterator<unknown>): Promise<unknown[]> {
  const values: unknown[] = [];
  for (let next = await chunks.next(); !next.done; next = await chunks.next()) values.push(next.value);
  return values;
}

const rejectionOf = (completer: Completer, request: CompletionRequest) =>
  completer.complete(request, NO_ABORT).then(
    () => undefined,
    (error: unknown) => error,
  );

// Forwarding and reading

test("fields the contract does not name pass unchanged in both directions", async () => {
  const message = { role: "user" as const, content: "hi", name: "Ada" };
  const request = { ...REQUEST, service_tier: "flex", messages: [message] };
  const answer = { ...OWN_GATEWAY_COMPLETION, system_fingerprint: null, x_extra: { nested: [1] } };
  let received: unknown;
  const { completer } = gatewayAnswering(async (httpRequest) => {
    received = await httpRequest.json();
    return Response.json(answer);
  });
  expect(await completer.complete(request, NO_ABORT)).toEqual({ type: "completion", completion: answer });
  expect(received).toEqual(request);
});

test("unknown fields of a chunk pass unchanged", async () => {
  const chunk = { ...chunkSaying("hi"), service_tier: "flex", x_extra: { nested: [1] } };
  const { completer } = gatewayAnswering(() => new Response(frame(chunk) + frame("[DONE]")));
  expect(await remainingValues(await openChunks(completer))).toEqual([chunk]);
});

test.each([REQUEST, STREAM_REQUEST])("an upstream JSON error keeps its status and whole body (%#)", async (request) => {
  const body = { error: { message: "slow down", type: "rate_limit_error", code: null }, request_id: "r1" };
  const { completer } = gatewayAnswering(() => Response.json(body, { status: 429 }));
  expect(await rejectionOf(completer, request)).toMatchObject({ status: 429, message: "slow down", body });
});

test("an upstream error that is not JSON keeps its status and carries no body", async () => {
  const { completer } = gatewayAnswering(() => new Response("bad gateway", { status: 502 }));
  expect(await rejectionOf(completer, REQUEST)).toMatchObject({ status: 502, message: "bad gateway", body: undefined });
});

test("an answer with an error status is not repeated", async () => {
  let requestCount = 0;
  const { completer } = gatewayAnswering(() => {
    requestCount += 1;
    return new Response("unavailable", { status: 503 });
  });
  expect(await rejectionOf(completer, REQUEST)).toMatchObject({ status: 503 });
  expect(requestCount).toBe(1);
});

test("an aborted request is not repeated", async () => {
  const abort = new AbortController();
  const callerLeft = new Error("caller left");
  let requestCount = 0;
  const { completer } = gatewayAnswering(() => {
    requestCount += 1;
    abort.abort(callerLeft);
    return new Promise<Response>(() => {});
  });
  expect(await completer.complete(REQUEST, abort.signal).catch((error: unknown) => error)).toBe(callerLeft);
  // A completion after it shows that nothing else reached the gateway in between.
  const laterAbort = new AbortController();
  const later = completer.complete(REQUEST, laterAbort.signal).catch(() => undefined);
  while (requestCount < 2) await Bun.sleep(5);
  laterAbort.abort();
  await later;
  expect(requestCount).toBe(2);
});

test("frames split across reads arrive whole", async () => {
  const bytes = new TextEncoder().encode(frame(chunkSaying("first")) + frame(chunkSaying("grün")) + frame("[DONE]"));
  const middleOfUmlaut = bytes.indexOf(0xc3) + 1;
  const firstPartRead = Promise.withResolvers<void>();
  const { completer } = gatewayAnswering(
    () =>
      new Response(
        new ReadableStream({
          async start(controller) {
            controller.enqueue(bytes.slice(0, middleOfUmlaut));
            await firstPartRead.promise;
            controller.enqueue(bytes.slice(middleOfUmlaut));
            controller.close();
          },
        }),
      ),
  );
  const chunks = await openChunks(completer);
  expect((await chunks.next()).value).toEqual(chunkSaying("first"));
  firstPartRead.resolve();
  expect(await remainingValues(chunks)).toEqual([chunkSaying("grün")]);
});

test("a provider's refusal after the gateway's 200 is the role chunk and the unchanged failure", async () => {
  const roleChunk = { ...chunkSaying(""), choices: [{ index: 0, delta: { role: "assistant" }, finish_reason: null }] };
  const failure = { error: { message: "429 rate limited", type: "upstream_error" } };
  const { completer } = gatewayAnswering(() => new Response(frame(roleChunk) + frame(failure)));
  expect(await remainingValues(await openChunks(completer))).toEqual([roleChunk, failure]);
});

const ONE_FAILURE = [{ error: { message: expect.any(String), type: "gateway_error" } }];

test("a connection lost mid-stream is one last failure", async () => {
  const body = new ReadableStream({ start: (controller) => controller.enqueue(new TextEncoder().encode(frame(chunkSaying("hi")))) });
  const gateway = gatewayAnswering(() => new Response(body));
  const chunks = await openChunks(gateway.completer);
  expect((await chunks.next()).value).toEqual(chunkSaying("hi"));
  await gateway.stop();
  expect(await remainingValues(chunks)).toEqual(ONE_FAILURE);
});

test("a stream that ends without its end marker is one last failure", async () => {
  const { completer } = gatewayAnswering(() => new Response(frame(chunkSaying("hi"))));
  expect(await remainingValues(await openChunks(completer))).toEqual([chunkSaying("hi"), ...ONE_FAILURE]);
});

// Finding OMP

const UNUSED_ADDRESSES: OmpAddresses = { broker: "127.0.0.1:1", gateway: "127.0.0.1:1" };

function ompHome(addresses = UNUSED_ADDRESSES): OmpHome {
  const home = createOmpHome(addresses);
  cleanups.push(() => home.remove());
  return home;
}

test.each([
  { installation: "a complete installation", removed: undefined, switches: {}, hasBridge: true },
  { installation: "no omp executable", removed: join("bin", "omp"), switches: {}, hasBridge: false },
  { installation: "no credential store", removed: join("agent", "agent.db"), switches: {}, hasBridge: false },
  { installation: "the gateway switched off", removed: undefined, switches: { GENAI_HOST_OMP_GATEWAY: "0" }, hasBridge: false },
])("$installation: bridge $hasBridge", ({ removed, switches, hasBridge }) => {
  const home = ompHome();
  if (removed) rmSync(join(home.directory, removed));
  const bridge = createOmpBridge({ addresses: home.addresses, environment: { ...home.environment, ...switches } });
  expect(bridge !== undefined).toBe(hasBridge);
});

// Starting, reusing and stopping the services

function freeBind(): string {
  const server = Bun.listen({ hostname: "127.0.0.1", port: 0, socket: { data() {} } });
  server.stop(true);
  return `127.0.0.1:${server.port}`;
}

const isAnswering = (address: string) =>
  fetch(`http://${address}`).then(
    () => true,
    () => false,
  );

const pidPath = (home: OmpHome, service: string) => join(home.directory, `${service}.pid`);

function isRunning(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

/** The pid of a started service; the test's cleanup ends it should the bridge not have done so. */
function pidOf(home: OmpHome, service: string): number {
  const pid = Number(readFileSync(pidPath(home, service), "utf8"));
  cleanups.push(() => void (isRunning(pid) && process.kill(pid, "SIGKILL")));
  return pid;
}

/** The pids of every start of a service, in order. */
const startedPids = (home: OmpHome, service: string) =>
  readFileSync(join(home.directory, `${service}.starts`), "utf8").trim().split("\n").map(Number);

/** Waits for the processes to end; the test's own timeout is the limit. */
async function untilEnded(pids: number[]): Promise<void> {
  while (pids.some(isRunning)) await Bun.sleep(5);
}

function bridgeStartingOmp(): { completer: Completer; home: OmpHome } {
  const home = ompHome({ broker: freeBind(), gateway: freeBind() });
  const completer = createOmpBridge(home)!;
  cleanups.push(() => completer.close());
  return { completer, home };
}

const OWN_ANSWER = { type: "completion", completion: OWN_GATEWAY_COMPLETION } as const;

test("the environment variables win over the addresses passed in", async () => {
  const passedIn = { broker: freeBind(), gateway: freeBind() };
  const fromEnvironment = { broker: freeBind(), gateway: freeBind() };
  const home = ompHome(passedIn);
  const environment = {
    ...home.environment,
    GENAI_HOST_OMP_BROKER_BIND: fromEnvironment.broker,
    GENAI_HOST_OMP_GATEWAY_BIND: fromEnvironment.gateway,
  };
  const completer = createOmpBridge({ addresses: passedIn, environment })!;
  cleanups.push(() => completer.close());

  expect(await completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  const pids = [pidOf(home, "auth-broker"), pidOf(home, "auth-gateway")];
  expect(await Promise.all(Object.values(fromEnvironment).map(isAnswering))).toEqual([true, true]);
  expect(await Promise.all(Object.values(passedIn).map(isAnswering))).toEqual([false, false]);
  completer.close();
  await untilEnded(pids);
});

test("the first call starts both services at the addresses passed in, close stops them", async () => {
  const { completer, home } = bridgeStartingOmp();
  expect(existsSync(pidPath(home, "auth-broker"))).toBe(false);
  expect(await completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  const pids = [pidOf(home, "auth-broker"), pidOf(home, "auth-gateway")];
  expect(pids.map(isRunning)).toEqual([true, true]);
  expect(await Promise.all(Object.values(home.addresses).map(isAnswering))).toEqual([true, true]);
  completer.close();
  completer.close();
  await untilEnded(pids);
});

test("a failed start rejects, and the next call starts again", async () => {
  const { completer, home } = bridgeStartingOmp();
  const failureSwitch = join(home.directory, "auth-gateway.fails");
  writeFileSync(failureSwitch, "");
  expect(await rejectionOf(completer, REQUEST)).toBeInstanceOf(Error);
  rmSync(failureSwitch);
  expect(await completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  const pids = [pidOf(home, "auth-broker"), pidOf(home, "auth-gateway")];
  completer.close();
  await untilEnded(pids);
});

test("listening services are reused and survive close", async () => {
  const owner = bridgeStartingOmp();
  await owner.completer.complete(REQUEST, NO_ABORT);
  const pids = [pidOf(owner.home, "auth-broker"), pidOf(owner.home, "auth-gateway")];

  const guest = createOmpBridge(owner.home)!;
  expect(await guest.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  guest.close();
  expect([pidOf(owner.home, "auth-broker"), pidOf(owner.home, "auth-gateway")]).toEqual(pids);
  expect(await owner.completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);

  owner.completer.close();
  await untilEnded(pids);
});

test("a bridge whose services ended with the bridge that started them starts them again, once for all its requests", async () => {
  const owner = bridgeStartingOmp();
  await owner.completer.complete(REQUEST, NO_ABORT);
  const ownerPids = [pidOf(owner.home, "auth-broker"), pidOf(owner.home, "auth-gateway")];
  const guest = createOmpBridge(owner.home)!;
  cleanups.push(() => guest.close());
  await guest.complete(REQUEST, NO_ABORT);
  owner.completer.close();
  await untilEnded(ownerPids);

  const answers = await Promise.all([1, 2, 3].map(() => guest.complete(REQUEST, NO_ABORT)));
  const guestPids = [pidOf(owner.home, "auth-broker"), pidOf(owner.home, "auth-gateway")];
  expect(answers).toEqual([OWN_ANSWER, OWN_ANSWER, OWN_ANSWER]);
  expect(startedPids(owner.home, "auth-broker")).toEqual([ownerPids[0]!, guestPids[0]!]);
  expect(startedPids(owner.home, "auth-gateway")).toEqual([ownerPids[1]!, guestPids[1]!]);
  guest.close();
  await untilEnded(guestPids);
});

async function killService(home: OmpHome, service: string): Promise<number> {
  const pid = pidOf(home, service);
  process.kill(pid, "SIGKILL");
  await untilEnded([pid]);
  return pid;
}

test.each([
  { lost: "auth-broker", kept: "auth-gateway" },
  { lost: "auth-gateway", kept: "auth-broker" },
])("the next completion starts a lost $lost again and keeps the $kept", async ({ lost, kept }) => {
  const { completer, home } = bridgeStartingOmp();
  await completer.complete(REQUEST, NO_ABORT);
  const keptPid = pidOf(home, kept);
  const lostPid = await killService(home, lost);

  expect(await completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  const restartedPid = pidOf(home, lost);
  expect(startedPids(home, lost)).toEqual([lostPid, restartedPid]);
  expect(startedPids(home, kept)).toEqual([keptPid]);
  completer.close();
  await untilEnded([keptPid, restartedPid]);
});

test("a broker that ends while the gateway starts is started again", async () => {
  const { completer, home } = bridgeStartingOmp();
  writeFileSync(join(home.directory, "auth-broker.leaves"), "");
  expect(await completer.complete(REQUEST, NO_ABORT)).toEqual(OWN_ANSWER);
  const pids = [pidOf(home, "auth-broker"), pidOf(home, "auth-gateway")];
  expect(await isAnswering(home.addresses.broker)).toBe(true);
  completer.close();
  await untilEnded(pids);
});

test("close during a start rejects it before any service is spawned", async () => {
  const { completer, home } = bridgeStartingOmp();
  const rejection = rejectionOf(completer, REQUEST);
  completer.close();
  expect(await rejection).toBeInstanceOf(Error);
  expect(existsSync(pidPath(home, "auth-broker"))).toBe(false);
});

test("an abort while the services start rejects before they run", async () => {
  const { completer, home } = bridgeStartingOmp();
  const abort = new AbortController();
  const rejection = completer.complete(REQUEST, abort.signal).catch((error: unknown) => error);
  abort.abort(new Error("caller left"));
  expect(await rejection).toEqual(new Error("caller left"));
  expect(existsSync(pidPath(home, "auth-gateway"))).toBe(false);
  completer.close();
});
