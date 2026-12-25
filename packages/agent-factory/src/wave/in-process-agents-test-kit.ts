/**
 * Plays the wave's read-only agents inside the test process: a pi-slot's host and its Pi cost some 0.4 s of CPU per test,
 * for a test that only looks at what an agent is told or what the wave does with its answer.
 * - Replaces `startAgent` (`pool/pi-slot-host.ts`) alone: the reading folder, the composed prompts, the launch records and
 *   the session file stay the factory's own
 * - Plays the fake `pi`'s reviewer (it approves everything) and orchestrator (`core-test-kit.ts`) with the same notes for
 *   `noted`, and these of its knobs: `FAKE_REVIEW_GATE`, `FAKE_ORCHESTRATION` (a plain summary), `FAKE_ORCHESTRATOR_REPLY`,
 *   `FAKE_PI_EXIT`, `FAKE_RATE_LIMIT`. It refuses the others it knows of, and every other role
 * - Reaches only agents started in the test process: a detached wave runner starts real hosts
 * - `isolated` gives a test the real host and the fake `pi`; `agents/role-child.test.ts` covers the host's failures
 */
import { afterAll, afterEach, beforeEach, spyOn } from "bun:test";
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { sessionFile } from "../agents/agent-runs.ts";
import { noted } from "../task/core-test-kit.ts";
import { moveSession, sessionFolder } from "../base/session-move.ts";
import { FactoryError } from "../base/util.ts";
import * as host from "../pool/pi-slot-host.ts";

const GATE_POLL_MS = 10;
const USAGE = { input: 100, output: 10, cacheRead: 5, cacheWrite: 1, cost: { total: 0.5 } };
const UNPLAYED_KNOBS = ["FAKE_PI_GATE", "FAKE_REVIEW_SLEEP", "FAKE_REVIEW_WRITE"];

type Values = Record<string, string | undefined>;

export interface InProcessAgents {
  /** Until the test ends, agents run in the real host with the fake `pi`. */
  isolated(): void;
}

/**
 * Registers the hooks; call it BEFORE `useInProcessRunners`: a test's end stops the agents still held at their gate, else
 * the runners that wait for them never end. The stand-in stays until the file's end, for what those runners still start.
 */
export function useInProcessAgents(): InProcessAgents {
  const { startAgent: startInHost } = host;
  let isIsolated = false;
  let testEnd = new AbortController();
  beforeEach(() => {
    isIsolated = false;
    testEnd = new AbortController();
    spyOn(host, "startAgent").mockImplementation((lease, assignment) => (isIsolated ? startInHost(lease, assignment) : startInProcess(lease, assignment, testEnd.signal)));
  });
  afterEach(() => testEnd.abort());
  afterAll(() => spyOn(host, "startAgent").mockRestore());
  return { isolated: () => void (isIsolated = true) };
}

async function startInProcess(lease: host.HostLease, assignment: host.Assignment, testEnd: AbortSignal): Promise<host.AgentRun> {
  const values: Values = { ...process.env, ...assignment.values };
  if (values.FAKE_PI_EXIT === "1") throw new FactoryError("failed", "the played agent exits at once");
  const unplayed = Object.keys(values).find((name) => UNPLAYED_KNOBS.includes(name) || name.startsWith("FAKE_VERDICT_"));
  if (unplayed !== undefined) throw new Error(`an agent in the test process does not play $${unplayed}: call isolated() for the fake pi`);
  if (assignment.role !== "reviewer" && assignment.role !== "orchestrator") throw new Error(`no ${assignment.role} is played in the test process: call isolated() for the fake pi`);

  noteSwitches(assignment, await openSession(assignment.session, lease.slot.dir));
  const stop = new AbortController();
  const stopped = AbortSignal.any([stop.signal, testEnd]);
  const played = play(assignment, values, stopped);
  const ended = played.then((): host.RunEnd => ({ kind: stopped.aborted ? "cancelled" : "settled", error: null }));
  const refuseInput = () => {
    throw new Error("an agent in the test process takes no message after its first: call isolated() for the fake pi");
  };
  return {
    events: async function* () {
      yield* await played;
    },
    message: refuseInput,
    reply: refuseInput,
    idle: () => ended,
    abort: () => stop.abort(),
    close: async () => {
      stop.abort();
      await ended;
      await lease.release();
    },
  };
}

/** The path of the session file, as the host leaves it: pointed at the slot, written with only its header when missing. */
async function openSession(session: host.Assignment["session"], slotDir: string): Promise<string> {
  mkdirSync(session.dir, { recursive: true });
  const existing = await sessionFile(session);
  await moveSession(session, existing, slotDir);
  if (existing !== null) return existing;
  const header = { type: "session", version: 3, id: session.id, timestamp: new Date().toISOString(), cwd: sessionFolder(session) };
  const path = join(session.dir, `2026-01-01T00-00-00-000Z_${session.id}.jsonl`);
  writeFileSync(path, `${JSON.stringify(header)}\n`);
  return path;
}

const note = (kind: string, value: unknown) => appendFileSync(process.env.FAKE_PI_LOG as string, `${kind} ${JSON.stringify(value)}\n`);

/** Notes the session, model and thinking level the host switches its pi to. */
function noteSwitches({ agent }: host.Assignment, sessionPath: string): void {
  note("rpc", { type: "switch_session", sessionPath });
  const [provider, ...modelId] = agent.model.split("/");
  note("rpc", { type: "set_model", provider, modelId: modelId.join("/") });
  if (agent.thinking !== null) note("rpc", { type: "set_thinking_level", level: agent.thinking });
}

/** The run's events: none when it was stopped while its gate was closed. */
async function play({ role, message, session }: host.Assignment, values: Values, stop: AbortSignal): Promise<host.PiEvent[]> {
  const limitedCalls = noted<{ role: string }>("rate_limited").filter((call) => call.role === role).length;
  if (limitedCalls < Number(values.FAKE_RATE_LIMIT ?? 0)) {
    note("rate_limited", { sessionId: session.id, role });
    return [{ type: "message_end", message: { role: "assistant", stopReason: "error", errorMessage: "429 rate_limit_error", usage: USAGE } }];
  }
  const key = /Review task (\S+)/.exec(message)?.[1] ?? "wave";
  note("reviewing", key);
  const gate = values.FAKE_REVIEW_GATE;
  while (gate !== undefined && !existsSync(gate) && !stop.aborted) await Bun.sleep(GATE_POLL_MS);
  if (stop.aborted) return [];

  note("reviewed", { key, prompt: message, role });
  const summary = role === "orchestrator" ? values.FAKE_ORCHESTRATION : undefined;
  const reply = role === "orchestrator" ? values.FAKE_ORCHESTRATOR_REPLY : undefined;
  const closing = summary === undefined ? { toolName: "submit_verdict", details: { findings: [] } } : { toolName: "orchestration_done", details: { summary } };
  const content = reply === undefined ? {} : { content: [{ type: "text", text: reply }] };
  return [
    { type: "agent_start" },
    { type: "session", id: session.id },
    { type: "tool_execution_end", toolName: closing.toolName, isError: false, result: { details: closing.details } },
    { type: "message_end", message: { role: "assistant", ...content, usage: USAGE } },
    { type: "agent_settled", aborted: false },
  ];
}
