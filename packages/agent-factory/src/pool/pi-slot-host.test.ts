/** The background host of a pi-slot (`pi-slot-host.ts`) in a real process, with the kit's fake `pi` as its warm pi. */
import { expect, test } from "bun:test";
import { createHash, randomUUID } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { caseDir, noted, scratch, until, useCoreFixture } from "../task/core-test-kit.ts";
import { procStart } from "../base/lock.ts";
import { readRunFacts } from "../base/run-facts.ts";
import { runningMarker } from "./agent-usage.ts";
import { hostPaths, recordLaunch, startAgent, type AgentRun, type Assignment, type HostFile, type HostLease, type PiEvent, type RunEnd } from "./pi-slot-host.ts";
import { lastSlotDir, sessionFolder } from "../base/session-move.ts";
import { factoryHome } from "../base/settings.ts";
import { FactoryError } from "../base/util.ts";
import type { MachineUsage } from "../answers.ts";

useCoreFixture();

const HOST_TEST_TIMEOUT_MS = 60_000;

function leaseOf(): HostLease {
  const dir = join(caseDir, "slot");
  mkdirSync(dir, { recursive: true });
  // The pool's shape: <factoryHome>/pi-slots/<first 12 hex of sha1(slot id)>/host/lock
  const key = createHash("sha1").update("repo/slot-1").digest("hex").slice(0, 12);
  return { slot: { dir, hostLock: join(factoryHome(), "pi-slots", key, "host", "lock") }, release: async () => {} };
}

function assignmentOf(overrides: Partial<Assignment> = {}): Assignment {
  return {
    role: "coder",
    agent: { tier: "small", model: "prov/model-a", thinking: "low" },
    systemPrompt: "system",
    session: { dir: join(caseDir, "sessions"), id: randomUUID() },
    values: {},
    message: "/factory start {}",
    ...overrides,
  };
}

type RpcCommand = { type: string; provider?: string; modelId?: string; level?: string; message?: string };
const rpcOf = (type: string) => noted<RpcCommand>("rpc").filter((command) => command.type === type);

async function runToEnd(lease: HostLease, assignment: Assignment) {
  const { end } = await runWithEvents(lease, assignment);
  return end;
}

/** Runs `assignment` to its end: how it ended and every event its holder got. */
async function runWithEvents(lease: HostLease, assignment: Assignment): Promise<{ end: RunEnd; events: PiEvent[] }> {
  const run = await startAgent(lease, assignment);
  const end = await run.idle();
  await run.close();
  return { end, events: await Array.fromAsync(run.events()) };
}

/** Writes the session's file as one another folder left it. */
function writeForeignSession(session: Assignment["session"]): void {
  mkdirSync(session.dir, { recursive: true });
  const header = { type: "session", version: 3, id: session.id, timestamp: "t", cwd: "/elsewhere" };
  writeFileSync(join(session.dir, `2026-01-01T00-00-00-000Z_${session.id}.jsonl`), `${JSON.stringify(header)}\n`);
}

function sessionEntries(session: Assignment["session"]): Record<string, unknown>[] {
  const name = readdirSync(session.dir).find((file) => file.endsWith(`_${session.id}.jsonl`)) as string;
  const lines = readFileSync(join(session.dir, name), "utf8").trim().split("\n");
  return lines.map((line) => JSON.parse(line));
}

const sessionHeader = (session: Assignment["session"]) => sessionEntries(session)[0] as { cwd: string };

test(
  "runs two roles one after the other in one pi, a new session and one moved from another folder; each holder gets its run's events whole, agent_settled last",
  async () => {
    const lease = leaseOf();
    const first = assignmentOf();
    const second = assignmentOf({
      role: "reviewer",
      agent: { tier: "big", model: "other/model-b", thinking: "high" },
      session: { dir: join(caseDir, "reviews"), id: randomUUID() },
      values: { FAKE_VERDICT_wave: "reject" },
      message: "Review the wave",
    });
    writeForeignSession(second.session);
    const firstRun = await runWithEvents(lease, first);
    const secondRun = await runWithEvents(lease, second);
    for (const { end, events } of [firstRun, secondRun]) {
      expect(end).toEqual({ kind: "settled", error: null });
      expect(events.at(-1)?.type).toBe("agent_settled");
    }
    const verdict = secondRun.events.find((event) => event.type === "tool_execution_end");
    expect(verdict?.result).toEqual({
      details: {
        findings: [
          { file: "x.txt", line: 1, severity: "major", text: "x is wrong" },
          { file: "x.txt", line: null, severity: "minor", text: "style" },
        ],
      },
    });
    expect(noted("pid")).toHaveLength(1);
    for (const assignment of [first, second]) {
      expect(sessionHeader(assignment.session).cwd).toBe(sessionFolder(assignment.session));
      expect(await lastSlotDir(assignment.session)).toBe(lease.slot.dir);
    }
    expect(rpcOf("set_model").map(({ provider, modelId }) => `${provider}/${modelId}`)).toEqual(["prov/model-a", "other/model-b"]);
    expect(rpcOf("set_thinking_level").map((command) => command.level)).toEqual(["low", "high"]);
  },
  HOST_TEST_TIMEOUT_MS,
);

/** Records the launch, runs it with `messages` after its first prompt, and answers when each prompt's work ended. */
async function runLaunch(lease: HostLease, assignment: Assignment, messages: string[]): Promise<string[]> {
  await recordLaunch({ agent: `task:${assignment.session.id}`, role: "coder", wave: "wave-1", plan: null }, assignment, [], null);
  const run = await startAgent(lease, assignment);
  expect(existsSync(runningMarker(assignment.session.id))).toBe(true);
  const idleTimes: string[] = [];
  await run.idle();
  idleTimes.push(new Date().toISOString());
  for (const message of messages) {
    run.message(message);
    await run.idle();
    idleTimes.push(new Date().toISOString());
  }
  await run.close();
  expect(existsSync(runningMarker(assignment.session.id))).toBe(false);
  return idleTimes;
}

test(
  "each launch of a warm host leaves readings of its own: one per prompt's work, one at its end",
  async () => {
    const lease = leaseOf();
    const [first, second] = [assignmentOf(), assignmentOf()];
    const [firstRoundEnd] = await runLaunch(lease, first, ["/factory retry"]);
    await runLaunch(lease, second, []);
    expect(noted("pid")).toHaveLength(1);

    const { launches, agentReadings } = await readRunFacts({ wave: "wave-1" });
    const readingsOf = ({ session }: Assignment) => agentReadings.filter((reading) => reading.session === session.id);
    expect(readingsOf(first)).toHaveLength(3);
    expect(readingsOf(first).filter((reading) => reading.at <= firstRoundEnd)).toHaveLength(1);
    expect(readingsOf(second)).toHaveLength(2);
    for (const assignment of [first, second]) {
      const launch = launches.find(({ session }) => session === assignment.session.id);
      expect(launch?.usage).toEqual(readingsOf(assignment).at(-1)?.usage as MachineUsage);
    }
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "a round rejected within one prompt's run leaves a reading before the next round",
  async () => {
    process.env.FAKE_PI_SCRIPT = JSON.stringify(["answer:started", "end", "wait", "round:gates", "wait", "end", "settle"]);
    const assignment = assignmentOf();
    await runToEnd(leaseOf(), assignment);
    const nextRound = sessionEntries(assignment.session).find((entry) => entry.customType === "factory-round");
    const { agentReadings } = await readRunFacts("all");
    expect(agentReadings.filter((reading) => reading.at < (nextRound?.timestamp as string))).toHaveLength(1);
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "a host stopped during a launch leaves its last reading and no marker",
  async () => {
    const lease = leaseOf();
    process.env.FAKE_PI_GATE = join(caseDir, "gate");
    const assignment = assignmentOf();
    const run = await startAgent(lease, assignment);
    const host = JSON.parse(readFileSync(hostPaths(lease.slot.hostLock).hostFile, "utf8")) as HostFile;
    process.kill(host.pid, "SIGTERM");
    expect((await run.idle()).kind).toBe("lost");
    await until(async () => (await procStart(host.pid)) === null);
    expect((await readRunFacts("all")).agentReadings.map((reading) => reading.session)).toEqual([assignment.session.id]);
    expect(existsSync(runningMarker(assignment.session.id))).toBe(false);
  },
  HOST_TEST_TIMEOUT_MS,
);

/** How a holder rests on its run when it is killed. */
const holderRests: [name: string, rest: string][] = [
  ["", "await new Promise(() => {});"],
  [", whose unread events reset the connection", "Bun.sleepSync(60_000);"],
];
test.each(holderRests)(
  "frees the host within 2 s of its holder's death%s",
  async (_name, rest) => {
    const lease = leaseOf();
    const gate = join(caseDir, "gate");
    process.env.FAKE_PI_GATE = gate;
    const script = join(caseDir, "holder.ts");
    writeFileSync(
      script,
      `import { startAgent } from ${JSON.stringify(join(import.meta.dir, "pi-slot-host.ts"))};
await startAgent({ slot: ${JSON.stringify(lease.slot)}, release: async () => {} }, ${JSON.stringify(assignmentOf())});
${rest}
`,
    );
    const holder = Bun.spawn(["bun", script], { env: process.env, stdout: "inherit", stderr: "inherit" });
    await until(() => noted("prompt").length === 1);
    holder.kill("SIGKILL");
    await holder.exited;
    writeFileSync(gate, "");
    const killedAt = Date.now();
    // Only an attempt begun in the 2 s may find the host busy: how long the next start takes is not the host's to free.
    let run: AgentRun | undefined;
    while (run === undefined) {
      const mayBeBusy = Date.now() - killedAt < 2_000;
      run = await startAgent(lease, assignmentOf()).catch((error: unknown) => {
        if (mayBeBusy && error instanceof FactoryError && error.code === "busy") return undefined;
        throw error;
      });
    }
    expect((await run.idle()).kind).toBe("settled");
    await run.close();
    expect(noted("pid")).toHaveLength(1);
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "replaces an idle host whose code stamp changed",
  async () => {
    const lease = leaseOf();
    await runToEnd(lease, assignmentOf());
    const oldHost = JSON.parse(readFileSync(hostPaths(lease.slot.hostLock).hostFile, "utf8")) as HostFile;
    appendFileSync(join(scratch, "bin", "pi"), "\n");
    expect(await runToEnd(lease, assignmentOf())).toEqual({ kind: "settled", error: null });
    expect(new Set(noted("pid")).size).toBe(2);
    await until(async () => (await procStart(oldHost.pid)) === null, 5_000);
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "abort cancels a waiting run, a later message runs to settled",
  async () => {
    const lease = leaseOf();
    const gate = join(caseDir, "gate");
    process.env.FAKE_PI_GATE = gate;
    const run = await startAgent(lease, assignmentOf());
    await until(() => rpcOf("prompt").length === 1);
    run.abort();
    expect(await run.idle()).toEqual({ kind: "cancelled", error: null });
    writeFileSync(gate, "");
    run.message("/factory retry");
    expect(await run.idle()).toEqual({ kind: "settled", error: null });
    expect(rpcOf("prompt").map((command) => command.message)).toEqual(["/factory start {}", "/factory retry"]);
    await run.close();
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "a message during a run that began after pi answered its command follows the run up",
  async () => {
    process.env.FAKE_PI_LATE_START = "1";
    process.env.FAKE_PI_SCRIPT = JSON.stringify(["answer", "run", "followup", "settle"]);
    const run = await startAgent(leaseOf(), assignmentOf());
    for await (const event of run.events()) if (event.type === "agent_start") break;
    run.message("the contract changed");
    expect(await run.idle()).toEqual({ kind: "settled", error: null });
    expect(noted("coder")).toEqual(["the contract changed"]);
    await run.close();
  },
  HOST_TEST_TIMEOUT_MS,
);

test(
  "kills a pi that does not settle after the abort, the next run gets a fresh pi",
  async () => {
    const lease = leaseOf();
    process.env.FAKE_PI_GATE = join(caseDir, "gate");
    process.env.FAKE_PI_IGNORE_ABORT = "1";
    process.env.FACTORY_PI_SETTLE_MS = "300";
    const run = await startAgent(lease, assignmentOf());
    await until(() => rpcOf("prompt").length === 1);
    run.abort();
    await run.close();
    delete process.env.FAKE_PI_GATE;
    delete process.env.FAKE_PI_IGNORE_ABORT;
    expect(await runToEnd(lease, assignmentOf())).toEqual({ kind: "settled", error: null });
    expect(new Set(noted("pid")).size).toBe(2);
  },
  HOST_TEST_TIMEOUT_MS,
);
