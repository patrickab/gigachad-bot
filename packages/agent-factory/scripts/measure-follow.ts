/**
 * Measures what following an engine thread costs per new transcript entry, by the length of the stored transcript.
 * Run: `bun scripts/measure-follow.ts [entries ...]`; default: 50 500 2000. Needs no model: turns are played by
 * harness-bridge's fake Pi.
 * - Two shapes of a thread: `turns` (short turns of four entries) and `one turn` (all entries in the running turn)
 * - `NEW_CALLS` tool calls, `PAUSE_MS` apart so each entry is read on its own, are followed by a `ThreadFollower`
 * - Printed per new entry: the delay from a tool result to the follower delivering it (median), and the CPU of this
 *   process (the follower) and of the engine service; then the time of one page of the idle thread's transcript
 * - Everything lies in a temporary directory, removed at the end
 */
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import type { HarnessId, ModelId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";
import { stopService } from "../../harness-bridge/src/pi/client.ts";
import { fakePiNativeCommand, fakePiPrompt, reply, streamedText, toolCall } from "../../harness-bridge/test/support/fakePi.ts";

const DEFAULT_SIZES = [50, 500, 2000];
const NEW_CALLS = 20;
const PAUSE_MS = 500;
/** Lets the follower catch up with the history of the running turn before the measurement starts. */
const SETTLE_MS = 5_000;
const PAGE_LIMIT = 50;
const PAGE_READS = 20;
/** A tool call's entries: the answer calling it and its result. */
const ENTRIES_PER_CALL = 2;
/** A short turn's entries: the user's message, a call, its result and the closing answer. */
const ENTRIES_PER_TURN = 4;
/** `/proc/<pid>/stat` counts CPU time in these (USER_HZ). */
const CLOCK_TICKS_PER_SECOND = 100;

type Shape = "turns" | "one turn";

const home = mkdtempSync(join(tmpdir(), "measure-follow-"));
// Before the factory's modules load: the follower records run facts in the factory home.
process.env.PI_CODING_AGENT_DIR = join(home, "factory-agent-dir");
process.env.MEMORY_STORE_ROOT = join(home, "memory-store");
const { ThreadFollower } = await import("../src/agents/thread-transcript.ts");

const median = (values: number[]): number => values.toSorted((a, b) => a - b)[Math.floor(values.length / 2)];

const call = (index: number): string => toolCall({ name: "bash", input: { command: `echo ${index}` }, output: `line ${index}\n`.repeat(20) });

function cpuMsOf(pid: number): number {
  const fields = readFileSync(`/proc/${pid}/stat`, "utf8").split(") ").at(-1)!.split(" ");
  const [userTicks, systemTicks] = [Number(fields[11]), Number(fields[12])];
  return ((userTicks + systemTicks) * 1000) / CLOCK_TICKS_PER_SECOND;
}

function servicePid(stateDir: string): number {
  const isService = (pid: string) => {
    try {
      const commandLine = readFileSync(`/proc/${pid}/cmdline`, "utf8");
      return commandLine.includes("service/main.ts") && commandLine.includes(stateDir);
    } catch {
      return false;
    }
  };
  const pid = readdirSync("/proc").find((name) => /^\d+$/.test(name) && isService(name));
  if (pid === undefined) throw new Error(`no engine service of ${stateDir} runs`);
  return Number(pid);
}

async function measure(entries: number, shape: Shape): Promise<string> {
  const dir = join(home, `${entries}-${shape.replace(" ", "-")}`);
  const [agentDir, stateDir, workspace] = ["agent", "state", "workspace"].map((name) => join(dir, name));
  for (const path of [agentDir, workspace]) mkdirSync(path, { recursive: true });
  const engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  try {
    const agent = { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [] };
    const thread = (await engine.createSession({ agent, harness: "pi-bare" as HarnessId, model: "fake/echo" as ModelId, workspace })).id;
    const send = (text: string) => engine.send(thread, { message: [{ type: "text", text }] });

    const isOneTurn = shape === "one turn";
    if (!isOneTurn) {
      for (let turn = 0; turn < entries / ENTRIES_PER_TURN; turn++) await engine.awaitTurn(await send(fakePiPrompt(call(turn), reply("done"))));
    }

    let delivered = 0;
    let isMeasuring = false;
    const delaysMs: number[] = [];
    const follower = await ThreadFollower.follow(engine, thread, {
      agent: { session: "measured", role: "scout", plan: null },
      isNewThread: isOneTurn,
      onEvent: (event) => {
        if (event.type !== "message_end") return;
        if (!isMeasuring) return;
        delivered += 1;
        const { role, timestamp } = event.message as { role: string; timestamp: number };
        if (role === "toolResult") delaysMs.push(Date.now() - timestamp);
      },
    });
    const history = isOneTurn ? Array.from({ length: entries / ENTRIES_PER_CALL }, (_, index) => call(index)) : [];
    const newCalls = Array.from({ length: NEW_CALLS }, (_, index) => [streamedText(["next"], { pauseMs: PAUSE_MS }), call(index)]).flat();
    const turn = await send(fakePiPrompt(...history, streamedText(["ready"], { pauseMs: SETTLE_MS }), ...newCalls));

    const historyEntries = () => engine.transcript(thread).then(({ items }) => items.length);
    const expectedHistoryItems = isOneTurn ? (entries / ENTRIES_PER_CALL) * ENTRIES_PER_CALL : 0;
    while ((await historyEntries()) < expectedHistoryItems) await sleep(100);
    await sleep(SETTLE_MS / 2);

    const pid = servicePid(stateDir);
    const serviceCpuBefore = cpuMsOf(pid);
    const followerCpuBefore = process.cpuUsage();
    isMeasuring = true;
    const result = await engine.awaitTurn(turn);
    await follower.endRun(turn, result);
    const followerCpu = process.cpuUsage(followerCpuBefore);
    const serviceCpuMs = cpuMsOf(pid) - serviceCpuBefore;
    await follower.close();

    const pageMs: number[] = [];
    for (let read = 0; read < PAGE_READS; read++) {
      const startedAt = performance.now();
      await engine.transcript(thread, { limit: PAGE_LIMIT });
      pageMs.push(performance.now() - startedAt);
    }
    const perEntry = (ms: number) => (ms / delivered).toFixed(1).padStart(6);
    const followerCpuMs = (followerCpu.user + followerCpu.system) / 1000;
    const delay = String(median(delaysMs)).padStart(5);
    return `${String(entries).padStart(5)}  ${shape.padEnd(8)}  ${String(delivered).padStart(7)}  ${delay} ms  ${perEntry(followerCpuMs)} ms  ${perEntry(serviceCpuMs)} ms  ${median(pageMs).toFixed(1).padStart(6)} ms`;
  } finally {
    await engine.close();
    await stopService(stateDir);
  }
}

const sizes = process.argv.slice(2).map(Number);
try {
  console.log("entries  shape     measured     delay  follower CPU  service CPU  idle page");
  for (const entries of sizes.length > 0 ? sizes : DEFAULT_SIZES) {
    for (const shape of ["turns", "one turn"] as const) console.log(await measure(entries, shape));
  }
} finally {
  rmSync(home, { recursive: true, force: true });
}
