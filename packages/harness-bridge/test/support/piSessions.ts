// What the Pi engine's tests do to set up and follow sessions on the fake Pi: connect, create a session, send a text,
// find a session's file and wait for a condition. Also finds processes and stands in for a terminal Pi: its process and
// what it writes.
import { execFile } from "node:child_process";
import { appendFile, mkdtemp, readFile, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import type { Engine, HarnessId, ModelId, SessionId, TurnId } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { parseSessionFile } from "../../src/pi/sessionFile";
import { FAKE_PI_MESSAGE_USAGE, FAKE_PI_MODEL, fakePiNativeCommand } from "./fakePi";

const execFileAsync = promisify(execFile);
const PI_BARE = "pi-bare" as HarnessId;
const MODEL = `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId;
const WAIT_LIMIT_MS = 10_000;
const POLL_INTERVAL_MS = 20;
const PGREP_NO_MATCH_EXIT_CODE = 1;
const STAND_IN_CODE = "setInterval(() => {}, 1000)";

type SessionInput = Parameters<Engine["createSession"]>[0];
type Delivery = Parameters<Engine["send"]>[1]["delivery"];

export function connectFakePi({ agentDir, stateDir }: { agentDir: string; stateDir: string }): Promise<Engine> {
  return connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
}

export async function createFakeSession(
  engine: Engine,
  setup: Pick<SessionInput, "agent" | "workspace" | "thinking" | "hooks">,
): Promise<SessionId> {
  return (await engine.createSession({ ...setup, harness: PI_BARE, model: MODEL })).id;
}

export function sendText(engine: Engine, session: SessionId, text: string, delivery?: Delivery): Promise<TurnId> {
  return engine.send(session, { message: [{ type: "text", text }], ...(delivery === undefined ? {} : { delivery }) });
}

/** The session's file below `agentDir`; throws unless there is exactly one. */
export async function findSessionFile(agentDir: string, session: SessionId): Promise<string> {
  const pattern = new Bun.Glob(`sessions/**/*_${session}.jsonl`);
  const files = await Array.fromAsync(pattern.scan({ cwd: agentDir, absolute: true }));
  if (files.length !== 1) throw new Error(`Expected one session file of ${session} below ${agentDir}, found ${files.length}`);
  return files[0]!;
}

/** Appends one user entry and one assistant entry, as a terminal Pi writes them, after the file's last entry. */
export async function appendTerminalExchange(
  file: string,
  userText: string,
  answerText: string,
): Promise<{ userId: string; answerId: string }> {
  const parentId = parseSessionFile(await readFile(file)).entries.at(-1)?.id ?? null;
  const userId = crypto.randomUUID().slice(0, 8);
  const answerId = crypto.randomUUID().slice(0, 8);
  const now = Date.now();
  const timestamp = new Date(now).toISOString();
  const user = { role: "user", content: [{ type: "text", text: userText }], timestamp: now };
  const answer = {
    role: "assistant",
    content: [{ type: "text", text: answerText }],
    usage: { ...FAKE_PI_MESSAGE_USAGE, cost: { total: 0 } },
    stopReason: "stop",
    provider: FAKE_PI_MODEL.provider,
    model: FAKE_PI_MODEL.id,
    timestamp: now,
  };
  const entries = [
    { type: "message", id: userId, parentId, timestamp, message: user },
    { type: "message", id: answerId, parentId: userId, timestamp, message: answer },
  ];
  await appendFile(file, entries.map((entry) => `${JSON.stringify(entry)}\n`).join(""));
  return { userId, answerId };
}

/** The processes whose command line matches `pattern`; none is []. */
export async function pidsMatching(pattern: string): Promise<number[]> {
  const { stdout } = await execFileAsync("pgrep", ["-f", pattern]).catch((error: { code?: number }) => {
    if (error.code === PGREP_NO_MATCH_EXIT_CODE) return { stdout: "" };
    throw error;
  });
  return stdout.split("\n").filter((line) => line !== "").map(Number);
}

/** The command line of `pid`; "" once it ended. */
export async function commandLineOf(pid: number): Promise<string> {
  return readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
}

/** Starts an orphaned stand-in for a terminal Pi in `workspace` and answers its pid. Whoever starts it ends it. */
export async function startStandInPi(
  { piArguments = [], workspace }: { piArguments?: string[]; workspace: string },
): Promise<number> {
  const piProgram = join(await mkdtemp(join(tmpdir(), "stand-in-")), "pi");
  await symlink(process.execPath, piProgram);
  // Started through a shell that exits at once: the stand-in is no descendant of the test or the service.
  const { stdout } = await execFileAsync(
    "sh",
    ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", piProgram, "-e", STAND_IN_CODE, ...piArguments],
    { cwd: workspace },
  );
  const pid = Number(stdout.trim());
  // Until then the process is still the shell's copy.
  await waitFor(async () => (await commandLineOf(pid)).startsWith(piProgram), "the stand-in Pi runs");
  return pid;
}

export async function waitFor(condition: () => Promise<boolean>, what = "the awaited condition holds"): Promise<void> {
  const deadline = Date.now() + WAIT_LIMIT_MS;
  while (!(await condition())) {
    if (Date.now() > deadline) throw new Error(`Timed out waiting until ${what}`);
    await Bun.sleep(POLL_INTERVAL_MS);
  }
}
