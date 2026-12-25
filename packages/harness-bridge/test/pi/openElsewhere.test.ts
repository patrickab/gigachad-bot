// The open_elsewhere refusal of the Pi service (contract `pi-open-elsewhere`): the pure decision over tables of
// process lists, then `SessionWriterLocks.withWriter` against a real stand-in Pi process outside this process tree, then
// a service of its own on the fake Pi beside a stand-in terminal Pi: neither a run Pi started itself nor the start-up
// entries of a Pi started for something else than a turn (listing the commands, a side question) block a later write,
// nor does what an idle Pi appends by itself, which yet hides no outside write before it; and queued messages whose turn is refused leave a notice each.
import { afterAll, describe, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { appendFile, mkdir, mkdtemp, readdir, readFile, rm, symlink, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

import { EngineError, type EngineEvent, type HarnessId, type ModelId, type SessionId, type TurnResult } from "harness-bridge";
import { connectPi } from "harness-bridge/pi";

import { stopService } from "../../src/pi/client";
import { buildPiLaunch } from "../../src/pi/launch";
import { PiProcess } from "../../src/pi/piProcess";
import {
  listProcesses,
  outsideWriterOf,
  piArgumentsOf,
  type ProcessEntry,
  type SessionFacts,
} from "../../src/pi/service/outsideWriters";
import { SessionWriterLocks, type SessionOnDisk } from "../../src/pi/service/writerLock";
import { askDialog, FAKE_PI_COMMANDS, FAKE_PI_MODEL, fakePiNativeCommand, reply, streamedText } from "../support/fakePi";

const execFileAsync = promisify(execFile);

const SERVICE_PID = 100;
const INIT_PID = 1;
const HEADER_TIMESTAMP_MS = Date.parse("2026-01-01T12:00:00.000Z");
const MINUTE_MS = 60_000;
const FAKE_PI_COMMAND = ["/usr/bin/bun", "/repo/test/support/fakePi.ts", "--fake-pi-native"];

const session: SessionFacts = {
  id: "0199aaaa-1111-7000-8000-000000000001" as SessionId,
  file: "/agent/sessions/--work--/2026_0199aaaa.jsonl",
  workspace: "/work",
  createdAtMs: HEADER_TIMESTAMP_MS,
  fileExists: true,
  lastOutsideWriteMs: null,
};
const OTHER_SESSION_FILE = "/agent/sessions/--work--/2026_0199bbbb.jsonl";

const serviceProcess: ProcessEntry = {
  pid: SERVICE_PID,
  parentPid: INIT_PID,
  argv: ["bun", "src/pi/service/main.ts"],
  cwd: null,
  startedAtMs: HEADER_TIMESTAMP_MS - 10 * MINUTE_MS,
};

/** A process outside the service, started a minute before the session's header, in the session's cwd. */
function piProcess(argv: string[], overrides: Partial<ProcessEntry> = {}): ProcessEntry {
  return { pid: 500, parentPid: INIT_PID, argv, cwd: "/work", startedAtMs: HEADER_TIMESTAMP_MS - MINUTE_MS, ...overrides };
}

type DecisionCase = {
  name: string;
  processes: ProcessEntry[];
  facts?: Partial<SessionFacts>;
  /** The pid of the holding process, `null` when nobody holds the session. */
  holder: number | null;
};

const writtenOutsideAfterStart = { lastOutsideWriteMs: HEADER_TIMESTAMP_MS + MINUTE_MS };

const cases: DecisionCase[] = [
  {
    name: "an rpc Pi naming another session does not block an unrelated one",
    processes: [piProcess(["pi", "--mode", "rpc", "--session", OTHER_SESSION_FILE])],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "an rpc Pi blocks the session it names by path",
    processes: [piProcess(["pi", "--mode", "rpc", "--session", session.file], { cwd: "/elsewhere" })],
    holder: 500,
  },
  {
    name: "an rpc Pi blocks the session it names by partial id",
    processes: [piProcess(["pi", "--mode", "rpc", "--session", "0199aaaa"])],
    holder: 500,
  },
  {
    name: "an rpc Pi naming none blocks the session it created",
    processes: [piProcess(["pi", "--mode", "rpc", "--session-dir", "/other-sessions"], { startedAtMs: HEADER_TIMESTAMP_MS - 200 })],
    holder: 500,
  },
  {
    name: "an rpc Pi naming none does not block a session created long after its start",
    processes: [piProcess(["pi", "--mode", "rpc", "--session-dir", "/other-sessions"])],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "an rpc Pi naming none does not block a session created before its start",
    processes: [piProcess(["pi", "--mode", "rpc"], { startedAtMs: HEADER_TIMESTAMP_MS + MINUTE_MS })],
    facts: { lastOutsideWriteMs: HEADER_TIMESTAMP_MS + 2 * MINUTE_MS },
    holder: null,
  },
  {
    name: "an rpc Pi naming none does not block a session of another cwd",
    processes: [piProcess(["pi", "--mode", "rpc"], { cwd: "/other", startedAtMs: HEADER_TIMESTAMP_MS - 200 })],
    holder: null,
  },
  {
    name: "a terminal Pi in the cwd blocks a session another writer wrote after its start",
    processes: [piProcess(["pi"])],
    facts: writtenOutsideAfterStart,
    holder: 500,
  },
  {
    name: "a terminal Pi in the cwd does not block a session written by another writer before its start",
    processes: [piProcess(["pi", "--continue"])],
    facts: { lastOutsideWriteMs: HEADER_TIMESTAMP_MS - 2 * MINUTE_MS },
    holder: null,
  },
  {
    name: "a terminal Pi in the cwd does not block a session the service wrote last",
    processes: [piProcess(["pi"])],
    holder: null,
  },
  {
    name: "a terminal Pi in another cwd does not block by the working-directory rule",
    processes: [piProcess(["pi"], { cwd: "/other" })],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "a terminal Pi naming another session counts for that one only",
    processes: [piProcess(["pi", "--session", OTHER_SESSION_FILE])],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "a terminal Pi naming the session by a path relative to its cwd blocks it from any cwd",
    processes: [piProcess(["/opt/pi/pi", "--session", "../agent/sessions/--work--/2026_0199aaaa.jsonl"], { cwd: "/home" })],
    holder: 500,
  },
  {
    name: "a terminal Pi naming the session by --session-id blocks it",
    processes: [piProcess(["pi", "--session-id", session.id])],
    holder: 500,
  },
  {
    name: "a --no-session Pi never blocks",
    processes: [
      piProcess(["pi", "--no-session"]),
      piProcess(["pi", "--mode", "rpc", "--no-session"], { pid: 501, startedAtMs: HEADER_TIMESTAMP_MS - 200 }),
    ],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "the service's own Pi processes never block",
    processes: [
      piProcess(["bun", "launcher.ts"], { pid: 400, parentPid: SERVICE_PID }),
      piProcess(["pi", "--mode", "rpc", "--session", session.file], { parentPid: 400 }),
      piProcess(["pi"], { pid: 501, parentPid: SERVICE_PID }),
    ],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "a process that is no Pi never blocks",
    processes: [piProcess(["vim", session.file])],
    facts: writtenOutsideAfterStart,
    holder: null,
  },
  {
    name: "a process run by the service's Pi command is a Pi",
    processes: [piProcess([...FAKE_PI_COMMAND, "--session", session.file])],
    holder: 500,
  },
  {
    name: "a session whose file does not exist yet is held by nobody",
    processes: [piProcess(["pi", "--mode", "rpc", "--session", session.file])],
    facts: { fileExists: false },
    holder: null,
  },
];

describe("outside writer decision", () => {
  test.each(cases)("$name", ({ processes, facts, holder }) => {
    const decided = outsideWriterOf({ ...session, ...facts }, [serviceProcess, ...processes], {
      pid: SERVICE_PID,
      piCommand: FAKE_PI_COMMAND,
    });
    expect(decided?.pid ?? null).toBe(holder);
  });
});

const STAND_IN_CODE = "setInterval(() => {}, 1000)";
const STAND_IN_PI_COMMAND = [process.execPath, "-e", STAND_IN_CODE];
/** Longer than any read buffer worth having, below Linux's limit of 128 KiB for one argument. */
const LONG_ARGUMENT_LENGTH = 100_000;
const PROCESS_POLL_INTERVAL_MS = 20;
const PROCESS_POLL_LIMIT = 250;

const root = await mkdtemp(join(tmpdir(), "pi-open-elsewhere-"));
const standInPids: number[] = [];

/** Starts `argv` in `cwd` as an orphan, so it is no descendant of this process (as a terminal Pi is not). */
async function startOrphan(argv: string[], cwd: string): Promise<number> {
  const { stdout } = await execFileAsync("sh", ["-c", '"$@" </dev/null >/dev/null 2>&1 & echo $!', "sh", ...argv], { cwd });
  const pid = Number(stdout.trim());
  standInPids.push(pid);
  return pid;
}

async function commandLineOf(pid: number): Promise<string> {
  return readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
}

async function waitFor(condition: () => Promise<boolean>, what: string): Promise<void> {
  for (let attempt = 0; attempt < PROCESS_POLL_LIMIT; attempt++) {
    if (await condition()) return;
    await Bun.sleep(PROCESS_POLL_INTERVAL_MS);
  }
  throw new Error(`Timed out waiting until ${what}`);
}

afterAll(async () => {
  for (const pid of standInPids) {
    if ((await commandLineOf(pid)) !== "") process.kill(pid, "SIGKILL");
  }
  for (const pid of standInPids) await waitFor(async () => (await commandLineOf(pid)) === "", `pid ${pid} ended`);
  await rm(root, { recursive: true, force: true });
});

/** A header-only session file in a fresh workspace below `root`, last written a minute ago. */
async function sessionOnDiskInNewWorkspace(): Promise<SessionOnDisk> {
  const id = crypto.randomUUID() as SessionId;
  const workspace = await mkdtemp(join(root, "workspace-"));
  const createdAt = new Date(Date.now() - MINUTE_MS).toISOString();
  const file = join(workspace, `${id}.jsonl`);
  await writeFile(file, `${JSON.stringify({ type: "session", version: 3, id, timestamp: createdAt, cwd: workspace })}\n`);
  await utimes(file, new Date(createdAt), new Date(createdAt));
  return { id, file, workspace, createdAt };
}

async function refusalOf(write: Promise<unknown>): Promise<unknown> {
  return write.then(() => null).catch((error: unknown) => error);
}

describe("withWriter with a session on disk", () => {
  test("refuses naming the outside Pi's pid and cwd, and runs once that Pi has ended", async () => {
    const sessionOnDisk = await sessionOnDiskInNewWorkspace();
    const { workspace } = sessionOnDisk;
    const standInPid = await startOrphan([...STAND_IN_PI_COMMAND, "--session", sessionOnDisk.file], workspace);
    await waitFor(async () => (await commandLineOf(standInPid)).includes("--session"), "the stand-in runs");

    const locks = new SessionWriterLocks(STAND_IN_PI_COMMAND, join(workspace, "own-writes.json"));
    let writeCount = 0;
    const refusal = await locks.withWriter(sessionOnDisk, () => writeCount++).catch((error: unknown) => error);
    expect(refusal).toBeInstanceOf(EngineError);
    expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    expect((refusal as EngineError).message).toContain(String(standInPid));
    expect((refusal as EngineError).message).toContain(workspace);
    expect(writeCount).toBe(0);

    process.kill(standInPid, "SIGTERM");
    await waitFor(async () => (await commandLineOf(standInPid)) === "", "the stand-in ended");
    await locks.withWriter(sessionOnDisk, () => writeCount++);
    expect(writeCount).toBe(1);
  });

  test("finds an outside Pi that names the session at the end of a long command line", async () => {
    const sessionOnDisk = await sessionOnDiskInNewWorkspace();
    const longArgument = "x".repeat(LONG_ARGUMENT_LENGTH);
    const argv = [...STAND_IN_PI_COMMAND, "--append-system-prompt", longArgument, "--session", sessionOnDisk.file];
    const standInPid = await startOrphan(argv, root);
    await waitFor(async () => (await commandLineOf(standInPid)).includes("--session"), "the stand-in runs");

    const locks = new SessionWriterLocks(STAND_IN_PI_COMMAND, join(sessionOnDisk.workspace, "own-writes.json"));
    const refusal = await refusalOf(locks.withWriter(sessionOnDisk, () => {}));
    expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
  });

  test("finds an outside Pi that runs below a shell", async () => {
    const sessionOnDisk = await sessionOnDiskInNewWorkspace();
    const { file, workspace } = sessionOnDisk;
    // The command after Pi keeps the shell from replacing itself with Pi.
    const shellRunningPi = ["sh", "-c", '"$@"; true', "sh", ...STAND_IN_PI_COMMAND, "--session", file];
    const shellPid = await startOrphan(shellRunningPi, workspace);
    let piPid: number | undefined;
    await waitFor(async () => {
      const processes = await listProcesses(STAND_IN_PI_COMMAND);
      piPid = processes.find(({ parentPid, cwd }) => parentPid === shellPid && cwd === workspace)?.pid;
      return piPid !== undefined;
    }, "the Pi below the shell runs");
    standInPids.push(piPid!);

    const locks = new SessionWriterLocks(STAND_IN_PI_COMMAND, join(workspace, "own-writes.json"));
    const refusal = await refusalOf(locks.withWriter(sessionOnDisk, () => {}));
    expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
    expect((refusal as EngineError).message).toContain(`pid ${piPid},`);
  });

  test("the service's own Pi under bwrap does not count as one open elsewhere", async () => {
    const sessionOnDisk = await sessionOnDiskInNewWorkspace();
    const { id, file, workspace } = sessionOnDisk;
    const launch = await buildPiLaunch({
      sessionId: id,
      sessionFile: file,
      workspace,
      isReadOnly: true,
      userAgentDir: root,
      stateDir: root,
      piCommand: STAND_IN_PI_COMMAND,
      extensions: [],
    });
    const ownPi = PiProcess.start(launch);
    try {
      const isPiOfSession = ({ argv }: ProcessEntry) => piArgumentsOf(argv, STAND_IN_PI_COMMAND)?.includes(file) === true;
      await waitFor(async () => (await listProcesses(STAND_IN_PI_COMMAND)).some(isPiOfSession), "the Pi under bwrap runs");
      const locks = new SessionWriterLocks(STAND_IN_PI_COMMAND, join(root, "own-writes.json"));
      expect(await refusalOf(locks.withWriter(sessionOnDisk, () => {}))).toBeNull();
    } finally {
      await ownPi.close();
    }
    expect((await listProcesses(STAND_IN_PI_COMMAND)).some(({ argv }) => argv.includes(file))).toBe(false);
  });

  test("a restarted service still takes its own last write for its own, an outside write for outside", async () => {
    const sessionOnDisk = await sessionOnDiskInNewWorkspace();
    const ownWritesFile = join(sessionOnDisk.workspace, "own-writes.json");
    const terminalPid = await startOrphan(STAND_IN_PI_COMMAND, sessionOnDisk.workspace);
    await waitFor(async () => (await commandLineOf(terminalPid)) !== "", "the terminal stand-in runs");
    const appendLine = () => appendFile(sessionOnDisk.file, "{}\n");

    await new SessionWriterLocks(STAND_IN_PI_COMMAND, ownWritesFile).withWriter(sessionOnDisk, appendLine);
    const restartedLocks = new SessionWriterLocks(STAND_IN_PI_COMMAND, ownWritesFile);
    expect(await refusalOf(restartedLocks.withWriter(sessionOnDisk, appendLine))).toBeNull();

    await appendLine();
    const locksAfterOutsideWrite = new SessionWriterLocks(STAND_IN_PI_COMMAND, ownWritesFile);
    const refusal = await refusalOf(locksAfterOutsideWrite.withWriter(sessionOnDisk, appendLine));
    expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
  });
});

const TURN_TIMEOUT_MS = 30_000;
/** The test extension's command that starts a run with its arguments as a message of the extension. */
const SELF_START_COMMAND = "self-start";
const SELF_START_EXTENSION = `export default function (pi) {
  pi.registerCommand(${JSON.stringify(SELF_START_COMMAND)}, {
    description: "Starts a run",
    handler: (args) => pi.sendMessage({ customType: "open-elsewhere-test", content: args, display: false }, { triggerTurn: true }),
  });
}
`;
/** Keeps the run going past the command's own answer, so its last write is the run's and not the command's. */
const SLOW_REPLY = streamedText(["started ", "by the ", "extension"], { pauseMs: 100 });

/** The test extension's command that appends a message without a run once the file its arguments name exists. */
const QUIET_APPEND_COMMAND = "quiet-append";
const QUIET_APPEND_EXTENSION = `import { existsSync } from "node:fs";
export default function (pi) {
  pi.registerCommand(${JSON.stringify(QUIET_APPEND_COMMAND)}, {
    description: "Appends a message once a file exists",
    handler: (flagFile) => {
      const poll = setInterval(() => {
        if (!existsSync(flagFile)) return;
        clearInterval(poll);
        pi.sendMessage({ customType: "open-elsewhere-test", content: "quiet", display: true }, { triggerTurn: false });
      }, ${PROCESS_POLL_INTERVAL_MS});
    },
  });
}
`;

/** Reads `events` to the end of the running turn; answers how it ended. */
async function nextTurnEnd(events: AsyncIterator<EngineEvent>): Promise<EngineEvent> {
  while (true) {
    const { value, done } = await events.next();
    if (done) throw new Error("The events ended before the turn did");
    if (value.type === "turn.ended") return value;
  }
}

/** A new session of a service of its own on the fake Pi, whose workspace `startTerminalPi` starts a terminal Pi in. */
async function startServiceWithSession(extensionCode?: string) {
  const testDirectory = await mkdtemp(join(root, "service-"));
  const agentDir = join(testDirectory, "agent");
  const stateDir = join(testDirectory, "state");
  const workspace = join(testDirectory, "workspace");
  await Promise.all([mkdir(agentDir), mkdir(workspace)]);
  const extension = join(testDirectory, "extension.ts");
  if (extensionCode !== undefined) await writeFile(extension, extensionCode);
  const extensions = extensionCode === undefined ? [] : [extension];
  const terminalPi = join(testDirectory, "pi");
  await symlink(process.execPath, terminalPi);

  const engine = await connectPi({ agentDir, stateDir, piCommand: fakePiNativeCommand() });
  const stop = async () => {
    await engine.close();
    await stopService(stateDir);
  };
  try {
    const { id } = await engine.createSession({
      agent: { systemPrompt: "", tools: [], mcpServers: [], skills: [], contextFiles: [], extras: { extensions } },
      harness: "pi-bare" as HarnessId,
      model: `${FAKE_PI_MODEL.provider}/${FAKE_PI_MODEL.id}` as ModelId,
      workspace,
    });
    const runUserTurn = async (text: string) => {
      const turn = await engine.send(id, { message: [{ type: "text", text: reply(text) }] });
      expect((await engine.awaitTurn(turn)).status).toBe("completed");
    };
    const startTerminalPi = async () => {
      const terminalPid = await startOrphan([terminalPi, "-e", STAND_IN_CODE], workspace);
      await waitFor(async () => (await commandLineOf(terminalPid)) !== "", "the terminal stand-in runs");
    };
    /** Opens this session in a terminal Pi, which blocks every later turn. */
    const openInTerminalPi = async () => {
      const terminalPid = await startOrphan([terminalPi, "-e", STAND_IN_CODE, "--session", id], workspace);
      await waitFor(async () => (await commandLineOf(terminalPid)).includes(id), "the session is open in the stand-in");
    };
    const sessionFile = async () => {
      const sessionsDirectory = join(agentDir, "sessions");
      const files = await readdir(sessionsDirectory, { recursive: true });
      return join(sessionsDirectory, files.find((file) => file.endsWith(`_${id}.jsonl`))!);
    };
    return { engine, id, testDirectory, runUserTurn, startTerminalPi, openInTerminalPi, sessionFile, stop };
  } catch (error) {
    await stop();
    throw error;
  }
}

test(
  "with a terminal Pi in the same folder, a message after a run Pi started itself is accepted",
  async () => {
    const { engine, id, runUserTurn, startTerminalPi, stop } = await startServiceWithSession(SELF_START_EXTENSION);
    try {
      // Pi's entries of its start are then in the file and recorded, so only the run's writes are in question.
      await runUserTurn("before the run");
      await startTerminalPi();

      const events = engine.events({ session: id })[Symbol.asyncIterator]();
      try {
        await engine.runCommand(id, { name: SELF_START_COMMAND, args: SLOW_REPLY });
        expect(await nextTurnEnd(events)).toMatchObject({ result: { status: "completed" } });
      } finally {
        await events.return?.();
      }

      await runUserTurn("after the run");
    } finally {
      await stop();
    }
  },
  TURN_TIMEOUT_MS,
);

test.each([
  { name: "a message after it is accepted", isWrittenOutside: false },
  { name: "an outside write before it still refuses a message", isWrittenOutside: true },
])(
  "with a terminal Pi in the same folder, an idle Pi appends without a run: $name",
  async ({ isWrittenOutside }) => {
    const service = await startServiceWithSession(QUIET_APPEND_EXTENSION);
    const { engine, id, testDirectory, runUserTurn, startTerminalPi, sessionFile, stop } = service;
    try {
      await runUserTurn("before the append");
      await startTerminalPi();
      const flagFile = join(testDirectory, "append-now");
      await engine.runCommand(id, { name: QUIET_APPEND_COMMAND, args: flagFile });
      if (isWrittenOutside) {
        const outsideEntry = { type: "custom", id: "0utside1", parentId: null, timestamp: new Date().toISOString() };
        await appendFile(await sessionFile(), `${JSON.stringify({ ...outsideEntry, customType: "outside" })}\n`);
      }

      const events = engine.events({ session: id })[Symbol.asyncIterator]();
      try {
        const appended = events.next();
        await writeFile(flagFile, "");
        expect((await appended).value).toMatchObject({ type: "item.added" });
      } finally {
        await events.return?.();
      }

      const refusal = await refusalOf(runUserTurn("after the append"));
      if (isWrittenOutside) expect(refusal).toMatchObject({ code: "conflict", conflict: "open_elsewhere" });
      else expect(refusal).toBeNull();
    } finally {
      await stop();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "queued messages whose turn cannot start, the session being open in another Pi, each leave a notice with their text",
  async () => {
    const { engine, id, openInTerminalPi, stop } = await startServiceWithSession();
    try {
      const send = (text: string, delivery?: "queue") =>
        engine.send(id, { message: [{ type: "text", text }], ...(delivery === undefined ? {} : { delivery }) });
      const runningTurn = await send(askDialog({ kind: "confirm", title: "Go on?", message: "" }));
      const queuedTexts = ["first queued message", "second queued message"];
      const queuedResults: Promise<TurnResult>[] = [];
      for (const text of queuedTexts) queuedResults.push(engine.awaitTurn(await send(text, "queue")));
      await openInTerminalPi();

      await waitFor(async () => (await engine.pendingDialogs(id)).length > 0, "the running turn asks");
      const [dialog] = await engine.pendingDialogs(id);
      await engine.answerDialog(dialog!.requestId, { confirmed: true });
      expect((await engine.awaitTurn(runningTurn)).status).toBe("completed");

      const failed: TurnResult = { status: "failed", reason: "error", message: expect.stringContaining("pid") };
      expect(await Promise.all(queuedResults)).toEqual([failed, failed]);
      const { items } = await engine.transcript(id);
      const notices = items.flatMap((item) => (item.type === "notice" && item.level === "error" ? [item.text] : []));
      expect(notices).toEqual(queuedTexts.map((text) => expect.stringMatching(new RegExp(`"${text}".*pid`))));
    } finally {
      await stop();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "with a terminal Pi in the same folder, a fresh session answers a side question and takes a message",
  async () => {
    const { engine, id, runUserTurn, startTerminalPi, stop } = await startServiceWithSession();
    try {
      await startTerminalPi();

      const answer = await engine.btw(id, { message: [{ type: "text", text: reply("beside") }] });
      expect(answer).toMatchObject({ status: "completed", text: "beside" });

      await runUserTurn("after the side question");
    } finally {
      await stop();
    }
  },
  TURN_TIMEOUT_MS,
);

test(
  "with a terminal Pi in the same folder, a fresh session lists its commands, runs one and takes a message",
  async () => {
    const { engine, id, runUserTurn, startTerminalPi, stop } = await startServiceWithSession();
    try {
      await startTerminalPi();

      const listed = await engine.commands(id);
      expect(listed.map(({ name }) => name)).toContain(FAKE_PI_COMMANDS.turnless);
      expect(await engine.runCommand(id, { name: FAKE_PI_COMMANDS.turnless })).toBeNull();

      await runUserTurn("after the command");
    } finally {
      await stop();
    }
  },
  TURN_TIMEOUT_MS,
);
