/**
 * A read-only role child as an engine thread (`role-child.ts`): scouts on the Pi engine with harness-bridge's fake native
 * Pi. The threads resolve their places under the file's own home, so the machine's global place file never applies.
 * - The three scouts run once, one after the other on one engine and one tool server (`scoutRuns`); the tests only read
 *   what they left
 * - A role child without an engine, on the host's Pi: `role-child.test.ts`, and `scout-runner.test.ts` for a scout
 */
import { expect, test } from "bun:test";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { callServerTool, fakePiPrompt, loadedDefinition, outsideReply, reply, writeFileToolCall } from "../../../harness-bridge/test/support/fakePi.ts";
import { lockHeld } from "../base/lock.ts";
import { agentConfigPath } from "../base/settings.ts";
import { stopProcesses } from "../base/spawn.ts";
import type { PiEvent } from "../pool/pi-slot-host.ts";
import type { PiSlot } from "../pool/pi-slots.ts";
import { caseDir, fakePiEngine, git, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { sessionFile } from "./agent-runs.ts";
import { agentSessionEntries } from "./thread-transcript.ts";
import { runRoleChild, withRoleSlot, type RoleLaunch } from "./role-child.ts";
import { toolServerPaths } from "./tool-server.ts";

useCoreFixture();

const ENGINE_TEST_TIMEOUT_MS = 120_000;
const SCOUT_ID = "scout-7";

/** The run of the scout `name` in a slot of `repo`, which `prepareSlot` changes first, and the session it left. */
async function runScout(name: string, repo: string, prompt: string, prepareSlot: (slotDir: string) => void = () => {}) {
  const session = { dir: join(caseDir, `${name}-session`), id: `${name}-session-id` };
  const request = { repo, commit: git(repo, "rev-parse", "HEAD"), owner: { kind: "scout" as const, id: SCOUT_ID }, child: false, session, cancelled: () => false };
  let slotDir = "";
  const launch = (slot: PiSlot): RoleLaunch => ({
    slot,
    dir: session.dir,
    sessionId: session.id,
    agentRole: "scout",
    handle: `scout:${SCOUT_ID}`,
    caller: { kind: "session", id: "caller" },
    agent: { tier: "small", model: "fake/echo", thinking: null },
    rolePrompt: undefined,
    prompt,
    values: { FACTORY_SCOUT_ID: SCOUT_ID },
    log: () => {},
    cancelled: () => false,
  });
  const run = await withRoleSlot(request, (slot) => {
    slotDir = slot.dir;
    prepareSlot(slot.dir);
    return runRoleChild("scout", launch(slot));
  });
  return { run: run!, slotDir, sessionFile: await sessionFile(session), entries: await agentSessionEntries(session) };
}

const assistantTexts = (events: PiEvent[]) =>
  events.flatMap((event) => {
    const message = event.message as { role?: string; content?: { type: string; text?: string }[] } | undefined;
    if (event.type !== "message_end" || message?.role !== "assistant") return [];
    return (message.content ?? []).flatMap((part) => (part.type === "text" ? [part.text] : []));
  });

async function stopToolServer(): Promise<void> {
  const { lock } = toolServerPaths();
  if (!existsSync(lock)) return;
  const pid = Number(readFileSync(lock, "utf8").split(" ")[0]);
  await stopProcesses(async () => ((await lockHeld(lock)) ? [pid] : []), "the tool server");
}

/** A project place file that adds the context file `note` of its own folder. */
const placeAdding = (note: string) => `---\ncontextFiles: ["role:${note}"]\n---\n`;
const COMMITTED_NOTE = "NOTE OF THE COMMITTED PLACE";
const WORKING_TREE_NOTE = "NOTE OF THE UNCOMMITTED PLACE";

/** A repository with a committed project place that adds `COMMITTED_NOTE`. */
function repoWithPlace(): string {
  const repo = makeRepo(true, "placed");
  mkdirSync(join(repo, ".agents"));
  writeFileSync(join(repo, ".agents", "place.md"), placeAdding("committed-note.md"));
  writeFileSync(join(repo, ".agents", "committed-note.md"), COMMITTED_NOTE);
  writeFileSync(join(repo, ".agents", "working-tree-note.md"), WORKING_TREE_NOTE);
  git(repo, "add", "-A");
  git(repo, "commit", "--quiet", "-m", "place");
  return repo;
}

async function runScouts() {
  const editing = fakePiPrompt(
    callServerTool("factory", "bash", { command: 'printf %s "$FACTORY_SCOUT_ID"' }),
    writeFileToolCall("stray.txt", "an edit"),
    reply(JSON.stringify({ report: "THREAD REPORT" })),
  );
  const asked = fakePiPrompt(outsideReply(JSON.stringify({ report: "ASKED REPORT" })), reply("no JSON"));
  // The tool call ends the definition's message: the handoff is the text of the turn's final message alone.
  const placed = fakePiPrompt(loadedDefinition(), callServerTool("factory", "bash", { command: "true" }), reply(JSON.stringify({ report: "PLACED" })));
  const editPlace = (slotDir: string) => writeFileSync(join(slotDir, ".agents", "place.md"), placeAdding("working-tree-note.md"));

  const pi = fakePiEngine(caseDir);
  writeFileSync(agentConfigPath(), pi.agentsYaml({ agents: true }));
  try {
    return {
      editing: await runScout("editing", makeRepo(true, "edited"), editing),
      asked: await runScout("asked", makeRepo(true, "asked"), asked),
      placed: await runScout("placed", repoWithPlace(), placed, editPlace),
    };
  } finally {
    await stopToolServer().finally(() => pi.stop());
  }
}

/** The file's scouts, run by the first test that asks: its case dir stays until the file ends. */
let runs: ReturnType<typeof runScouts> | undefined;
const scoutRuns = () => (runs ??= runScouts());

test(
  "with an engine the scout runs as a thread: typed handoff, Pi-shaped events, no session file, its edit put back",
  async () => {
    const { run, slotDir, sessionFile, entries } = (await scoutRuns()).editing;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(run.handoff).toEqual({ report: "THREAD REPORT" });
    const toolEnd = run.events.find((event) => event.type === "tool_execution_end" && event.toolName === "bash");
    expect(toolEnd).toMatchObject({ isError: false, result: { content: [{ type: "text", text: SCOUT_ID }] } });
    const answered = run.events.filter((event) => event.type === "message_end" && (event.message as { role: string }).role === "assistant");
    expect(answered.some((event) => (event.message as { usage: { output: number } }).usage.output > 0)).toBe(true);

    expect(run.edited).toContain("stray.txt");
    expect(existsSync(join(slotDir, "stray.txt"))).toBe(false);

    expect(sessionFile).toBeNull();
    expect(entries.map((entry) => (entry.message as { role: string }).role)).toContain("toolResult");
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a scout whose last message is no handoff is asked for it, and what that cost is counted",
  async () => {
    const { run, entries } = (await scoutRuns()).asked;

    expect(run.end).toEqual({ kind: "settled", error: null });
    expect(run.handoff).toEqual({ report: "ASKED REPORT" });
    expect(entries.filter((entry) => entry.type === "usage")).toHaveLength(1);
  },
  ENGINE_TEST_TIMEOUT_MS,
);

test(
  "a scout thread's definition holds the project place committed on the default branch, not the working tree's",
  async () => {
    const { run } = (await scoutRuns()).placed;

    expect(run.end).toEqual({ kind: "settled", error: null });
    const { instructions } = JSON.parse(assistantTexts(run.events)[0]!) as { instructions: string };
    expect(instructions).toContain(COMMITTED_NOTE);
    expect(instructions).not.toContain(WORKING_TREE_NOTE);
  },
  ENGINE_TEST_TIMEOUT_MS,
);
