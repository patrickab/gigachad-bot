/** The scout's runner (`scout-runner.ts`): its brief, a run end to end in a reading folder, whom a scout is attributed to, and the report's MEMORY section. */
import { afterEach, expect, test } from "bun:test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";
import { git, until } from "../base/base-test-kit.ts";
import { fakeRecord, ID_1, ID_2, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { startIdleScouts } from "./scout-test-kit.ts";
import { acquireSlot, lookPiSlots } from "../pool/pi-slots.ts";
import { acquireReadingFolder, lookReadingFolders } from "../pool/reading-folders.ts";
import { callAction } from "../core.ts";
import type { Json } from "harness-bridge";
import { writeOverview } from "memory-store/repo-map";
import { saveDeadTaskWork } from "../task/prepare-branch.ts";
import { writeTask } from "../task/tasks.ts";
import { PROMPT_SCOUT_NOTES, SCOUT_REPORT_BUDGETS } from "./prompts.ts";
import { scoutBrief } from "./scout-runner.ts";
import { cancelScout, readScout, scoutDirOf, scoutDirs, scoutSnapshotRef, startScout, waitForScout, type ScoutDeclaration, type ScoutView } from "./scouts.ts";
import { callServerTool, fakePiPrompt, loadedDefinition } from "../../../harness-bridge/test/support/fakePi.ts";
import { connectEngine } from "../base/engine.ts";
import { readAgentRecords, sessionThread } from "./agent-runs.ts";
import { agentSessionEntries } from "./thread-transcript.ts";
import { useFakePiModels, useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";

// Registered before the fixture's hooks, so it runs while the case's agent dir is still set: every scout of the case ends.
let startRealScouts = () => {};
afterEach(async () => {
  startRealScouts();
  for (const dir of await scoutDirs()) await cancelScout(dir);
});
const agents = useInProcessAgents();
useCoreFixture();

function declarationIn(repo: string): ScoutDeclaration {
  return {
    id: "s1",
    role: "scout",
    caller: { kind: "session", id: "x" },
    repo,
    cwd: repo,
    concern: "CONCERN",
    params: { questions: ["QUESTION"], writes: [], length: "normal" },
    mapStore: basename(repo),
    answerContract: null,
    plan: null,
    commit: git(repo, "rev-parse", "HEAD"),
    agent: { tier: "small", model: "a/m", thinking: null },
    createdAt: "2000-01-01T00:00:00Z",
  };
}

/** The folder that the thread of the scout run of `caller` works in; fails when the scout ran as no thread. */
async function scoutThreadFolder({ caller }: Pick<ScoutDeclaration, "caller">): Promise<string> {
  const [record] = await readAgentRecords(caller);
  const thread = (await sessionThread(record!.session))!;
  return (await (await connectEngine(() => {}))!.getSession(thread)).workspace;
}

/** A declaration in `repo` whose thread scout plays `turn`, run on the fake Pi engine. */
function threadScout(repo: string, turn: string): ScoutDeclaration {
  agents.isolated();
  useFakePiModels(repo);
  const agent = { tier: "small" as const, model: "fake/echo", thinking: null };
  return { ...declarationIn(repo), id: crypto.randomUUID(), concern: fakePiPrompt(turn), agent };
}

const handsOff = (report: string) => callServerTool("factory", "submit_report", { report });

test("a scout run end to end through startScout as a thread; its report has no MEMORY section when it wrote nothing", async () => {
  const repo = makeRepo();
  const declaration = threadScout(repo, handsOff("RESULT\nthe answer"));
  writeFileSync(join(repo, "later.txt"), "later\n");
  git(repo, "add", "later.txt");
  git(repo, "commit", "-qm", "later");

  git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
  const dir = await startScout(declaration);
  const { scout } = await waitForScout(dir);

  expect(scout).toMatchObject({ state: "done" });
  // The fake model has no price: its tokens show that the run's usage is counted.
  expect(scout.usage?.output).toBeGreaterThan(0);
  expect(readFileSync(join(dir, "report.md"), "utf8")).toBe("RESULT\nthe answer\n");
  const slotDir = await scoutThreadFolder(declaration);
  const { slots } = await lookReadingFolders();
  expect(slots.find(({ slot }) => slot.dir === slotDir)).toBeDefined();
  expect(git(slotDir, "rev-parse", "HEAD")).toBe(declaration.commit);
  await until(() => git(repo, "for-each-ref", "refs/factory/scouts") === "");
  expect(slots.filter(({ owner }) => owner?.kind === "scout")).toEqual([]);
  expect((await lookPiSlots()).slots).toEqual([]);
});

test("a blank report is refused and the scout can hand over again", async () => {
  const repo = makeRepo();
  const corrected = threadScout(repo, handsOff("  ") + handsOff("RESULT\nsecond try"));
  const run = async (declaration: ScoutDeclaration) => {
    git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
    const dir = await startScout(declaration);
    return { dir, ...(await waitForScout(dir)) };
  };

  const { dir, scout: done } = await run(corrected);

  expect(done).toMatchObject({ state: "done" });
  expect(readFileSync(join(dir, "report.md"), "utf8")).toBe("RESULT\nsecond try\n");
  const { scout } = await run({ ...corrected, id: crypto.randomUUID(), concern: fakePiPrompt(handsOff("  ")) });
  expect([scout.state, scout.report]).toEqual(["failed", null]);
  expect(scout.error).toContain("blank report");
});

test("a scout with a named contract hands over its answer beside the report, after a call without a fitting one is refused", async () => {
  const repo = makeRepo();
  const answer = { workflows: [] };
  const submit = (args: Record<string, unknown>) => callServerTool("factory", "submit_report", { report: "RESULT\nshort", ...args });
  const asked = { ...threadScout(repo, submit({}) + submit({ answer }) + submit({ answer: { summary: "no lists" } })), answerContract: "workflow_list" };
  const run = async (declaration: ScoutDeclaration) => {
    git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
    return (await waitForScout(await startScout(declaration))).scout;
  };

  const named = await run(asked);
  const unnamed = await run({ ...asked, id: crypto.randomUUID(), concern: fakePiPrompt(submit({})), answerContract: null });

  expect(named).toMatchObject({ state: "done", report: "RESULT\nshort\n", answer });
  expect(unnamed).toMatchObject({ state: "done", answer: null });
});

/** The tools and the system prompt that the thread of the scout run of `caller` was started with, as its turn's `loadedDefinition` told. */
async function scoutThreadDefinition({ caller }: Pick<ScoutDeclaration, "caller">): Promise<{ tools: string[]; instructions: string }> {
  const [record] = await readAgentRecords(caller);
  type Answer = { role: string; content: { text?: string }[] };
  const messages = (await agentSessionEntries(record!.session)).flatMap(({ message }) => (message === undefined ? [] : [message as Answer]));
  const answerTexts = messages.filter(({ role }) => role === "assistant").flatMap(({ content }) => content.map(({ text }) => text ?? ""));
  return JSON.parse(answerTexts.find((text) => text.startsWith('{"tools"'))!);
}

test.each<{ answerContract: string | null; extra: { answer?: Json }; isWriter: boolean }>([
  { answerContract: "finding_outcomes", extra: { answer: { findings: [] } }, isWriter: false },
  { answerContract: "workflow_list", extra: { answer: { workflows: [] } }, isWriter: true },
  { answerContract: null, extra: {}, isWriter: true },
])("a scout is offered map_write and report_finding and asked for notes unless its answer is finding_outcomes: %j", async ({ answerContract, extra, isWriter }) => {
  const repo = makeRepo();
  const storeDirectory = join(process.env.MEMORY_STORE_ROOT!, basename(repo));
  mkdirSync(storeDirectory, { recursive: true });
  writeFileSync(join(storeDirectory, "INSTRUCTIONS.md"), "OWNER-RULES\n");
  const submit = callServerTool("factory", "submit_report", { report: "RESULT\nthe answer", ...extra });
  const declaration = { ...threadScout(repo, loadedDefinition() + submit), answerContract };
  git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);

  const dir = await startScout(declaration);
  expect((await waitForScout(dir)).scout).toMatchObject({ state: "done" });

  const { tools, instructions } = await scoutThreadDefinition(declaration);
  const brief = readFileSync(join(dir, "prompt.md"), "utf8");
  expect(tools).toEqual(expect.arrayContaining(["mcp__factory__map_read", "mcp__factory__submit_report"]));
  for (const tool of ["map_write", "report_finding"]) expect(tools.includes(`mcp__factory__${tool}`)).toBe(isWriter);
  expect(instructions.includes(PROMPT_SCOUT_NOTES)).toBe(isWriter);
  expect(instructions.includes("map_write")).toBe(isWriter);
  for (const text of ["You write the note", "OWNER-RULES"]) expect(brief.includes(text)).toBe(isWriter);
});

test("a scout is its caller's, found in a reading folder or a coder's pi-slot", async () => {
  startRealScouts = startIdleScouts();
  const repo = makeRepo();
  await writeTask({ ...fakeRecord(ID_2, repo), wave: ID_1 });
  const commit = git(repo, "rev-parse", "HEAD");
  const wave = { kind: "wave" as const, id: ID_1 };
  const coder = { kind: "task" as const, id: ID_2 };
  const readerLease = (await acquireReadingFolder({ repo, commit, owner: wave, stop: () => false }))!;
  const coderLease = (await acquireSlot({ repo, checkout: { commit }, owner: coder, stop: () => false, saveDeadHolderWork: saveDeadTaskWork }))!;
  try {
    for (const { cwd, caller } of [{ cwd: readerLease.slot.dir, caller: wave }, { cwd: coderLease.slot.dir, caller: coder }]) {
      const request = { type: "scout", task: `asked by a ${caller.kind}`, params: { writes: ["src"] } };
      const { scout } = (await callAction("scouts.start", request, { cwd, origin: "session-1" })) as { scout: ScoutView };
      expect(scout.caller).toEqual(caller);
    }
  } finally {
    await readerLease.release();
    await coderLease.release();
  }
});

test("the brief of a scout sent into another repository holds its task, questions, writes and length", async () => {
  startRealScouts = startIdleScouts();
  const caller = makeRepo();
  const explored = makeRepo(true, "explored");
  const params = { questions: ["who writes it?", "when?"], repo: explored, length: "brief", writes: ["src/"] };
  const { scout } = (await callAction("scouts.start", { type: "scout", task: "how a.txt is made", params }, { cwd: caller, origin: "session-1" })) as { scout: ScoutView };

  const { declaration } = await readScout(await scoutDirOf(scout.id));
  expect(declaration).toMatchObject({ role: "scout", repo: explored, cwd: explored });
  const { text } = await scoutBrief(declaration, explored);
  expect(text).toContain("how a.txt is made");
  expect(text).toContain("1. who writes it?\n2. when?");
  expect(text).toContain("only the overviews of: src.");
  expect(text).toContain(SCOUT_REPORT_BUDGETS.brief);
});

test("the first message of a scout holds the views of its reads beside each overview it may write, that one with the version a write names", async () => {
  const repo = makeRepo();
  for (const directory of ["src", "lib"]) mkdirSync(join(repo, directory));
  writeFileSync(join(repo, "src", "a.ts"), "/** A. */\n");
  writeFileSync(join(repo, "lib", "read.ts"), "/** READ-HEADER */\n");
  git(repo, "add", "src", "lib");
  git(repo, "commit", "-qm", "src");
  const parts = { summary: "Sources.", boundaries: ["BOUNDARY"], whereToChange: [{ change: "CHANGE", paths: ["src/a.ts"] }] };
  const written = await writeOverview({ store: basename(repo), repositoryDir: repo, directory: "src", base: null, author: { role: "scout", id: "earlier" }, parts });
  writeFileSync(join(repo, "src", "added.ts"), "/** Added. */\n");
  git(repo, "add", "src");
  git(repo, "commit", "-qm", "added");

  const params = { questions: ["QUESTION"], writes: ["src"], reads: [{ path: "lib/read.ts" }], length: "brief" as const };
  const { text, delivered } = await scoutBrief({ ...declarationIn(repo), params }, repo);

  expect(written.ok).toBe(true);
  for (const shown of [written.ok ? written.overview.version : "", "src/added.ts", "BOUNDARY", "CHANGE: `src/a.ts`", "READ-HEADER"]) expect(text).toContain(shown);
  expect(delivered.map(({ target, path, level }) => [target, path, level])).toEqual([["directory", "src", "reduced"], ["file", "lib/read.ts", "reduced"]]);
});

test.each([
  { asked: {}, hasUsualSections: true },
  { asked: { form: "One word: yes or no" }, hasUsualSections: false },
])("the brief asks for the report in the caller's form, else in the usual sections: $asked", async ({ asked, hasUsualSections }) => {
  const repo = makeRepo();
  const params = { questions: ["QUESTION"], writes: [], length: "brief" as const, ...asked };

  const { text } = await scoutBrief({ ...declarationIn(repo), params }, repo);

  expect(text.includes(SCOUT_REPORT_BUDGETS.brief)).toBe(hasUsualSections);
  expect(text.includes("RESULT")).toBe(hasUsualSections);
  expect(text.includes("## Report form")).toBe(!hasUsualSections);
  if (asked.form !== undefined) expect(text).toContain(asked.form);
});

test.each([
  { asked: {}, ending: "MEMORY\n- (the root)\n- sub\n" },
  { asked: { form: "Free text" }, ending: "RESULT\nthe answer\n" },
])("a done scout that wrote notes ends its report with a MEMORY section only without a form: $asked", async ({ asked, ending }) => {
  const repo = makeRepo();
  mkdirSync(join(repo, "sub"));
  writeFileSync(join(repo, "sub", "b.txt"), "b\n");
  git(repo, "add", "sub");
  git(repo, "commit", "-qm", "sub");
  const writes = [
    { directory: "", summary: "ROOT-OVERVIEW", description: "ROOT-OVERVIEW" },
    { directory: "sub", summary: "SUB-OVERVIEW", description: "SUB-OVERVIEW" },
  ];
  const turn = writes.map((write) => callServerTool("factory", "map_write", write)).join("") + handsOff("RESULT\nthe answer");
  const declaration = { ...threadScout(repo, turn), params: { writes: ["", "sub"], ...asked } };
  git(repo, "update-ref", scoutSnapshotRef(declaration.id), declaration.commit);
  const dir = await startScout(declaration);
  expect((await waitForScout(dir)).scout).toMatchObject({ state: "done" });

  const report = readFileSync(join(dir, "report.md"), "utf8");
  expect(report.endsWith(ending)).toBe(true);
});
