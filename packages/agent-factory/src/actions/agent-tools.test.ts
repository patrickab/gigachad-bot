/** The role tools of the agent tool table and the orchestrator's closing, against a wave written into the core fixture. */
import { mkdirSync, writeFileSync } from "node:fs";
import { basename, dirname, join } from "node:path";
import { readReportedFindings } from "memory-store/exploration";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { describe, expect, spyOn, test } from "bun:test";
import { noticeInputs } from "../views/tree-input.ts";
import { assignAgentValues, until } from "../base/base-test-kit.ts";
import { reportScout, startIdleScouts } from "../agents/scout-test-kit.ts";
import { readScout, scoutDirs } from "../agents/scouts.ts";
import { approvedPlanStore, caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import type { PlanState } from "../answers.ts";
import { readStore, writeStore } from "../base/store-test-kit.ts";
import { decisionsOfFact, readContract, stampOf } from "../wave/contracts.ts";
import { pendingNotices } from "../notify/notify.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { waveLockPath, createWave, readWave } from "../wave/wave-store.ts";
import type { OrchestrationDone } from "agent-definitions/contracts";
import { recordOrchestration } from "../wave/orchestration-closing.ts";
import { HAND_OVER_CHECKS } from "./hand-over-tool.ts";
import { callInProcess, runToolCallsInProcess } from "./actions-test-kit.ts";
import { AGENT_TOOLS, isToolOfRole, type AgentToolResult } from "./agent-tools.ts";
import * as cliCalls from "./factory-call.ts";
import { threadRecordPath, type ThreadRecord } from "../agents/tool-server.ts";

useCoreFixture();

/** Runs the table's tool `name` as the agent holding `values`. */
async function call(values: Record<string, string>, name: string, params: Record<string, unknown>, cwd = "/reviews") {
  const unassign = assignAgentValues(values);
  try {
    const tool = AGENT_TOOLS.find((candidate) => candidate.name === name)!;
    return await tool.execute(params, { cwd, sessionId: "reviewer-session", signal: new AbortController().signal });
  } finally {
    unassign();
  }
}

const reviewerValues = (wave: string, task: string | null, plan: string | null) => ({ FACTORY_REVIEW_WAVE: wave, FACTORY_REVIEW_TASK: task ?? "", FACTORY_REVIEW_PLAN: plan ?? "" });

/** Writes the thread record of `session`, by default a reviewer's; answers its workspace. */
function writeThread(session: string, fields: Partial<ThreadRecord>): string {
  const workspace = makeRepo();
  mkdirSync(dirname(threadRecordPath(session)), { recursive: true });
  writeFileSync(threadRecordPath(session), JSON.stringify({ role: "reviewer", systemPrompt: "", values: {}, startedAt: 0, workspace, ...fields }));
  return workspace;
}

const ORIGIN = "supervisor-of-reviewer-test";

/** A wave declared by `ORIGIN` on a real repo, its runner's lock held as while its reviewer runs (no runner starts). */
async function heldWave(): Promise<{ id: string; release: () => Promise<void> }> {
  const id = crypto.randomUUID();
  const repo = makeRepo();
  await createWave({ id, repo, tag: "rt/w1", plan: null, title: "wave", request: "r", branch: "main-rt-w1", target: "main", base: "abc", origin: ORIGIN, createdAt: new Date().toISOString(), overrides: {} });
  await lockFile(waveLockPath(id), "held by the test");
  return { id, release: () => unlockFile(waveLockPath(id)) };
}

describe("role tools", () => {
  test("map_read reads the map of the planner's folder, though no plan store is the planner's", async () => {
    const repo = makeRepo();
    const answer = await call({ FACTORY_PLANNER_RUN: "run-1", FACTORY_PLANNER_REPO: repo }, "map_read", {}, repo);
    expect(answer).toMatchObject({ isError: false, text: expect.stringContaining(basename(repo)) });
  });

  test("feedback in the fit pass (no task) is stored as a friction finding of its wave, also when the categories lack friction", async () => {
    const repo = makeRepo(true, "fit-feedback-repo");
    const { plan } = await approvedPlanStore(repo);
    const id = crypto.randomUUID();
    await createWave({ id, repo: plan.repo, tag: "rt/fb", plan: plan.plan, title: "wave", request: "r", branch: "main-rt-fb", target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
    const values = reviewerValues(id, null, plan.plan);
    writeThread("reviewer-session", { values, findingCategories: { speed: "A user waits." } });

    const result = await call(values, "feedback", { kind: "context", what: "the fit pass read every task's diff again" }, repo);

    expect(result.isError).toBe(false);
    expect(await readReportedFindings(basename(repo))).toMatchObject([{ category: "friction", impact: "medium", title: "the fit pass read every task's diff again", task: "", wave: id, plan: plan.plan }]);
    expect(await (await openBrainstorm(repo)).logs.feedback.state()).toEqual([]);
  });

  type Orchestrator = {
    run(name: string, params: Record<string, unknown>, cwd?: string): ReturnType<typeof call>;
    check(params: unknown): Promise<void>;
    close(params: unknown): ReturnType<typeof recordOrchestration>;
  };
  /** An orchestrated wave of `plan` (its store under the fixture's root), or of a bare store "plan-adv" without a plan record. */
  async function withOrchestratedWave(body: (orchestrator: Orchestrator, root: string, id: string) => Promise<void>, plan?: PlanState): Promise<void> {
    const root = plan === undefined ? join(caseDir, "adv-stores") : process.env.MEMORY_STORE_ROOT!;
    const store = plan?.plan ?? "plan-adv";
    if (plan === undefined) writeStore(root, store, { memories: {}, docs: {}, dirs: ["run"] });
    const id = crypto.randomUUID();
    await createWave({ id, repo: plan?.repo ?? makeRepo(), tag: "team/w@1", plan: store, title: "wave", request: "r", branch: "main-adv", target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
    const env = { MEMORY_STORE_ROOT: root, FACTORY_ORCHESTRATOR_PLAN: store, FACTORY_ORCHESTRATOR_WAVE: id, FACTORY_ORCHESTRATOR_WORKTREE: caseDir };
    const saved = { ...process.env };
    Object.assign(process.env, env);
    try {
      const orchestrator: Orchestrator = {
        run: (name, params, cwd) => call(env, name, params, cwd),
        check: async (params) => HAND_OVER_CHECKS.get("orchestration_done")!(params, { values: env, given: null }),
        close: (params) => recordOrchestration(params as OrchestrationDone, { wave: id, plan: store }),
      };
      await body(orchestrator, root, id);
    } finally {
      for (const key of Object.keys(env)) {
        if (saved[key] === undefined) delete process.env[key];
        else process.env[key] = saved[key];
      }
    }
  }

  const contractPaths = (root: string, name: string) => Object.keys(readStore(root, "plan-adv").memories).filter((path) => path.startsWith(`run/contract/${name}`));
  const waveContracts = async (id: string) => (await readWave(id)).fold.contracts;

  test("orchestration_done stores the decisions with their reasons in the wave's own contract", async () => {
    await withOrchestratedWave(async (orchestrator, root, id) => {
      const valid = { key: "d", decision: "d", reason: "r" };
      const invalid = [
        { summary: "s", decisions: [] },
        { summary: "s", decisions: [{ ...valid, reason: "" }] },
        { summary: " ", decisions: [valid] },
        { summary: "s", decisions: [{ ...valid, key: "No Key" }] },
        { summary: "s", decisions: [valid, valid] },
        { summary: "s", decisions: [valid], withdrawn: ["unknown"] },
      ];
      for (const params of invalid) await expect(orchestrator.check({ plan_complete: false, ...params })).rejects.toThrow("orchestration_done");
      expect(contractPaths(root, "wave-team-w-1")).toEqual([]);
      const decisions = [
        { key: "parser", decision: "parser owns tokens", reason: "one home per enum" },
        { key: "cache", decision: "no cache", reason: "files change often" },
      ];
      await orchestrator.close({ summary: "s", decisions });
      const stored = readStore(root, "plan-adv").memories["run/contract/wave-team-w-1/decisions"]!;
      expect(stored).toHaveLength(1);
      for (const text of ["parser owns tokens", "one home per enum", "no cache", "files change often"]) expect(stored[0]).toContain(text);
      expect(await waveContracts(id)).toContain("wave-team-w-1");
    });
  });

  test("orchestration_done's closing holds every entry's text, its owner_notes only the owner entries with their sections; a bad audience is refused", async () => {
    await withOrchestratedWave(async (orchestrator) => {
      const decisions = [{ key: "d", decision: "d", reason: "r" }];
      const owner = (text: string) => ({ text, audience: "owner" });
      const internal = (text: string) => ({ text, audience: "internal" });
      await expect(orchestrator.check({ summary: "s", plan_complete: false, decisions, limits: [{ text: "l", audience: "user" }] })).rejects.toThrow("audience");
      const params = {
        summary: "s",
        plan_complete: true,
        decisions,
        deviations: [internal("dev-internal"), owner("dev-owner")],
        owner_changes: [owner("change-owner")],
        breaking: ["field x removed"],
        follow_ups: [internal("follow-internal")],
        limits: [owner("limit-owner"), internal("limit-internal")],
      };
      expect(await orchestrator.close(params)).toEqual({
        summary: "s",
        plan_complete: true,
        deviations: ["dev-internal", "dev-owner"],
        owner_changes: ["change-owner"],
        breaking: ["field x removed"],
        follow_ups: ["follow-internal"],
        limits: ["limit-owner", "limit-internal"],
        owner_notes: [
          { section: "can_do", text: "change-owner" },
          { section: "differs", text: "dev-owner" },
          { section: "limits", text: "limit-owner" },
        ],
      });
    });
  });

  test("a closing that states, changes and withdraws decisions changes nothing when recorded again", async () => {
    await withOrchestratedWave(async (orchestrator, root, id) => {
      const decision = (key: string, text: string) => ({ key, decision: text, reason: "r" });
      await orchestrator.close({ summary: "s", plan_complete: false, decisions: [decision("kept", "KEPT"), decision("gone", "GONE")] });
      const closing = { summary: "s", plan_complete: false, decisions: [decision("kept", "CHANGED"), decision("new", "NEW")], withdrawn: ["gone"] };
      const stored = async () => ({
        texts: readStore(root, "plan-adv").memories["run/contract/wave-team-w-1/decisions"],
        version: stampOf(await readContract("plan-adv", "wave-team-w-1")),
        events: (await readWave(id)).events,
      });
      await orchestrator.check(closing);
      await orchestrator.close(closing);
      const first = await stored();

      await orchestrator.close(closing);

      expect(await stored()).toEqual(first);
      await expect(orchestrator.check(closing)).rejects.toThrow("gone");
    });
  });

  test("the orchestrator's feedback lands in the repository's findings; orchestration_done's decisions only in the wave's contract", async () => {
    const repo = makeRepo(true, "returns-repo");
    const { plan } = await approvedPlanStore(repo);
    await withOrchestratedWave(async (orchestrator, root, id) => {
      writeThread("reviewer-session", { role: "orchestrator", values: { FACTORY_ORCHESTRATOR_WAVE: id, FACTORY_ORCHESTRATOR_PLAN: plan.plan } });
      await orchestrator.run("feedback", { kind: "context", what: "read much" }, repo);
      const decisions = [
        { key: "parser", decision: "parser owns tokens", reason: "one home per enum" },
        { key: "cache", decision: "no cache", reason: "files change often" },
      ];
      await orchestrator.close({ summary: "s", decisions });
      const brainstorm = await openBrainstorm(repo);
      expect(await readReportedFindings(basename(repo))).toMatchObject([{ title: "read much", wave: id }]);
      expect(await brainstorm.logs.decision.state()).toEqual([]);
      const stored = readStore(root, plan.plan).memories["run/contract/wave-team-w-1/decisions"]!;
      expect(decisionsOfFact(stored[0]!)).toEqual(decisions.map(({ decision }) => decision));
    }, plan);
  });

  test("the orchestrator's contract_write creates a document contract with write_doc, replaces it at the version its last answer named, refuses add on it, and creates a directory contract with add that the wave lists", async () => {
    await withOrchestratedWave(async (orchestrator, root, id) => {
      const contractWrite = (params: Record<string, unknown>) => orchestrator.run("contract_write", params);
      const versionIn = ({ text }: AgentToolResult) => /version (\w+)/.exec(text)?.[1];
      const first = await contractWrite({ name: "api-doc", op: { op: "write_doc", text: "first" } });
      expect(first.isError).toBe(false);
      expect(Object.keys(readStore(root, "plan-adv").docs)).toEqual(["run/contract/api-doc.md"]);
      const second = await contractWrite({ name: "api-doc", op: { op: "write_doc", version: versionIn(first), text: "second" } });
      expect(second.isError).toBe(false);
      expect(readStore(root, "plan-adv").docs["run/contract/api-doc.md"]).toBe("second");
      expect((await contractWrite({ name: "api-doc.md", op: { op: "write_doc", version: versionIn(second), text: "third" } })).isError).toBe(false);
      expect(Object.keys(readStore(root, "plan-adv").docs)).toEqual(["run/contract/api-doc.md"]);
      expect(readStore(root, "plan-adv").docs["run/contract/api-doc.md"]).toBe("third");
      expect((await contractWrite({ name: "api-doc", op: { op: "add", path: "x", description: "d", text: "t" } })).isError).toBe(true);
      const added = await contractWrite({ name: "shared", op: { op: "add", path: "shape", description: "the shape", text: "t" } });
      expect(added.isError).toBe(false);
      expect(contractPaths(root, "shared")).toEqual(["run/contract/shared/shape"]);
      expect(await waveContracts(id)).toContain("shared");
    });
  });

  test("notify_supervisor sends one quiet notice to the wave's origin and the review goes on", async () => {
    const { id, release } = await heldWave();
    try {
      const notify = (text: string) => call(reviewerValues(id, "4ae7325b-task", null), "notify_supervisor", { text });
      expect((await notify("contract api lacks the error case")).isError).toBe(false);
      const { tasks, waves } = await noticeInputs(ORIGIN);
      // Only the note: the wave's other notice (interrupted: no runner drives it in this test) is not the reviewer's.
      const notices = pendingNotices(tasks, waves).filter((notice) => notice.key.includes(":note:"));
      expect(notices.map((notice) => [notice.origin, notice.card.tone])).toEqual([[ORIGIN, "quiet"]]);
      expect((await notify(" ")).isError).toBe(true);
    } finally {
      await release();
    }
  });
});

describe("spawn_subagent", () => {
  test.each([
    { old: { concern: "how a works", questions: ["why?"], length: "brief", writes: ["src"] }, role: "scout", params: { questions: ["why?"], length: "brief", writes: ["src"] } },
    { old: { concern: "is it so?", role: "explainer", questions: ["why?"], length: "brief", writes: ["src"] }, role: "explainer", params: { questions: ["why?"] } },
  ])("the retired scout tool turns its old arguments into the call of a $role and waits for its report", async ({ old, role, params }) => {
    const actionCall = spyOn(cliCalls, "factoryCall").mockImplementation(callInProcess);
    const undos = [startIdleScouts(), runToolCallsInProcess(), () => actionCall.mockRestore()];
    try {
      const answer = call({}, "scout", old, makeRepo());
      await until(async () => (await scoutDirs()).length > 0);
      const [dir] = await scoutDirs();
      await reportScout(dir, "RESULT\nthe answer");
      expect(await answer).toMatchObject({ isError: false, text: expect.stringContaining("the answer") });
      expect((await readScout(dir)).declaration).toMatchObject({ role, concern: old.concern, params });
    } finally {
      for (const undo of undos) undo();
    }
  });

  test("only an orchestrator may still call the retired scout tool", () => {
    expect(["orchestrator", "planner", "reviewer", "supervisor"].filter((role) => isToolOfRole(role, "scout"))).toEqual(["orchestrator"]);
  });

  test.each([
    { given: { tier: "mini" }, named: "tier" },
    { given: { params: { wait: true } }, named: "params.wait" },
    { given: { params: { repo: "/elsewhere" } }, named: "params.repo" },
  ])("a factory agent's call with $named is refused naming it", async ({ given, named }) => {
    const answer = await call({}, "spawn_subagent", { type: "scout", task: "how a works", ...given });
    expect(answer).toMatchObject({ isError: true, text: expect.stringContaining(named) });
    expect(await scoutDirs()).toEqual([]);
  });
});

describe("report_finding", () => {
  const SESSION = "finding-thread";
  const CATEGORIES = { style: "Code reads badly.", speed: "A user waits." };
  const REPORT = { category: "style", impact: "medium", title: "t", problem: "p", evidence: [{ file: "a.txt", line: 1 }] };
  const reportFinding = AGENT_TOOLS.find((tool) => tool.name === "report_finding")!;

  test.each<[string, Partial<ThreadRecord>, string[]]>([
    ["the categories of its record", { findingCategories: CATEGORIES }, ["style", "speed"]],
    ["the factory's defaults when an older release launched it", {}, ["security", "data-loss", "performance", "friction", "wish"]],
  ])("a thread is listed and held to %s", async (_name, fields, names) => {
    const cwd = writeThread(SESSION, fields);
    const { description, parameters } = await reportFinding.listingFor!("reviewer", SESSION);
    expect(parameters).toMatchObject({ properties: { category: { enum: names } } });
    for (const name of names) expect(description).toContain(`${name}: `);

    const report = (params: object) => reportFinding.execute({ ...REPORT, ...params }, { cwd, sessionId: SESSION, signal: new AbortController().signal });
    expect((await report({ category: names[0] })).isError).toBe(false);
    const refused = await report({ category: "other" });
    expect(refused.isError).toBe(true);
    for (const name of names) expect(refused.text).toContain(name);
    expect(await report({ category: names[0], evidence: [] })).toMatchObject({ isError: true, text: expect.stringContaining("evidence") });
  });

  test("an orchestrator an older release granted ask_supervisor can still call it, no other role", () => {
    expect(AGENT_TOOLS.map(({ name }) => name)).toContain("ask_supervisor");
    expect(["orchestrator", "planner", "reviewer", "supervisor"].filter((role) => isToolOfRole(role, "ask_supervisor"))).toEqual(["orchestrator"]);
  });

  test("a thread an older release granted feedback can still call it", async () => {
    const { plan } = await approvedPlanStore(makeRepo(true, "old-thread-repo"));
    const workspace = writeThread(SESSION, { role: "orchestrator", values: { FACTORY_ORCHESTRATOR_WAVE: "wave-1", FACTORY_ORCHESTRATOR_PLAN: plan.plan } });
    // The child the tool server runs a call in: it refuses a tool outside the role's.
    const child = Bun.spawn(["bun", join(import.meta.dir, "..", "agent-call.ts"), "feedback", "--session", SESSION], {
      env: process.env,
      stdin: new Blob([JSON.stringify({ kind: "context", what: "read much" })]),
      stdout: "pipe",
      stderr: "inherit",
    });
    const answer = (await new Response(child.stdout).json()) as AgentToolResult;

    expect(answer.isError).toBe(false);
    expect(await readReportedFindings(basename(workspace))).toMatchObject([{ title: "read much", wave: "wave-1" }]);
  });
});
