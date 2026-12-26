/** The role tools of the agent tool table and the orchestrator's closing, against a wave written into the core fixture. */
import { join } from "node:path";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { describe, expect, test } from "bun:test";
import { callAction } from "../core.ts";
import { noticeInputs } from "../views/tree-input.ts";
import { assignAgentValues } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import type { PlanState, WaveView } from "../answers.ts";
import { readStore, writeStore } from "../base/store-test-kit.ts";
import { decisionsOfFact } from "../wave/contracts.ts";
import { pendingNotices } from "../notify/notify.ts";
import { lockFile, unlockFile } from "../base/lock.ts";
import { waveLockPath, createWave, readWave } from "../wave/wave-store.ts";
import { recordOrchestration, type OrchestrationDoneParams } from "../wave/orchestration-closing.ts";
import { AGENT_TOOLS } from "./agent-tools.ts";

useCoreFixture();

/** Runs the table's tool `name` as the agent holding `values`. */
async function call(values: Record<string, string>, name: string, params: Record<string, unknown>) {
  const unassign = assignAgentValues(values);
  try {
    const tool = AGENT_TOOLS.find((candidate) => candidate.name === name)!;
    return await tool.execute(params, { cwd: "/reviews", sessionId: "reviewer-session", signal: new AbortController().signal });
  } finally {
    unassign();
  }
}

const reviewerValues = (wave: string, task: string | null, plan: string | null) => ({ FACTORY_REVIEW_WAVE: wave, FACTORY_REVIEW_TASK: task ?? "", FACTORY_REVIEW_PLAN: plan ?? "" });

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
  test("feedback in the fit pass (no task) is the wave's: stored with task null and listed by waves.get", async () => {
    const { plan } = await approvedPlanStore(makeRepo(true, "fit-feedback-repo"));
    const id = crypto.randomUUID();
    await createWave({ id, repo: plan.repo, tag: "rt/fb", plan: plan.plan, title: "wave", request: "r", branch: "main-rt-fb", target: "main", base: "abc", origin: null, createdAt: new Date().toISOString(), overrides: {} });
    const result = await call(reviewerValues(id, null, plan.plan), "feedback", { kind: "context", what: "the fit pass read every task's diff again" });
    expect(result.isError).toBe(false);
    const { wave } = (await callAction("waves.get", { id })) as { wave: WaveView };
    expect(wave.feedback).toEqual([{ kind: "context", what: "the fit pass read every task's diff again", cost: null, suggestion: null, task: null, wave: id, role: "reviewer" }]);
  });

  type Orchestrator = { run(name: string, params: Record<string, unknown>): ReturnType<typeof call>; close(params: unknown): ReturnType<typeof recordOrchestration> };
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
        run: (name, params) => call(env, name, params),
        close: (params) => recordOrchestration(params as OrchestrationDoneParams, { wave: id, plan: store }),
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
      const invalid = [{ summary: "s", decisions: [] }, { summary: "s", decisions: [{ decision: "d", reason: "" }] }];
      for (const params of invalid) await expect(orchestrator.close(params)).rejects.toThrow("orchestration_done");
      expect(contractPaths(root, "wave-team-w-1")).toEqual([]);
      const decisions = [
        { decision: "parser owns tokens", reason: "one home per enum" },
        { decision: "no cache", reason: "files change often" },
      ];
      await orchestrator.close({ summary: "s", decisions });
      const stored = readStore(root, "plan-adv").memories["run/contract/wave-team-w-1/decisions"]!;
      expect(stored).toHaveLength(1);
      for (const text of ["parser owns tokens", "one home per enum", "no cache", "files change often"]) expect(stored[0]).toContain(text);
      expect(await waveContracts(id)).toContain("wave-team-w-1");
      await orchestrator.close({ summary: "s", decisions: [decisions[0]] });
      expect(readStore(root, "plan-adv").memories["run/contract/wave-team-w-1/decisions"]).toHaveLength(2);
    });
  });

  test("orchestration_done's closing holds every entry's text, its owner_notes only the owner entries with their sections; a bad audience is refused", async () => {
    await withOrchestratedWave(async (orchestrator) => {
      const decisions = [{ decision: "d", reason: "r" }];
      const owner = (text: string) => ({ text, audience: "owner" });
      const internal = (text: string) => ({ text, audience: "internal" });
      await expect(orchestrator.close({ summary: "s", decisions, limits: [{ text: "l", audience: "user" }] })).rejects.toThrow("audience");
      const params = {
        summary: "s",
        decisions,
        deviations: [internal("dev-internal"), owner("dev-owner")],
        owner_changes: [owner("change-owner")],
        breaking: ["field x removed"],
        follow_ups: [internal("follow-internal")],
        limits: [owner("limit-owner"), internal("limit-internal")],
      };
      expect(await orchestrator.close(params)).toEqual({
        summary: "s",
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

  test("the orchestrator's feedback lands in the plan's brainstorm, from its plan record; orchestration_done's decisions only in the wave's contract", async () => {
    const repo = makeRepo(true, "returns-repo");
    const { plan, planId } = await approvedPlanStore(repo);
    await withOrchestratedWave(async (orchestrator, root) => {
      await orchestrator.run("feedback", { kind: "context", what: "read much" });
      const decisions = [
        { decision: "parser owns tokens", reason: "one home per enum" },
        { decision: "no cache", reason: "files change often" },
      ];
      await orchestrator.close({ summary: "s", decisions });
      const brainstorm = await openBrainstorm(repo);
      const fromOf = async (log: { state(): Promise<{ from: string[] }[]> }) => (await log.state()).map((item) => item.from);
      expect(await fromOf(brainstorm.logs.feedback)).toEqual([[planId]]);
      expect(await brainstorm.logs.decision.state()).toEqual([]);
      const stored = readStore(root, plan.plan).memories["run/contract/wave-team-w-1/decisions"]!;
      expect(decisionsOfFact(stored[0]!)).toEqual(decisions.map(({ decision }) => decision));
    }, plan);
  });

  test("the orchestrator's contract_write creates a document contract with write_doc, replaces it, refuses add on it, and creates a directory contract with add that the wave lists", async () => {
    await withOrchestratedWave(async (orchestrator, root, id) => {
      const contractWrite = (params: Record<string, unknown>) => orchestrator.run("contract_write", params);
      expect((await contractWrite({ name: "api-doc", op: { op: "write_doc", text: "first" } })).isError).toBe(false);
      expect(Object.keys(readStore(root, "plan-adv").docs)).toEqual(["run/contract/api-doc.md"]);
      expect((await contractWrite({ name: "api-doc", op: { op: "write_doc", text: "second" } })).isError).toBe(false);
      expect(readStore(root, "plan-adv").docs["run/contract/api-doc.md"]).toBe("second");
      expect((await contractWrite({ name: "api-doc.md", op: { op: "write_doc", text: "third" } })).isError).toBe(false);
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
