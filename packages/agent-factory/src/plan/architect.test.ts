/** The architect's turn (`architect.ts`) and its tools in the role child's extension, over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { mkdirSync, readFileSync } from "node:fs";
import { basename, join } from "node:path";
import { callAction } from "../core.ts";
import { assignAgentValues, caseTests, git, noted, restoreEnv, until } from "../base/base-test-kit.ts";
import { approvedPlanStore, caseDir, makeRepo, useCoreFixture } from "../task/core-test-kit.ts";
import { appendArchitectEvent, architectContracts, architectDir, readArchitectLog, runArchitect, type ArchitectEvent } from "./architect.ts";
import { readStore, writeStore } from "../base/store-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { listWaves } from "../wave/wave-store.ts";
import { readPlanState } from "./plan-state.ts";
import { loadSettings } from "../base/config.ts";
import { resolveSettings } from "../base/settings.ts";
import { useInProcessAgents } from "../wave/in-process-agents-test-kit.ts";
import { useInProcessRunners } from "../workspace/runner-test-kit.ts";

useInProcessAgents();
useInProcessRunners();
useCoreFixture();
const test = caseTests();

type Plan = { repo: string; store: string };

const storeRoot = () => join(caseDir, "stores");
const DONE = {
  decisions: [{ decision: "m1/a owns the api", reason: "it builds the server" }],
  specifications: [
    { specification: "specification-1", provides: ["api"], consumes: [] },
    { specification: "specification-2", provides: [], consumes: ["api"] },
  ],
};
type Turn = Extract<ArchitectEvent, { kind: "turn" }>;
const API_CONTRACT = { name: "api", op: { op: "add", path: "shape", description: "The api shape", text: "the api shape" } };

/** A started plan with contract `core`. */
async function plannedPlan(): Promise<Plan> {
  mkdirSync(storeRoot(), { recursive: true });
  Object.assign(process.env, { MEMORY_STORE_ROOT: storeRoot() });
  const repo = makeRepo(true, "repo");
  await callAction("repos.add", {}, { cwd: repo });
  const { plan: { plan: store } } = await approvedPlanStore(repo);
  const planData = readStore(storeRoot(), store);
  writeStore(storeRoot(), store, { ...planData, memories: { ...planData.memories, "run/contract/core/rules": ["core rules hold"] } });
  return { repo, store };
}

async function architect(plan: Plan): Promise<string | null> {
  const record = (await readPlanState(plan.store))!;
  return runArchitect({ plan: plan.store, repo: plan.repo, branch: record.branch, planDocument: "THE PLAN DOCUMENT", openGraph: "THE OPEN GRAPH", origin: null }, () => {});
}

const ends = async (plan: Plan) => (await readArchitectLog(plan.store)).filter((event) => event.kind === "end");

describe("runArchitect", () => {
  test("briefs the architect with the plan and its contracts on its tier's model; a turn without a result fails and keeps the earlier done turn", async () => {
    const plan = await plannedPlan();
    const earlierTurn = crypto.randomUUID();
    await appendArchitectEvent(plan.store, { kind: "turn", id: earlierTurn, origin: null });
    await appendArchitectEvent(plan.store, { kind: "end", id: earlierTurn, state: "done", ...DONE });
    const earlier = (await ends(plan)).at(-1);

    const error = await architect(plan);
    expect(error).toBe("the architect ended without architect_done");
    const turnEnds = await ends(plan);
    expect(turnEnds.at(-1)).toMatchObject({ state: "failed", error });
    expect(turnEnds.at(-2)).toEqual(earlier!);
    expect(await architectContracts(plan.store)).toEqual(DONE.specifications);

    const log = await readArchitectLog(plan.store);
    const turn = log.findLast((event): event is Turn => event.kind === "turn")!;
    const brief = readFileSync(join(architectDir(plan.store), turn.id, "brief.md"), "utf8");
    for (const part of ["THE PLAN DOCUMENT", "core rules hold"]) expect(brief).toContain(part);
    expect(brief).not.toContain("a.txt");
    expect(brief).not.toContain("## The reading lists of the waves not started");
    const architectOrder = ["## The map's index", "## The plan\n", "## The plan's contracts", "# Architecting the plan", "The code is in"].map((part) => brief.indexOf(part));
    expect(architectOrder.every((index, at) => index >= 0 && (at === 0 || index > architectOrder[at - 1]!))).toBe(true);

    const rpc = noted<{ type: string; provider?: string; modelId?: string; level?: string }>("rpc");
    const model = rpc.findLast((command) => command.type === "set_model")!;
    const settings = resolveSettings([await loadSettings(plan.repo)]);
    expect(settings.roles.architect).toBe("big");
    expect(`${model.provider}/${model.modelId}`).toBe(settings.models.big);
    expect(rpc.findLast((command) => command.type === "set_thinking_level")?.level).toBe("medium");
    expect(log.filter((event) => event.kind === "launch")).toMatchObject([{ id: turn.id, agent: { tier: "big", model: settings.models.big, thinking: "medium" } }]);
    expect(git(plan.repo, "worktree", "list")).not.toContain("architect-");
  });
});

describe("a refused architect_done", () => {
  const unwritten = { ...DONE, specifications: [{ specification: "specification-1", provides: [], consumes: ["absent"] }] };

  test("for an incomplete decision or an unknown contract is followed by a corrected call, which is recorded", async () => {
    const plan = await plannedPlan();
    const incomplete = { ...DONE, decisions: [{ decision: "d", reason: "" }] };
    process.env.FAKE_ARCHITECT = JSON.stringify({ contracts: [API_CONTRACT], done: [incomplete, unwritten, DONE] });

    expect(await architect(plan)).toBeNull();
    expect((await ends(plan)).at(-1)).toMatchObject({ state: "done", ...DONE });
    const [forIncomplete, forUnwritten] = noted<string>("architect_refused");
    expect(forIncomplete).toContain("reason");
    expect(forUnwritten).toContain("has no contract absent");
  });

  test("without a commit message, or with one no commit may carry, is refused; the accepted one is in the plan record, over an earlier one", async () => {
    const plan = await plannedPlan();
    const commit = { title: "feat(api): serve the shapes", body: "Clients built shapes themselves. The server serves them now." };
    const bulleted = { ...commit, body: "- the server serves shapes" };
    process.env.FAKE_ARCHITECT = JSON.stringify({ contracts: [API_CONTRACT], done: [{ ...DONE, commit: null }, { ...DONE, commit: bulleted }, { ...DONE, commit }] });

    expect(await architect(plan)).toBeNull();
    expect(noted<string>("architect_refused")).toEqual([expect.stringContaining("commit"), expect.stringContaining("commit.body")]);
    const [record] = await (await openBrainstorm(plan.repo)).logs.plan.state();
    expect(record).toMatchObject({ commit_title: commit.title, commit_body: commit.body });
  });

  test("up to the limit fails the turn with the refusal", async () => {
    const plan = await plannedPlan();
    process.env.FAKE_ARCHITECT = JSON.stringify({ done: [unwritten, unwritten, unwritten] });

    expect(await architect(plan)).toContain("has no contract absent");
    expect((await ends(plan)).at(-1)).toMatchObject({ state: "failed" });
    expect(noted("architecting")).toHaveLength(1);
  });
});

describe("approval with the architect", () => {
  const specification = (title: string) => ({ plan_name: "p", title, today: [], requirements: [`REQ ${title}`], constraints: [] });

  /** A registered repository whose brainstorm holds a specification per title, each building on the one before (only the first wave starts), and the unapproved plan `p` that asks for the architect. */
  async function approvablePlan(titles: string[]) {
    mkdirSync(storeRoot(), { recursive: true });
    Object.assign(process.env, { MEMORY_STORE_ROOT: storeRoot() });
    const repo = makeRepo(true, "repo");
    await callAction("repos.add", {}, { cwd: repo });
    const brainstorm = await openBrainstorm(repo);
    for (const [index, title] of titles.entries()) {
      const from = index === 0 ? [] : [`specification-${index}`];
      await brainstorm.logs.specification.add({ ...specification(title), from }, "user");
    }
    const plan = await brainstorm.logs.plan.add({ plan_name: "p", approved: "no", architect: "yes" }, "user");
    const approve = () => callAction("brainstorm.call", { repo, record: "plan", op: "edit", id: plan.id, based_on_seq: plan.seq, data: { approved: "yes" } }, { origin: "view-session" });
    const waves = async () => (await listWaves({ repo })).map((wave) => wave.declaration);
    return { repo, brainstorm, store: `${basename(repo)}/p`, approve, waves };
  }

  test("briefs the architect with the goals of another open plan and the revision, and stores the link it sets to one under its plan and turn", async () => {
    const plan = await approvablePlan(["feat: a"]);
    const { logs } = plan.brainstorm;
    await logs.specification.add({ ...specification("feat: other"), plan_name: "q", from: [] }, "user");
    await logs.plan.add({ plan_name: "q", approved: "no" }, "user");
    const link = { op: "link", goal: "specification-1", to: "specification-2", reason: "needs its result" };
    const done = { decisions: DONE.decisions, specifications: [{ specification: "specification-1", provides: [], consumes: [] }] };
    process.env.FAKE_ARCHITECT = JSON.stringify({ contracts: [], changes: [link], done });

    await plan.approve();
    await until(async () => (await ends(plan)).length === 1);

    expect((await ends(plan))[0]).toMatchObject({ state: "done" });
    const turn = (await readArchitectLog(plan.store)).find((event): event is Turn => event.kind === "turn")!;
    const brief = readFileSync(join(architectDir(plan.store), turn.id, "brief.md"), "utf8");
    for (const part of ["## The graph of open plans", "specification-2: no wave · feat: other"]) expect(brief).toContain(part);
    expect(brief).toMatch(/revision \d+\.\d+/);

    const [planRecord] = (await logs.plan.since(0)).filter((action) => action.data?.plan_name === "p");
    const written = (await logs.specification.since(0)).at(-1)!;
    expect([written.id, written.by, written.reason]).toEqual(["specification-1", "architect", `needs its result (plan ${planRecord!.id}, run ${turn.id})`]);
  });

  test("declares no wave before the architect wrote its contracts and recorded its done turn, then each wave with its specification's contracts", async () => {
    const plan = await approvablePlan(["feat: a", "feat: b"]);
    process.env.FAKE_ARCHITECT = JSON.stringify({ contracts: [API_CONTRACT], done: DONE });
    await plan.approve();
    expect(await plan.waves()).toEqual([]);

    await until(async () => (await plan.waves()).length === 2);
    const log = await readArchitectLog(plan.store);
    const turns = log.filter((event): event is Turn => event.kind === "turn");
    expect(turns).toHaveLength(1);
    expect(log.at(-1)).toMatchObject({ kind: "end", id: turns[0]!.id, state: "done", ...DONE });
    expect((await plan.waves()).map((wave) => [wave.specifications, wave.contracts])).toEqual([
      [["specification-1"], ["api"]],
      [["specification-2"], ["api"]],
    ]);
    expect(readStore(storeRoot(), plan.store).memories["run/contract/api/shape"]).toBeDefined();
  });

});
