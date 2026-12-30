/**
 * A batch of changes of the graph (`graph-apply.ts`), over real repositories, brainstorms and waves declared by real plan
 * starts, in the wave fixture's home. A plan name that gets a worktree is unique in this file.
 */
import { afterEach, beforeEach, expect, mock, spyOn } from "bun:test";
import { appendFileSync, readFileSync, writeFileSync } from "node:fs";
import { failure } from "../base/base-test-kit.ts";
import { callAction } from "../core.ts";
import { lookNotices } from "../notify/notice-look.ts";
import * as waveStore from "../wave/wave-store.ts";
import { appendWaveEvent, listWaves, wavePath } from "../wave/wave-store.ts";
import { waveContractName, writeWaveContract } from "../wave/contracts.ts";
import { addGoal, beforePlanRecordsLock, editGoal, spec, useWaveFixture } from "../wave/wave-test-kit.ts";
import { openBrainstorm } from "./brainstorm.ts";
import { applyGraph, type GraphAuthor, type GraphChange } from "./graph-apply.ts";
import { readGraph } from "./graph.ts";
import { startApprovedPlan } from "./plan-approval.ts";
import { storeOf } from "./plan-startable.ts";
import { registeredRepoOnMain } from "./plan-test-kit.ts";

const test = useWaveFixture();

const SESSION = "session-graph";
const SUPERVISOR: GraphAuthor = { role: "supervisor", session: SESSION };
const TEST_TIMEOUT_MS = 30_000;

// The waves are declared and looked at without their runners: each would start an orchestrator no test here looks at.
beforeEach(() => {
  spyOn(waveStore, "pokeWave").mockResolvedValue(true);
  spyOn(waveStore, "pokeWaveRunner").mockResolvedValue();
});
afterEach(() => mock.restore());

async function world() {
  const repo = await registeredRepoOnMain();
  const brainstorm = await openBrainstorm(repo);
  const { specification, plan } = brainstorm.logs;

  const goal = (planName: string, after: string[] = []) => addGoal(repo, planName, after);
  const draft = async (planName: string) => (await plan.add({ plan_name: planName, approved: "no" }, "user")).id;
  /** Approves the plan of the goals added so far and starts it: those without links start, the others are queued. */
  const started = async (planName: string) => {
    const { id } = await plan.add({ plan_name: planName, approved: "yes" }, "user");
    await startApprovedPlan(repo, planName, { origin: SESSION });
    return id;
  };
  const revision = async () => (await readGraph(brainstorm)).revision;
  const apply = async (changes: GraphChange[], author = SUPERVISOR, at?: string) => applyGraph(repo, { revision: at ?? (await revision()), changes }, author, {});
  /** The refusal of the batch, which left the records and the waves as they were. */
  const refusal = async (changes: GraphChange[], author = SUPERVISOR, at?: string) => {
    const state = async () => [await specification.state(), (await listWaves({ scope: "all" })).map(({ fold }) => [fold.id, fold.stage])];
    const before = await state();
    const { code, message } = await failure(apply(changes, author, at));
    expect(await state()).toEqual(before);
    return { code, message };
  };
  const wavesOf = async (goalId: string) => (await listWaves({ scope: "all" })).map(({ fold }) => fold).filter((fold) => fold.specifications?.includes(goalId));
  const linesOf = async (goalId: string) => (await specification.get(goalId))!.after;
  return { repo, brainstorm, specification, goal, draft, started, revision, apply, refusal, wavesOf, linesOf };
}

const link = (goal: string, to: string, reason = "needs it"): GraphChange => ({ op: "link", goal, to, reason });
const unlink = (goal: string, to: string, reason = "no longer needs it"): GraphChange => ({ op: "unlink", goal, to, reason });
const move = (goal: string, plan: string, reason = "belongs there"): GraphChange => ({ op: "move", goal, plan, reason });

test("links and a move land in one append, and the queued goal ends with one wave in the new plan, without a cancel or its notice", async () => {
  const { repo, specification, goal, started, revision, apply, wavesOf, linesOf } = await world();
  const root = await goal("batch-from");
  const queued = await goal("batch-from", [root]);
  const from = await started("batch-from");
  const other = await goal("batch-to");
  const to = await started("batch-to");
  const [oldWave] = await wavesOf(queued);
  expect(oldWave!.stage).toBe("queued");
  const [at, lastSeq] = [await revision(), await specification.lastSeq()];

  const applied = await apply([move(queued, to, "built there"), link(queued, other, "uses its API"), unlink(queued, root)], SUPERVISOR, at);
  const linked = await apply([link(root, other, "a late need"), link(queued, other, "a better reason")], SUPERVISOR, applied.revision);

  const writes = await specification.since(lastSeq);
  expect(writes.map(({ id, by, reason }) => [id, by, reason])).toEqual([
    [queued, "supervisor", `built there; uses its API; no longer needs it (session ${SESSION})`],
    [root, "supervisor", `a late need (session ${SESSION})`],
    [queued, "supervisor", `a better reason (session ${SESSION})`],
  ]);
  expect(new Set(writes.slice(1).map((write) => write.at)).size).toBe(1);
  expect(await linesOf(queued)).toEqual([`${other}: a better reason`]);
  expect((await specification.get(queued))!.sessions).toEqual([SESSION]);
  const waves = await wavesOf(queued);
  expect(waves.map(({ tag, stage }) => [tag, stage])).toEqual([[`batch-to/${queued}`, "queued"]]);
  expect(applied).toMatchObject({ plans: [from, to], notes: [], goals: [{ id: queued, wave: { id: waves[0]!.id }, links: [{ to: other, reason: "uses its API" }] }] });
  expect([linked.plans.toSorted(), linked.notes]).toEqual([[from, to].toSorted(), [expect.stringMatching(/batch-from .*batch-to/)]]);
  expect((await listWaves({ scope: "all" })).filter(({ fold }) => fold.stage === "cancelled")).toEqual([]);
  const skip = { tasks: new Set<string>(), waves: new Set<string>(), peers: new Set<string>(), scouts: new Set<string>() };
  const { notices } = await lookNotices({ origin: SESSION, repo, lastTurnAt: null, hasTree: false, skip }, () => []);
  expect(notices.map((notice) => JSON.stringify(notice)).filter((notice) => notice.includes("cancel"))).toEqual([]);
}, TEST_TIMEOUT_MS);

test("the action takes each op's own field and a calling session, which the log line names", async () => {
  const { repo, specification, goal, draft, revision, linesOf } = await world();
  await draft("one");
  const [dependent, upstream] = [await goal("one"), await goal("one")];
  const at = await revision();
  const call = (change: { op: string; to?: string; plan?: string }, origin?: string) => callAction("graph.apply", { revision: at, changes: [{ goal: dependent, reason: "needs it", ...change }] }, { cwd: repo, origin });

  for (const misplaced of [{ op: "link", to: upstream, plan: "specification-1" }, { op: "move" }]) {
    expect(await failure(call(misplaced, SESSION))).toMatchObject({ code: "invalid" });
  }
  expect(await failure(call({ op: "link", to: upstream }))).toMatchObject({ code: "invalid" });
  expect(await linesOf(dependent)).toEqual([]);

  await call({ op: "link", to: upstream }, SESSION);
  expect(await linesOf(dependent)).toEqual([`${upstream}: needs it`]);
  expect((await specification.since(0)).at(-1)!.reason).toBe(`needs it (session ${SESSION})`);
}, TEST_TIMEOUT_MS);

test("moving a goal with contracts answers a note naming them, moving one without answers none", async () => {
  const { repo, goal, started, apply, wavesOf } = await world();
  const upstream = await goal("contracts-to");
  const to = await started("contracts-to");
  // Linked into the plan they move to, the goals are queued and their move makes no plan wait.
  await goal("contracts-from");
  const [withContracts, bare] = [await goal("contracts-from", [upstream]), await goal("contracts-from", [upstream])];
  await started("contracts-from");
  const [wave] = await wavesOf(withContracts);
  const names = ["api", waveContractName(wave!.tag)];
  for (const name of names) {
    await writeWaveContract(wave!.id, storeOf(repo, "contracts-from"), name, { op: "add", path: "fact", text: "agreed", reason: "agreed" });
  }

  expect((await apply([move(bare, to)])).notes).toEqual([]);
  const { notes } = await apply([move(withContracts, to)]);

  expect(notes).toHaveLength(1);
  for (const name of [withContracts, "contracts-from", ...names]) expect(notes[0]).toContain(name);
}, TEST_TIMEOUT_MS);

test("the first link from a plan to another plan answers a note naming both, a link inside a plan and a further one none", async () => {
  const { goal, draft, apply } = await world();
  await draft("waiting");
  await draft("awaited");
  const [first, second] = [await goal("waiting"), await goal("waiting")];
  const [upstream, further] = [await goal("awaited"), await goal("awaited")];

  expect((await apply([link(first, second)])).notes).toEqual([]);
  const { notes } = await apply([link(first, upstream)]);
  expect((await apply([link(second, further)])).notes).toEqual([]);

  expect(notes).toHaveLength(1);
  for (const name of ["waiting", "awaited", upstream]) expect(notes[0]).toContain(name);
}, TEST_TIMEOUT_MS);

test("moving a goal away from a goal it links to answers a note naming both plans and the linked goal", async () => {
  const { goal, draft, apply } = await world();
  await draft("moved-from");
  const target = await draft("moved-to");
  const [dependent, needed] = [await goal("moved-from"), await goal("moved-from")];
  await apply([link(dependent, needed)]);

  const { notes } = await apply([move(dependent, target)]);

  expect(notes).toHaveLength(1);
  for (const name of ["moved-to", "moved-from", needed]) expect(notes[0]).toContain(name);
}, TEST_TIMEOUT_MS);

test("one faulty change refuses the batch whole, every fault named, also that of a wave with tasks", async () => {
  const { goal, started, refusal, wavesOf } = await world();
  const root = await goal("faults-from");
  const [queued, busy] = [await goal("faults-from", [root]), await goal("faults-from", [root])];
  await started("faults-from");
  await goal("faults-to");
  const to = await started("faults-to");
  await appendWaveEvent((await wavesOf(busy))[0]!.id, { kind: "tasks", tasks: [spec("a")] });

  const refused = await refusal([move(queued, to), move(busy, to), move(root, to), link(queued, "specification-99")]);

  expect(refused.code).toBe("refused");
  for (const fault of ["specification-99 names no live specification", `${root} has started`, "holds tasks", "faults-from would be left without a goal"]) {
    expect(refused.message).toContain(fault);
  }
  expect(await refusal([])).toMatchObject({ code: "invalid" });
  expect(await refusal([move(queued, to)], SUPERVISOR, "999.999")).toMatchObject({ code: "invalid" });
}, TEST_TIMEOUT_MS);

test("a touched record written after the revision is stale; another one is not, and is named in the notes", async () => {
  const { repo, brainstorm, goal, draft, revision, apply, refusal } = await world();
  const [source, target] = [await draft("one"), await draft("two")];
  const [changed, upstream, untouched] = [await goal("one"), await goal("two"), await goal("two")];

  const beforeGoals = await revision();
  await editGoal(repo, upstream, { after: [untouched] });
  const staleUpstream = await refusal([link(changed, upstream)], SUPERVISOR, beforeGoals);
  expect(staleUpstream).toMatchObject({ code: "refused", message: expect.stringMatching(new RegExp(`^stale: .*${upstream}.*after`)) });

  const { plan } = brainstorm.logs;
  const beforePlan = await revision();
  await plan.edit(source, { priority: 5 }, "user", (await plan.get(source))!.seq);
  expect((await refusal([move(changed, target)], SUPERVISOR, beforePlan)).message).toMatch(new RegExp(`^stale: .*${source}`));

  const { notes } = await apply([link(changed, untouched)], SUPERVISOR, beforePlan);
  expect(notes).toEqual([expect.stringMatching(/plan one .*plan two/), expect.stringContaining(source)]);
  expect(notes[1]).not.toContain(changed);
}, TEST_TIMEOUT_MS);

test("of two architects' batches built on one revision that touch the same goal, the second is refused as stale", async () => {
  const { goal, draft, revision, apply, refusal, linesOf } = await world();
  const [one, two] = [await draft("one"), await draft("two")];
  const [ofOne, ofTwo] = [await goal("one"), await goal("two")];
  await draft("shared");
  const shared = await goal("shared");
  const at = await revision();

  await apply([link(shared, ofOne)], { role: "architect", plan: one, run: "r1" }, at);
  const second = await refusal([link(shared, ofTwo)], { role: "architect", plan: two, run: "r2" }, at);

  expect(second).toMatchObject({ code: "refused", message: expect.stringMatching(new RegExp(`^stale: .*${shared}`)) });
  expect(await linesOf(shared)).toEqual([`${ofOne}: needs it`]);
}, TEST_TIMEOUT_MS);

test("goals or plans that would wait for each other are refused, a link turned around in one batch is not", async () => {
  const { goal, draft, refusal, apply, linesOf } = await world();
  await draft("one");
  await draft("two");
  const first = await goal("one");
  const [second, elsewhere] = [await goal("one", [first]), await goal("two", [first])];

  expect(await refusal([link(first, second)])).toMatchObject({ code: "refused" });
  expect(await refusal([link(second, elsewhere)])).toMatchObject({ code: "refused" });
  await apply([link(first, second), unlink(second, first)]);
  expect([await linesOf(first), await linesOf(second)]).toEqual([[`${second}: needs it`], []]);
}, TEST_TIMEOUT_MS);

test("moves that would withdraw or grant an approval, empty an approved plan or enter a closed one are refused", async () => {
  const { brainstorm, goal, draft, started, refusal, wavesOf } = await world();
  const root = await goal("moves-root");
  await started("moves-root");
  const only = await goal("moves-only", [root]);
  await started("moves-only");
  const [target, unapproved, parked] = [await goal("moves-to").then(() => started("moves-to")), await draft("drafted"), await draft("parked")];
  const drafted = await goal("drafted");
  const { plan } = brainstorm.logs;
  await plan.edit(parked, { parked: "yes" }, "user", (await plan.get(parked))!.seq);

  expect((await refusal([move(only, target)])).message).toContain("moves-only would be left without a goal");
  expect((await refusal([move(only, unapproved)])).message).toContain("between an approved and an unapproved plan");
  expect((await refusal([move(drafted, target)])).message).toContain("between an approved and an unapproved plan");
  expect((await refusal([move(drafted, parked)])).message).toContain("is not open");
  expect((await refusal([move(root, target)])).message).toContain("has started");
  expect(await wavesOf(only)).toHaveLength(1);
}, TEST_TIMEOUT_MS);

test("a wave that starts while the batch waits for the lock keeps its goal where it is", async () => {
  const { goal, started, apply, wavesOf, specification } = await world();
  const root = await goal("race-from");
  const queued = await goal("race-from", [root]);
  await started("race-from");
  await goal("race-to");
  const to = await started("race-to");
  const [wave] = await wavesOf(queued);
  let hasStarted = false;
  const asked = beforePlanRecordsLock(async () => {
    if (hasStarted) return;
    hasStarted = true;
    await appendWaveEvent(wave!.id, { kind: "start", base: wave!.base });
  });

  const refused = await failure(apply([move(queued, to)])).finally(asked.restore);

  expect(refused.message).toContain(`${queued} has started`);
  expect((await specification.get(queued))!.plan_name).toBe("race-from");
  expect((await wavesOf(queued)).map((fold) => fold.id)).toEqual([wave!.id]);
}, TEST_TIMEOUT_MS);

test("a graph that does not read after the write fails the call saying that the batch stands", async () => {
  const { goal, started, apply, wavesOf, specification } = await world();
  const root = await goal("unread-from");
  const queued = await goal("unread-from", [root]);
  await started("unread-from");
  await goal("unread-to");
  const to = await started("unread-to");
  const path = wavePath((await wavesOf(root))[0]!.id);
  const readableLog = readFileSync(path, "utf8");
  // The batch takes the lock first; the starts after its write ask for it next.
  let askCount = 0;
  const asked = beforePlanRecordsLock(async () => {
    askCount += 1;
    if (askCount === 2) appendFileSync(path, "no action\n");
  });

  const { code, message } = await failure(apply([move(queued, to)])).finally(() => {
    asked.restore();
    // The fixture's cleanup reads every wave.
    writeFileSync(path, readableLog);
  });

  expect(code).toBe("failed");
  expect(message).toContain(`the batch was written (${queued})`);
  expect((await specification.get(queued))!.plan_name).toBe("unread-to");
}, TEST_TIMEOUT_MS);

test("each author changes what the contract's table gives it, and signs its writes", async () => {
  const { goal, draft, started, apply, refusal, wavesOf, specification } = await world();
  const running = await goal("rights");
  const queued = await goal("rights", [running]);
  const approved = await started("rights");
  const [own, other] = [await draft("own"), await draft("other")];
  const [ownGoal, otherGoal] = [await goal("own"), await goal("other")];
  const [wave] = await wavesOf(running);

  const architect: GraphAuthor = { role: "architect", plan: own, run: "r1" };
  const architectOfStarted: GraphAuthor = { role: "architect", plan: approved, run: "r2" };
  const orchestrator: GraphAuthor = { role: "orchestrator", wave: wave!.id };
  const refusedChanges: [GraphAuthor, GraphChange, string][] = [
    [architect, link(running, ownGoal), "of another plan has started"],
    [architect, move(ownGoal, other), "an architect moves no goal"],
    [architect, move(otherGoal, own), "an architect moves no goal"],
    [orchestrator, link(queued, otherGoal), "no goal of the orchestrator's wave"],
    [orchestrator, move(queued, approved), "an orchestrator moves no goal"],
  ];
  for (const [author, change, fault] of refusedChanges) {
    expect(await refusal([change], author)).toMatchObject({ code: "refused", message: expect.stringContaining(fault) });
  }

  const allowedChanges: [GraphAuthor, GraphChange, string][] = [
    [architect, link(ownGoal, otherGoal), `(plan ${own}, run r1)`],
    [architect, unlink(ownGoal, otherGoal), `(plan ${own}, run r1)`],
    [architect, link(otherGoal, ownGoal), `(plan ${own}, run r1)`],
    [architect, unlink(otherGoal, ownGoal), `(plan ${own}, run r1)`],
    [architectOfStarted, link(running, ownGoal), `(plan ${approved}, run r2)`],
    [architectOfStarted, unlink(running, ownGoal), `(plan ${approved}, run r2)`],
    [orchestrator, link(running, otherGoal), `(wave ${wave!.id})`],
    [SUPERVISOR, unlink(running, otherGoal), `(session ${SESSION})`],
  ];
  for (const [author, change, signature] of allowedChanges) {
    await apply([change], author);
    const [written] = (await specification.since(0)).slice(-1);
    expect([written!.id, written!.by, written!.reason]).toEqual([change.goal, author.role, `${change.reason} ${signature}`]);
  }
}, TEST_TIMEOUT_MS);
