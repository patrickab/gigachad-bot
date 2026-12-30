/** A plan's own agents as clients see them (`plan-views.ts`), over the fixture of `core-test-kit.ts`. */
import { describe, expect } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { appendArchitectEvent, architectDir } from "./architect.ts";
import { callAction } from "../core.ts";
import { caseSerial, caseTests } from "../base/base-test-kit.ts";
import { planView } from "./plan-views.ts";
import { makeRepo, useCoreFixture, type Listing } from "../task/core-test-kit.ts";
import { sessionTree } from "../views/view-fixtures.ts";
import { seedAgentRecord } from "../wave/wave-test-kit.ts";

useCoreFixture();

const test = caseTests();

test("a turn's view holds its proposals and goal conflicts, empty lists where its stored end lacks them", async () => {
  const store = `team/plan-${caseSerial()}`;
  const [olderTurn, turn] = [crypto.randomUUID(), crypto.randomUUID()];
  const conflict = { goals: ["specification-1", "specification-2"], conflict: "both own the parser" };
  await appendArchitectEvent(store, { kind: "turn", id: olderTurn, origin: null });
  await appendArchitectEvent(store, { kind: "end", id: olderTurn, state: "done", decisions: [], specifications: [] });
  await appendArchitectEvent(store, { kind: "turn", id: turn, origin: null });
  await appendArchitectEvent(store, { kind: "end", id: turn, state: "done", decisions: [], specifications: [], proposals: ["split it"], goal_conflicts: [conflict] });

  expect((await planView(store))!.architect!.turns).toMatchObject([
    { id: olderTurn, proposals: [], goalConflicts: [] },
    { id: turn, proposals: ["split it"], goalConflicts: [conflict] },
  ]);
});

describe("waves", () => {
  test("waves.list {origin}: a plan's architect row before its first wave is declared, its usage from the turn session its agent record names", async () => {
    const repo = makeRepo();
    const store = `team/plan-${caseSerial()}`;
    const turn = crypto.randomUUID();
    await appendArchitectEvent(store, { kind: "turn", id: turn, origin: "session-p" });
    const session = { dir: join(architectDir(store), turn), id: crypto.randomUUID() };
    const answer = { type: "message", timestamp: new Date().toISOString(), message: { role: "assistant", content: [{ type: "text", text: "done" }], usage: { input: 1, output: 1, cost: { total: 0.75 } } } };
    mkdirSync(session.dir, { recursive: true });
    writeFileSync(join(session.dir, `0_${session.id}.jsonl`), `${JSON.stringify(answer)}\n`);
    await seedAgentRecord(`architect:${store}`, "architect", { kind: "plan", id: store }, session);
    await appendArchitectEvent(store, { kind: "end", id: turn, state: "done", decisions: [], specifications: [] });

    const listing = (await callAction("waves.list", { origin: "session-p" }, { cwd: repo })) as Listing;
    expect(listing.plans.map((plan) => plan.plan)).toEqual([store]);
    expect((await sessionTree("session-p")).plans.map((row) => [row.kind, row.rows.map((child) => child.kind)])).toEqual([["plan", ["architect"]]]);
    expect(listing.agents.rows.map((agent) => [agent.id, agent.usage?.cost, agent.sessionIds])).toEqual([[`architect:${store}`, 0.75, [session.id]]]);
  });

  test("a session gets the plans whose architect it gave a turn, and the architect's notice only when the latest turn is its own", async () => {
    const store = `team/plan-${caseSerial()}`;
    const [earlierTurn, latestTurn] = [crypto.randomUUID(), crypto.randomUUID()];
    for (const [turn, origin] of [[earlierTurn, "session-earlier"], [latestTurn, "session-latest"]]) {
      await appendArchitectEvent(store, { kind: "turn", id: turn, origin });
      await appendArchitectEvent(store, { kind: "end", id: turn, state: "done", decisions: [], specifications: [] });
    }

    const looked = async (origin: string) => {
      const { tree, notices } = await callAction("notices.pending", { origin, tree: true });
      return { plans: tree?.plans.map((plan) => plan.plan), notices: notices.map((notice) => notice.key) };
    };
    expect(await looked("session-earlier")).toEqual({ plans: [store], notices: [] });
    expect(await looked("session-latest")).toEqual({ plans: [store], notices: [`architect:${store}:${latestTurn}`] });
    expect(await looked("session-other")).toEqual({ plans: [], notices: [] });
  });
});
