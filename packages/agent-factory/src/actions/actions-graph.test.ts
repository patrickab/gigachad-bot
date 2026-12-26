/** `graph.goal` (`actions-graph.ts`) as an agent reads it through the `factory` tool, over a brainstorm and a plan store in the wave fixture's home. */
import { expect } from "bun:test";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { git } from "../base/base-test-kit.ts";
import { openBrainstorm } from "../plan/brainstorm.ts";
import { createPlanStore } from "../plan/plan-store.ts";
import { caseDir, commit, goalWave, useWaveFixture } from "../wave/wave-test-kit.ts";
import { callFactoryTool } from "./factory-tool.ts";

const test = useWaveFixture();

const WORDS = "Read /etc/factory/limits of task 12345678-aaaa-4000-8000-123456789012";

test("graph.goal gives an agent the specification and a contract word for word and names the contracts there are", async () => {
  process.env.MEMORY_STORE_ROOT = join(caseDir, "stores");
  const repo = join(caseDir, "repo");
  mkdirSync(repo);
  git(repo, "init", "--quiet", "-b", "main");
  commit(repo, "factory.yaml", "gates: []\n", "init");
  const { logs } = await openBrainstorm(repo);
  const { plan: store } = await createPlanStore(repo, "limits", repo, undefined);
  await logs.plan.add({ plan_name: "limits", approved: "yes", factory_plans: [store] }, "user");
  const goal = (await logs.specification.add({ plan_name: "limits", title: "feat: limits", requirements: [WORDS], after: [], repo: "" }, "user")).id;
  await goalWave(repo, "limits", "w1", [goal]);
  const contract = join(process.env.MEMORY_STORE_ROOT, store, "run/contract/wave-limits-w1.md");
  mkdirSync(dirname(contract), { recursive: true });
  writeFileSync(contract, `${WORDS}\n`);
  const read = async (params: Record<string, string>) => (await callFactoryTool({ action: "graph.goal", repo, goal, ...params }, "architect", { cwd: repo })).text;

  expect(await read({})).toContain(WORDS);
  expect(await read({ contract: "wave-limits-w1" })).toContain(WORDS);
  await expect(read({ contract: "api" })).rejects.toMatchObject({ code: "not_found", message: expect.stringContaining("wave-limits-w1") });
});
