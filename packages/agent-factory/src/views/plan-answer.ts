/**
 * The answer of `plans.get` (`planAnswer`), the plan as one document (`planMarkdown`, `planDocument`) and what the plan's views and report share of it: a plan's stage, its waves
 * and the specifications each wave serves, with their costs.
 * - Where a plan stands (`standing`) and what holds back one without a store come from `plan/plan-standing.ts` alone
 */
import { ANSWER_VERSIONS, type PlanAnswer, type PlanSpecification, type PlanStageFields, type PlanState, type SpecificationState, type Unknown, type WaveState, type WaveTaskState, type WorkNode } from "../answers.ts";
import { cost, sumKnown, unknownRuns } from "../agents/metrics.ts";
import { registeredRepos } from "../base/home.ts";
import { dollars, FactoryError, nonEmpty, short } from "../base/util.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { listWaves, planNameOf } from "../wave/wave-store.ts";
import { lookWave } from "../wave/wave-views.ts";
import { findBrainstorm, lookBrainstorm, type Brainstorm } from "../plan/brainstorm.ts";
import { planStandings, planStoreWaves, type PlanStanding } from "../plan/plan-standing.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { planRecordOf, planSpecifications, specificationMarkdown, wavesOfPlan } from "../plan/plan-store.ts";

/** A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`. */
export function standingText({ state, why }: Pick<WorkNode, "state" | "why">): string {
  return why === null ? state : `${state}: ${why}`;
}

/** The standing of every plan record of `brainstorm`, by record id. */
async function standingsOf(brainstorm: Brainstorm): Promise<Map<string, PlanStanding>> {
  const look = await lookBrainstorm(brainstorm);
  return planStandings(brainstorm, look, await planStoreWaves(look));
}

/** What holds back each approved plan named `planName` that has not started, in the registered repositories' brainstorms. */
async function unstartedPlans(planName: string): Promise<string[]> {
  const brainstorms = (await registeredRepos()).map(findBrainstorm).filter((brainstorm) => brainstorm !== null);
  const found = await Promise.all(brainstorms.map(async (brainstorm) => {
    const record = (await brainstorm.logs.plan.state()).find((item) => item.plan_name === planName && item.approved === "yes");
    if (record === undefined) return [];
    const standing = (await standingsOf(brainstorm)).get(record.id);
    if (standing === undefined || standing.isStarted) return [];
    return [`the approved plan ${planName} of ${brainstorm.store} has not started, ${standingText(standing)}`];
  }));
  return found.flat();
}

/** The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an approved one waits for. */
export async function planWaves(action: string, store: string): Promise<{ plan: PlanState; waves: WaveFile[] }> {
  const given = nonEmpty(store);
  const plan = given === undefined ? null : await readPlanState(given);
  if (plan === null) {
    const unstarted = given === undefined ? [] : await unstartedPlans(planNameOf(given));
    const reason = unstarted.length > 0 ? unstarted.join("; ") : "give the plan store <repo dir>/<plan name>";
    throw new FactoryError("not_found", `${action}: ${given ?? "(none)"} is no plan store; ${reason}`);
  }
  const waves = await wavesOfPlan(plan);
  return { plan, waves };
}

export function planStageFields({ stage, landed, landingFailure, minorsWaves }: PlanState): PlanStageFields {
  return { stage, landed, landingFailure, minorsWaves };
}

/** The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`. */
export function planStageText({ stage, landed, landingFailure }: PlanStageFields): string {
  if (stage === "landed" && landed !== null) return `landed ${short(landed.commit)} on ${landed.target}`;
  if (stage === "landing_failed" && landingFailure !== null) return `landing failed: ${landingFailure.reason}`;
  return "open";
}

/** The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none. */
export function servedSpecifications(served: string[] | undefined, specifications: readonly { id: string }[]): string[] {
  const known = new Set(specifications.map((specification) => specification.id));
  return (served ?? []).filter((id) => known.has(id));
}

/** A wave counts whole in every specification it serves, so their costs need not add up to the plan's total. */
export function specificationState(specification: PlanSpecification, waves: readonly { tag: string; cost: number | null; specifications: string[] }[]): SpecificationState {
  const serving = waves.filter((wave) => wave.specifications.includes(specification.id));
  return { cost: sumKnown(serving.map((wave) => wave.cost)), waves: serving.map((wave) => wave.tag) };
}

async function planStanding(plan: PlanState): Promise<PlanAnswer["standing"]> {
  const { brainstorm, record } = await planRecordOf(plan);
  const { state, why, after } = (await standingsOf(brainstorm)).get(record.id)!;
  return { state, why, after };
}

/** The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the waves' logs. */
export async function planAnswer(store: string): Promise<PlanAnswer> {
  const { plan, waves } = await planWaves("plans.get", store);
  const specifications = await planSpecifications(plan.plan);
  const openWaves = waves.length === 0 ? [] : await listWaves({ scope: "open" });
  const unknown: Unknown[] = [];
  const states = await Promise.all(
    waves.map(async ({ declaration, fold }): Promise<WaveState> => {
      const look = await lookWave(declaration.id, openWaves);
      const { view } = look;
      // A final wave's numbers are its kept record's.
      const runs = fold.kept?.runs ?? look.runs;
      unknown.push(...unknownRuns(runs));
      const declaredFiles = new Map(fold.tasks.map((task) => [task.key, task.files ?? []]));
      const tasks = view.tasks.map(({ key, title, state, merged }) => ({ key, title, state, commit: merged, files: declaredFiles.get(key) ?? [] }));
      return { id: declaration.id, tag: declaration.tag, title: declaration.title, stage: view.stage, specifications: servedSpecifications(fold.specifications, specifications), cost: cost(runs), tasks };
    }),
  );
  const specificationStates = specifications.map((specification) => ({ ...specification, ...specificationState(specification, states) }));
  return { version: ANSWER_VERSIONS["plans.get"], plan: plan.plan, ...planStageFields(plan), standing: await planStanding(plan), specifications: specificationStates, waves: states, unknown };
}

function waveMarkdown(wave: WaveState): string[] {
  const taskLine = (task: WaveTaskState) => {
    const files = task.files.length > 0 ? ` (${task.files.join(", ")})` : "";
    return `  - ${task.key}: ${task.state}${task.commit === null ? "" : ` ${short(task.commit)}`}, ${task.title}${files}`;
  };
  return [`- ${wave.tag}: ${wave.stage}, ${dollars(wave.cost)}`, ...wave.tasks.map(taskLine)];
}

/** The plan as one markdown document: per specification what was asked, then where it stands. */
export function planMarkdown(state: PlanAnswer): string {
  const specificationStateMarkdown = (specification: PlanSpecification & SpecificationState) => [
    specificationMarkdown(specification),
    "### State",
    `cost: ${dollars(specification.cost)}`,
    ...state.waves.filter((wave) => specification.waves.includes(wave.tag)).flatMap(waveMarkdown),
    "",
  ];
  const unserved = state.waves.filter((wave) => wave.specifications.length === 0);
  const unservedMarkdown = unserved.length === 0 ? [] : ["## Waves serving no specification", "", ...unserved.flatMap(waveMarkdown)];
  return [...state.specifications.flatMap(specificationStateMarkdown), ...unservedMarkdown].join("\n").trimEnd();
}

/** The document of the plan of the store `store`; null for a store without a plan record. */
export async function planDocument(store: string): Promise<string | null> {
  try {
    return planMarkdown(await planAnswer(store));
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return null;
    throw error;
  }
}
