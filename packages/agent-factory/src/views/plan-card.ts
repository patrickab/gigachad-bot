/**
 * The plan's landing card for the supervisor (`planCard`): landing commit, the plan's cost and time, and for the waves
 * this landing covers first only the counts of deviations, distinct decisions and open points, the new owner-notes
 * entries with the file's path, and `plans.report` where the details are (`stats/plan-report.ts`).
 * - A plan lands more than once: nothing of the waves an earlier landing covered appears again, so a later landing's
 *   notice stays short; the landing hands down which waves it covers (`LandingScope`)
 * - `landPlanStore` is the one place that binds this card and the plan's report to a landing (`finishPlan`), for
 *   `plans.finish` and the wave runner alike: both lie above plan
 */
import { card, type FactoryCard } from "../base/card.ts";
import { git } from "../base/git.ts";
import { runCommand } from "../base/run.ts";
import { FactoryError, short, toCents } from "../base/util.ts";
import { cost } from "../agents/metrics.ts";
import { listWaves, planNameOf } from "../wave/wave-store.ts";
import { finishPlan, type LandingScope, type LandPlanStore } from "../plan/plan-landing.ts";
import { ownerNotesPath } from "../plan/owner-notes.ts";
import { planPoints } from "../plan/plan-points.ts";
import { readPlanState } from "../plan/plan-state.ts";
import { planView } from "../plan/plan-views.ts";
import { orchestratorClosing, waveDecisions, waveReport, writePlanReport } from "../stats/plan-report.ts";

/** Lands one store of a plan (`finishPlan`), with the plan's report and landing card. */
export const landPlanStore: LandPlanStore = (plan, { origin, env }) => finishPlan(plan, { origin, env, writePlanReport, planCard });

/** The plan's landing card for the supervisor; no wave tag or id. */
export async function planCard(store: string, scope: LandingScope): Promise<FactoryCard> {
  const plan = await readPlanState(store);
  if (plan === null) throw new FactoryError("not_found", `${store} has no plan`);
  const { landed } = plan;
  if (landed === null) throw new FactoryError("refused", `plan ${store} has not landed`);
  const waves = await listWaves({ plan: store });
  const reports = await Promise.all(waves.map((wave) => waveReport(wave, waves)));
  const windows = reports.map((wave) => wave.window);
  const began = windows.flatMap((window) => (window.began === null ? [] : [window.began])).sort()[0];
  const ended = windows.flatMap((window) => (window.ended === null ? [] : [window.ended])).sort().at(-1);
  const planRuns = (await planView(store))?.agents ?? [];
  const runs = [...reports.flatMap((wave) => wave.runs), ...planRuns];

  const covered = waves.filter((wave) => scope.waves.includes(wave.declaration.id));
  const deviations = covered.flatMap((wave) => orchestratorClosing(wave).deviations);
  const decisions = new Set((await Promise.all(covered.map((wave) => waveDecisions(store, wave)))).flat());
  const openPoints = (await planPoints(store)).filter((point) => point.state === "open" && scope.waves.includes(point.waveId));
  const subject = await git(runCommand, plan.repo, ["log", "-1", "--format=%s", landed.commit]);
  const planName = planNameOf(store);
  return card("plan", "quiet", `plan ${planName} landed`, {
    tag: planName,
    cost: toCents(cost(runs)),
    landing: { sha: short(landed.commit), subject, target: landed.target },
    time: began === undefined || ended === undefined ? undefined : Date.parse(ended) - Date.parse(began),
    rows: [
      { label: "deviations", text: `${deviations.length}` },
      { label: "decisions", text: `${decisions.size}` },
      { label: "open points", text: `${openPoints.length}` },
      { label: "owner notes", text: `${scope.ownerNotes} new in ${ownerNotesPath(store)}` },
      { label: "details", text: `plans.report ${store}` },
    ],
  });
}
