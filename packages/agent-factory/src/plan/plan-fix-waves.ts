/**
 * The fix waves `<plan name>/fix-<n>` of a plan, and the one that resolves a conflict of its central branch with its target.
 * - `declareConflictWave` is the one way for that conflict, met by a sync (`sync-facts.ts`) or by the landing
 *   (`plan-landing.ts`). The central branch stays without markers, since the plan's other waves sync from it; the wave's
 *   merge brings the target's commit in as merged (contract wave-sync-seams, Plans)
 * - What a fix wave was declared for is told by its record (`planConflictOf`, `plan-store.ts`), never by its tag
 * - Every fix wave reports to the plan's supervisor (`fixWaveOrigin`), whichever session's call or wave led to it
 * - Declared by the running code, not through `startInRelease`: `waves.start` takes no conflict. Its runner is the
 *   current release's all the same
 */
import { join } from "node:path";
import { factoryHome } from "../base/home.ts";
import { withLock } from "../base/lock.ts";
import type { PlanState } from "../answers.ts";
import type { SyncConflict } from "../central-worktree/central.ts";
import type { RunnerEnv } from "../task/launch.ts";
import { declareWave } from "../wave/wave-declare.ts";
import { planConflict } from "../wave/wave-fixes.ts";
import type { WaveFile } from "../wave/wave-record.ts";
import { planNameOf } from "../wave/wave-store.ts";
import { waveSupervisorLookup } from "./plan-supervisors.ts";
import { isConflictWaveOpen, isPlanWorkCancelled, planCentral, planConflictOf, primaryRepo, WAVE_PLAN_STEPS, wavesOfPlan } from "./plan-store.ts";

export type FixWave = { id: string; tag: string };

/** The fix waves among `waves`, whatever they were declared for. */
export function fixWavesOf(plan: PlanState, waves: readonly WaveFile[]): WaveFile[] {
  return waves.filter((wave) => wave.declaration.tag.startsWith(fixTagPrefix(plan)));
}

const fixTagPrefix = (plan: PlanState): string => `${planNameOf(plan.plan)}/fix-`;

/** Runs `declare` with the plan's waves and the tag of its next fix wave; one declaration at a time, across processes. */
export function withNextFixTag<Declared>(plan: PlanState, declare: (tag: string, waves: WaveFile[]) => Promise<Declared>): Promise<Declared> {
  const lock = join(factoryHome(), "locks", `plan-fix-${plan.plan.replaceAll("/", "-")}`);
  return withLock(lock, `a fix wave of plan ${plan.plan} is being declared`, Infinity, async () => {
    const waves = await wavesOfPlan(plan);
    return declare(`${fixTagPrefix(plan)}${fixWavesOf(plan, waves).length + 1}`, waves);
  });
}

/** The session a new fix wave of the plan reports to: the plan's supervisor, `caller` only when its record names none. */
export async function fixWaveOrigin(plan: PlanState, caller: string | undefined): Promise<string | undefined> {
  return (await waveSupervisorLookup()({ plan: plan.plan, origin: caller ?? null })) ?? undefined;
}

/**
 * The open fix wave of the plan's conflicts with its target, declared for `conflict` when there is none. One conflict is
 * worked on at a time: the sync after its wave merged meets the next.
 * - Null when nothing is to be declared: the fix wave of this commit ended (e.g. cancelled), the two do not conflict any
 *   more, or no other wave of the plan is left that was not cancelled
 * - Throws `ProtectedConflictError` when a conflicting file is protected
 */
export async function declareConflictWave(plan: PlanState, conflict: SyncConflict, { env, origin }: { env: RunnerEnv; origin: string | undefined }): Promise<FixWave | null> {
  return withNextFixTag(plan, async (tag, waves) => {
    const open = waves.find(isConflictWaveOpen);
    if (open !== undefined) return { id: open.declaration.id, tag: open.declaration.tag };
    const hadFixWave = waves.some(({ fold }) => planConflictOf(fold)?.onto === conflict.commit);
    if (isPlanWorkCancelled(waves) || hadFixWave) return null;
    const found = await planConflict(planCentral(plan), conflict);
    if (found === null) return null;

    const { branch, target } = plan;
    const title = `fix: resolve the conflict of ${target} merged into ${branch}`;
    const params = {
      repo: await primaryRepo(plan.repo),
      tag,
      title,
      request: `Fix of the conflict of plan ${plan.plan} with its target ${target}: approve once it is resolved; reject only for a critical or high finding.`,
      plan: plan.plan,
      tasks: [{ key: "fix", title, request: found.request }],
      conflict: found.conflict,
    };
    const { wave } = await declareWave(params, { cwd: undefined, env, origin: await fixWaveOrigin(plan, origin) }, WAVE_PLAN_STEPS);
    return { id: wave.id, tag };
  });
}
