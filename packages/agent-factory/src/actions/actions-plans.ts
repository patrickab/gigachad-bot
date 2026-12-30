/**
 * The plans namespace: `plans.start`, `plans.stop`, `plans.finish`, `plans.get`, `plans.report` and `points.close` over the plan's domain
 * (`plan-approval.ts`, `plan-landing.ts`, `plan-answer.ts`, `plan-report.ts`, `plan-points.ts`), and the notice of an
 * ended landing's push and hook.
 * - `plans.start` is how another release's process has an approved plan started here (`startApprovedPlan`, contract
 *   release-starts), and without `plan` how every due plan is (`startDuePlans`), also by the
 *   backend's sweep; without a view it is offered to no agent, nor is `plans.stop`, the owner's
 */
import { arr, bool, opt, type Static, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO } from "./action.ts";
import type { duePlansSchema } from "../answer-schemas.ts";
import { MODEL_ROLES, type ModelRole, type SpecificationState, type WaveStage, type WorkLink } from "../answers.ts";
import { lineNotice, notice } from "../views/cards.ts";
import { card, type CardRow } from "../base/card.ts";
import type { LandHookEnd } from "../task/land-hook.ts";
import type { MapReport } from "../agents/map-use.ts";
import type { Notice } from "../notify/notify.ts";
import { closePoints, type Point } from "../plan/plan-points.ts";
import { coldResumeText, planReport, toolFailureText } from "../stats/plan-report.ts";
import { requireBrainstorm } from "../plan/brainstorm.ts";
import { startApprovedPlan, stopPlan } from "../plan/plan-approval.ts";
import { startDuePlans } from "../plan/plan-due.ts";
import { PLAN_FIX_WAVES } from "../plan/plan-landing.ts";
import { planStageText } from "../detail-text.ts";
import { planAnswer, planMarkdown, standingText } from "../views/plan-answer.ts";
import { landPlanStore } from "../views/plan-card.ts";
import { dollars, FactoryError, nonEmpty, short } from "../base/util.ts";

const PLAN = str({ description: "The plan's store" });

/** An ended landing's push and `hooks.after_land` of a Pi session, told once: key `land-hook:<id>:ended`. */
function landHookNotice(hook: LandHookEnd): Notice {
  const landing = hook.plan === null ? `${hook.branch} at ${short(hook.commit)}` : `plan ${hook.plan}`;
  const failedPush = hook.pushError === null ? [] : [`push of ${hook.branch} in ${hook.repo} failed: ${hook.pushError}`];
  const ranCommands = hook.commands.length === 0 ? [] : [`hooks.after_land of ${landing} exited ${hook.exitCode}`];
  const title = [...failedPush, ...ranCommands].join("; ") || `${landing} pushed`;
  const isSuccess = hook.exitCode === 0 && hook.pushError === null;
  const tone = isSuccess ? "quiet" : "attention";
  const rows = [
    { label: "landed", text: `${hook.branch} at ${short(hook.commit)}` },
    { label: "log", text: hook.log },
  ];
  const key = `land-hook:${hook.id}:ended`;
  const build = () => card("action", tone, title, { text: hook.tail, rows });
  return isSuccess ? lineNotice(key, hook.origin, title, build) : { ...notice(key, hook.origin, title, build), needsAnswer: true };
}

function specificationRow(specification: { id: string; title: string } & SpecificationState, stages: Map<string, WaveStage> = new Map()) {
  const waves = specification.waves.map((tag) => (stages.has(tag) ? `${tag} (${stages.get(tag)})` : tag));
  return { label: specification.id, text: `${specification.title}: ${dollars(specification.cost)}${waves.length > 0 ? `, ${waves.join(", ")}` : ""}` };
}

function linkRow({ id, reason, fulfilled }: WorkLink): CardRow {
  return { label: `after ${id}`, text: `${fulfilled ? "landed" : "not landed"}${reason === null ? "" : `: ${reason}`}` };
}

function mapText(map: MapReport): string {
  const reads = map.orchestratorReadsBeforeFirstTask.map(({ wave, reads }) => `${wave} ${reads}`).join(", ") || "none";
  const writes = `${map.confirms} confirms, ${map.replacements} replacements, ${map.refusedWrites} refused`;
  return `${map.pagesDelivered} pages delivered (${map.pagesCurrent} current), ${map.pagesCited} cited, writes: ${writes}; orchestrator reads before its first task: ${reads}`;
}

/** Each role with a cache share over its agents' whole sessions, as a rounded percentage. */
function cacheText(cache: Record<ModelRole, number | null>): string {
  const shares = MODEL_ROLES.flatMap((role) => (cache[role] === null ? [] : [`${role} ${Math.round(cache[role] * 100)}%`]));
  return shares.length === 0 ? "none" : shares.join(", ");
}

function pointRow(point: Point): CardRow {
  const place = point.file === null ? "" : `${point.file}${point.line === null ? "" : `:${point.line}`}: `;
  const origin = point.task === null ? point.wave : `${point.wave}, task ${point.task}`;
  const left = point.why === null ? "" : ` · left: ${point.why}`;
  return { label: `${point.id} ${point.kind}`, text: `${place}${point.text} (${origin})${left}` };
}



export const PLANS = namespace({
  name: "plans",
  actions: {
    "plans.start": action({
      summary: "Start an approved plan of a brainstorm, or without `plan` every due one: its plan stores and a wave per specification that may start",
      help: [
        "- Runs by itself after each write of a plan or specification, an architect's end, a wave's and a plan's landing; safe to repeat",
        "- Answers {declared, updated, waiting}: the tags of the waves declared and of those whose goal changed, the ids of the specifications without a wave; all empty when the plan is not approved",
        "- Refused when the approved plan cannot start; brainstorm.call lists why",
        "- Without plan: starts each approved plan that has not started and completes each start that was cut off, as the plan's own session; wakes queued waves and finished plans whose links hold them back no more; tells the owner once which plans were refused their start",
        "- Without plan it answers {due: [{plan, declared, error}]}: the plan's name, the tags of the waves declared, why its start failed or null; one failed start keeps no other from starting",
      ].join("\n"),
      params: { repo: { ...REPO, description: "A path inside the brainstorm's repository. Default: the current directory" }, plan: opt(str({ description: "The plan's name (`plan_name`), not its store. Default: every due plan" })) },
      mutates: true,
      run: async (params, { cwd, env, origin }) => {
        const repo = await primaryOf(params.repo, cwd);
        if (params.plan !== undefined) return startApprovedPlan(repo, params.plan, { env, origin });
        return (await startDuePlans(repo, { env })) satisfies Static<typeof duePlansSchema>;
      },
    }),
    "plans.stop": action({
      summary: "Stop a plan that is being built: its open waves are cancelled and it is an unapproved plan again",
      help: [
        "- Merged waves and all branches stay; approving the plan again goes on from them, with new waves for its other goals",
        "- A plan that landed before and was reopened stays landed: only its open waves are cancelled",
        "- Answers {cancelled}: the tags of the waves cancelled",
        "- Refused: the plan has not started or has landed; busy: it is landing right now",
        "- Failed: stopped, but cleaning up after a wave failed; the error names what is left",
      ].join("\n"),
      params: { repo: { ...REPO, description: "A path inside the brainstorm's repository. Default: the current directory" }, plan: str({ description: "The plan's record id, `plan-<n>`" }) },
      mutates: true,
      run: async (params, { cwd, env }) => stopPlan(requireBrainstorm(await primaryOf(params.repo, cwd)), params.plan, env),
    }),
    "plans.finish": action({
      summary: "Land a finished plan's central branch on its target, after merging the target into it",
      help: [
        "- Call once the owner approved the merge",
        "- Brings the target into the central branch first (fast-forward or one merge commit), proves that tip green, then lands it on the target as one commit per merged wave with a goal below a merge commit (one commit alone without such a wave), so the branch's own commits do not show in the target's plain history: a moved target is merged in, nothing is rebased; autostash of a dirty checkout",
        "- The store and the central worktree stay",
        "- Answers {plan, branch, target, commit, alreadyLanded, push}; alreadyLanded: the target held the tip, nothing ran; push: what the push of the target to its upstream did (pushed, not pushed: no upstream, push refused: git's error line), null with push: false; a refused push also comes as a notice",
        "- Answers {plan, branch, target, commit, proof} while the proof of commit (the synced tip) runs: the plan lands by itself once it passes",
        "- Answers {plan, branch, target, commit, checkoutCollides} while uncommitted files of the target's checkout (the owner's) collide with the landing: nothing moved, the files are noted once per commit, the plan lands by itself once they are gone",
        "- A landing notes the plan's card on its last ended wave and starts the specifications that waited on it",
        "- Refused while links of the plan's goals in this repository hold the landing back, naming the waves: nothing is recorded, the plan lands by itself once the target holds them or the links are removed",
        "- Lands with the message in the plan record's `commit_title` and `commit_body`, unchanged: the architect hands it over, without an architect the supervisor writes it (brainstorm.call), at the latest when the plan's last wave ends",
        "- Refused while the record holds no message, before the target is merged in or anything is proven: nothing is recorded, the supervisor is told once, the plan lands by itself once the message is written",
        "- Refused while a wave of the plan is not merged or cancelled",
        "- Refused while a specification of the plan's repository has no merged wave serving it; records the landing as failed, naming them: merge a wave for each or remove it from the plan",
        "- A stop declares the plan's fix wave <plan name>/fix-<n> (one `fix:` task), records the landing as failed naming it and answers {plan, branch, target, commit, fixWave: {id, tag}}; the plan lands again once that wave is final. The stops:",
        "  - a conflict with the target: central stays, without conflict markers; the wave's task works on the merge with its markers, and its merge brings the target's commit in. A sync of an open plan declares this wave as soon as the target conflicts",
        "  - uncommitted changes of the central worktree that do not apply on the synced tip: kept under refs/factory/plans/<plan name>/worktree-<n>, the central worktree reset clean and synced, the central branch moves to them merged onto the synced tip with their markers",
        "  - a failed proof of the tip (none passes or runs) or a failed merge gate of the landing: central stays",
        "- A fix wave starts at once, without a gate proof of the commit it repairs",
        "- A merge of the first two stops that conflicts in a file factory.yaml protects fails the landing at once, naming the file, without a fix wave; central and the uncommitted changes stay",
        "- A conflict gets one fix wave per commit of the target, without a limit: once that wave ended (e.g. cancelled) without resolving it, the same conflict fails the landing, naming the files",
        `- Past ${PLAN_FIX_WAVES} fix waves for the other stops, or without a merged wave, such a stop fails: a failed proof is answered with its commit, gate and log, and gates.prove proves that commit again (a proof its environment failed runs again by itself); a failed merge gate or uncommitted changes in the central worktree fail the landing`,
      ].join("\n"),
      params: { plan: PLAN },
      mutates: true,
      repair: true,
      run: (params, { origin, env }) => {
        const plan = nonEmpty(params.plan);
        if (plan === undefined) throw new FactoryError("not_found", "plans.finish: (none) is no plan store; give the plan store <repo dir>/<plan name>");
        return landPlanStore(plan, { origin, env });
      },
      view: (finished) =>
        finished.fixWave !== undefined
          ? card("action", "quiet", `plan ${finished.plan} waits for its fix wave ${finished.fixWave.tag}`, {
              rows: [
                { label: "fix wave", text: `${finished.fixWave.tag} (${short(finished.fixWave.id)}): the plan lands again once it is final` },
                { label: "commit", text: `${finished.branch} at ${short(finished.commit)}` },
              ],
            })
          : finished.proof !== undefined
            ? card("action", "quiet", `plan ${finished.plan} waits for its proof`, {
                rows: [
                  { label: "proof", text: `lands by itself once proof ${short(finished.proof)} passes` },
                  { label: "commit", text: `${finished.branch} at ${short(finished.commit)}` },
                ],
              })
            : finished.checkoutCollides !== undefined
              ? card("action", "attention", `plan ${finished.plan} waits for uncommitted files of ${finished.target}'s checkout`, {
                  rows: [
                    { label: "files", text: finished.checkoutCollides.join(", ") },
                    { label: "commit", text: `${finished.branch} at ${short(finished.commit)}` },
                  ],
                })
              : card("action", "quiet", `finished plan ${finished.plan}`, {
                  rows: [
                    { label: "landed", text: `${finished.branch} on ${finished.target}` },
                    { label: "commit", text: finished.commit },
                  ],
                }),
    }),
    "plans.get": action({
      summary: "Read a plan by specification: its specifications with their state and its waves",
      help: [
        "- Answers {version, plan, stage, landed, landingFailure, minorsWaves, standing, specifications, waves, unknown}:",
        "  - version: the answer's shape version, raised on a break (absent counts as 1)",
        "  - stage: open, landed or landing_failed; landed {target, commit, at} | null: the last landing; landingFailure {reason, at} | null: the last failed landing, cleared by a landing; minorsWaves: ids of the minors waves the plan declared",
        "  - standing {state, why, after}: the whole plan over all its repositories, as brainstorm.get's work says it: state draft, waiting, ready, running, done (landed), cancelled or stuck; why: what it waits for or needs, else null; after {id, reason, fulfilled}[]: the plans its goals link to, fulfilled once that link no longer holds back the landing",
        "  - specifications: the brainstorm specifications of the plan for its repository in order, each as stored {id, title, repo, today, requirements, constraints, from} plus cost (its waves' known costs summed) and waves (tags naming it, oldest first); a wave serving several counts whole in each",
        "  - costs in dollars, unrounded, null when unknown; unknown: {kind, id, why}[] each agent whose usage is unknown",
        "  - waves: every wave of the plan once: {id, tag, title, stage, specifications, cost (its agents' runs, its orchestrator included; a final wave's from its kept record), tasks: {key, title, state, commit (of its last merge) | null, files (declared)}[]}",
        "- The text holds the stage, the standing with its links, one line per specification (id, title, cost, its waves with their stages) and the waves serving no specification; `full: true` adds the whole plan document: each specification as written with its waves' tasks",
        "- Not found for a plan without a store; an approved one that has not started: the error says why its start is refused",
      ].join("\n"),
      params: { plan: PLAN, full: opt(bool({ description: "true: the text adds every specification's whole document and its waves' tasks. Default: one line per specification" })) },
      mutates: false,
      run: (params) => planAnswer(params.plan),
      view: (state, params) => {
        const stages = new Map(state.waves.map((wave) => [wave.tag, wave.stage]));
        const unserved = state.waves.filter((wave) => wave.specifications.length === 0).map((wave) => ({ label: wave.tag, text: `${wave.stage}, ${dollars(wave.cost)}, serves no specification` }));
        const stageRow = { label: "stage", text: planStageText(state) };
        const standingRow = { label: "standing", text: standingText(state.standing) };
        const linkRows = state.standing.after.map(linkRow);
        const specificationRows = state.specifications.map((specification) => specificationRow(specification, stages));
        return card("action", "quiet", `plan ${state.plan}`, { rows: [stageRow, standingRow, ...linkRows, ...specificationRows, ...unserved], ...(params.full === true ? { text: planMarkdown(state) } : {}) });
      },
    }),
    "plans.report": action({
      summary: "Read-only numbers of a plan for the retro, by specification and per wave and task",
      help: [
        "- Read-only: writes nothing; `coldResumes` are as the plan's last wave merge or landing recorded them",
        "- Costs in dollars, unrounded, each over the agents' runs (a final wave's from its kept record); null when unknown",
        "- `plan`, `cost`: the plan's total, the runs of every wave, the architect and the plan's scouts counted once",
        "- `unknown {kind, id, why}[]`: each agent whose usage is unknown, left out of every cost",
        "- `stage` (open, landed, landing_failed), `landed {target, commit, at} | null` (the last landing), `landingFailure {reason, at} | null` (the last failed landing, cleared by a landing), `minorsWaves` (ids of the minors waves the plan declared)",
        "- `orchestrator {cost}`: the waves' orchestrators summed (already inside each wave's cost)",
        "- `architect {cost, launches}` (its turns), `scouts {cost}` (the plan's own scouts); launches are distinct (tier, model, thinking) in order of first use",
        "- `cache {coder, reviewer, orchestrator, scout, architect}`: per role the share of all input tokens of its agents' sessions read from the cache, 0..1; null without one",
        "- `coldResumes {role, count, extraCost}[]`: per role with any, requests sent after the prompt cache expired and their extra cost in dollars",
        "- `toolFailures {role, count, probes, failures {at, role, agent, tool, action, error}[]}[]`: per role with any, failed tool calls oldest first and the count of probes (a bash exit 1 printing nothing, an ls/cat or read of a missing path), which are no failures; the supervisor's are those of the sessions that declared the plan or its waves, while the waves ran",
        "- `specifications {id, title, cost, waves}[]`: per specification of the plan its waves and summed cost; a wave serving several counts whole in each",
        "- `waves[]`: id, tag, stage, orchestrator {output, cost, launches}, reviewer {launches}, scouts {id, concern, agent}[], cost, timeMs per stage, reviews, rejections with cited files, timeouts, flaky, specifications, findings count",
        "- `waves[].tasks[]`: key, state (pending before it started), cost, rounds, timeMs, timeouts, flaky, questions, agents (coder and reviewer launches)",
        "- `points {open, closed}`: the open points with kind, place, wave and task; the count of closed ones",
        "- `summary {title, items}[]`: the details the landing card only counts, sections with items only: each wave's last closing (deviations, owner changes, breaking changes, limits, follow-ups), migrations, each distinct decision, frictions, open points",
        "- `map {pagesDelivered, pagesCurrent, confirms, replacements, refusedWrites, pagesCited, orchestratorReadsBeforeFirstTask {wave, reads}[]}`: the plan's use of the repository map, absent without any: delivered pages with an overview and how many were current, map_write outcomes, directories delivered or read that a wave decision names as `<directory>/`, per wave with an orchestrator its `read` calls before its first waves.add (its brief left out)",
        "- `machine {from, to, machines, taskTimes} | null`: what the plan cost each machine from its first wave's start to its landing or now, and where its tasks' time went, as `insights` answers `machine` and `taskTimes`; null without recorded machine facts",
      ].join("\n"),
      params: { plan: str({ description: "The plan's store, as plans.get names it" }) },
      mutates: false,
      run: (params) => planReport(params.plan),
      view: (report) =>
        card("action", "quiet", `report of plan ${report.plan}: ${dollars(report.cost)}`, {
          rows: [
            { label: "stage", text: planStageText(report) },
            { label: "orchestrator", text: dollars(report.orchestrator.cost) },
            { label: "plan scouts", text: dollars(report.scouts.cost) },
            { label: "cache", text: cacheText(report.cache) },
            { label: "cold resumes", text: coldResumeText(report.coldResumes) },
            { label: "tool failures", text: toolFailureText(report.toolFailures) },
            ...(report.map === undefined ? [] : [{ label: "map", text: mapText(report.map) }]),
            ...report.specifications.map((specification) => specificationRow(specification)),
            ...report.waves.filter((wave) => wave.specifications.length === 0).map((wave) => ({ label: wave.tag, text: `${dollars(wave.cost)}, ${wave.tasks.length} tasks` })),
            ...report.points.open.map(pointRow),
            ...(report.points.closed === 0 ? [] : [{ label: "closed points", text: String(report.points.closed) }]),
          ],
        }),
    }),
    "points.close": action({
      summary: "Close or drop points of a plan's open-points list",
      help: [
        "- A point: something a reviewer or coder noted in a merged wave that no round acted on: a medium finding, a handover, a risk or a contract change request. The factory appends a wave's points to its plan's list when the wave merges",
        "- `ids`: whole point ids, 8 hex chars computed from the point's content, as `plans.report` lists them",
        "- Default: the points are marked closed (handled) and stay on the list; `drop: true` removes them for good (never valid, or of no interest): a dropped point never comes back",
        "- Answers `{store, changed: Point[] (the points as they were before), dropped, open: the list's open count after}`",
        "- Refused (`not_found`) when an id is not on the list (dropped ones count as absent); nothing is written then",
      ].join("\n"),
      params: {
        plan: str({ description: "The plan whose list holds the points" }),
        ids: arr(str(), { description: "Whole point ids (8 hex chars)" }),
        drop: opt(bool({ description: "true: remove the points for good. Default: mark them closed" })),
      },
      mutates: true,
      run: (params) => closePoints(params.plan, params.ids, params.drop === true),
      view: (result) =>
        card("action", "quiet", `points ${result.dropped ? "dropped" : "closed"}: ${result.changed.length}`, {
          rows: [...result.changed.map(pointRow), { label: "open points", text: String(result.open) }],
        }),
    }),
  },
  notices: (items) => (items as readonly LandHookEnd[]).map(landHookNotice),
  toolBlurb: '"points.close" settles points of a plan\'s open-points list.',
});
