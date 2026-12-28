/**
 * Cards: the card of each factory event, built on the model of `base/card.ts`. A surface (Pi's TUI, gigachad-bot) renders a card as it is and
 * never computes one; the agent reads the same card as text (`cardText`). Pure: no I/O, no Pi import.
 * - `present`: a card that cannot be built is a quiet one titled `fallback` that names the error and its subject, never
 *   a failure: an action that happened must not be reported as failed
 * - Tone `attention` only for what needs a ruling; everything else is `quiet`
 * - `lineNotice`: a notice that only informs reaches the agent as one line; it reads details through actions
 * - `summaryNotice`: a merged wave's, whose summary for the user reaches the agent whole and unscrubbed
 * - A notice's `brief` is all the agent reads of it (at most three lines, a question whole); its `text` and card are
 *   the transcript's, never the model's context
 * - `FactoryCard.cost` is in cents, every other cost in unrounded dollars. A card has no undefined field and no empty list: it survives a JSON round trip unchanged
 * - A wave that stands still (`shownStandstill`, judged by `wave/wave-tasks.ts`) reads `standing still`, not its stage: its
 *   cards say why, since when, which waves wait for it and which action helps
 */
import { scrub, scrubAround } from "./agent-view.ts";
import type { ContractChange } from "../wave/contracts.ts";
import type { Notice } from "../notify/notify.ts";
import type { Promotion, ReleaseStatus, TaskView } from "../answers.ts";
import type { ProofView } from "../central-worktree/central.ts";
import {
  type AnsweredFinding,
  type MinorFinding,
  type SessionFigures,
  type SlotWait,
  type Standstill,
  type Timeout,
  type WaveTable,
  type WaveTableRow,
  type WaveUpdate,
  type WaveView,
  type WorkspacesListAnswer,
  type WorkspaceSync,
  type WorkspaceView,
} from "../answers.ts";
import { timeoutText } from "../base/run.ts";
import type { ScoutView } from "../agents/scouts.ts";
import { isRejecting, SEVERITIES } from "agent-definitions/contracts";
import { KEPT_SEVERITY } from "../task/findings.ts";
import { isFinal } from "../task/state.ts";
import { failingTests, selectionText } from "../task/gates.ts";
import { dollars, duration, errorText, oneLine, plural, short, toCents } from "../base/util.ts";
import { card, type CardFinding, type CardKind, type CardRow, type CardSpecification, type CardTask, type CardTone, type FactoryCard } from "../base/card.ts";

/** `text` as a fenced block (output, logs): code, never markdown. */
export function fenced(text: string | null | undefined, lang = ""): string | undefined {
  if (text === null || text === undefined || text.trim() === "") return undefined;
  return `\`\`\`${lang}\n${text.trimEnd()}\n\`\`\``;
}

export const row = (label: string, text: string | null | undefined | false): CardRow[] => (typeof text === "string" && text !== "" ? [{ label, text }] : []);
/** What a runner waits for (`waitingForSlot`), empty when nothing. */
export const slotWait = (kind: SlotWait | undefined): string => (kind === undefined ? "" : kind === "cores" ? "waits for cores" : "waits for a pi-slot");
/** The tasks a building wave can never start, empty in any other stage and when there are none. */
export const neverStarting = ({ stage, unreachable }: WaveView): string => (stage === "building" ? (unreachable?.join(", ") ?? "") : "");

/** The actions valid now, the last row of a card an agent acts on. */
const next = (actions: readonly string[]): CardRow => ({ label: "next", text: actions.length === 0 ? "none, it runs" : actions.join(", ") });

/** Lines of a failure or a gate's output shown: its first line (what failed), then the last ones of the rest. */
const TAIL_LINES = 20;
function tail(text: string): string {
  const [first, ...rest] = text.trimEnd().split("\n");
  return [first, ...rest.slice(-TAIL_LINES)].join("\n");
}

/** The claims of the rejecting `findings`, then of every medium one stored with the review (and the wave's task) that found it. */
function findingsOf(findings: readonly AnsweredFinding[], minors: readonly MinorFinding[] = []): CardFinding[] {
  const kept = minors.map((found) => ({ ...found, severity: KEPT_SEVERITY, claim: `${found.claim ?? found.text} (${found.task === undefined ? "" : `task ${found.task}, `}review ${found.round})` }));
  return [...findings.filter((finding) => isRejecting(finding.severity)), ...kept].map(({ severity, file, line, text, claim }) => ({
    severity,
    text: claim ?? text,
    ...(file === "" ? {} : { file }),
    ...(line === null ? {} : { line }),
  }));
}

export function taskState(task: Pick<TaskView, "interrupted" | "state">): string {
  return task.interrupted ? "interrupted" : (task.state ?? "starting");
}

/** The limits a task's or wave's steps ran into, for the retrospective. */
function timeoutsRow(timeouts: Timeout[] = []): CardRow[] {
  return row("timeouts", timeouts.map(timeoutText).join(" · "));
}

/** A task: its id, tag, state, cost and every fact of its state; the question, the failure or the coder's last message as text. */
export function taskCard(task: TaskView, title: string, tone: CardTone = "quiet"): FactoryCard {
  const asked = task.state === "waiting_answer" && !task.interrupted;
  const review = task.review !== null && !task.review.approved ? task.review : null;
  return card("task", tone, title, {
    tag: task.tag,
    id: short(task.id),
    state: taskState(task),
    cost: toCents(task.usage?.cost),
    rows: [
      ...row("task", task.title),
      ...row("wave", task.wave !== null && short(task.wave)),
      ...row("round", task.round === null ? null : String(task.round)),
      ...row("interrupted", task.interrupted && `${task.state ?? "no state yet"}, no runner lives`),
      ...row("why", task.state === "blocked" || (task.state !== null && isFinal(task.state)) ? task.reason : null),
      ...row("review", review !== null && `${review.round}: ${review.status === "ok" ? "rejected" : `failed (${review.status})`}`),
      ...row("merged", task.merged !== null && short(task.merged)),
      ...row("push", task.push),
      ...row("now", slotWait(task.waitingForSlot)),
      ...row("flaky", task.flaky.join(", ")),
      ...row("tests", task.testSelection && selectionText(task.testSelection)),
      ...timeoutsRow(task.timeouts),
      next(task.actions.map((action) => (action === "tasks.message" && asked ? "tasks.message (answers it)" : action))),
    ],
    findings: findingsOf(review?.findings ?? [], task.minors),
    text: asked ? (task.question ?? "(the question is not recorded)") : task.state === "blocked" && task.failure !== null ? fenced(tail(task.failure)) : (task.lastMessage ?? undefined),
  });
}

/** The standstill a wave's card and notice show; null for an interrupted wave, which they call that instead. */
export const shownStandstill = (view: WaveView): Standstill | null => (view.interrupted ? null : (view.standstill ?? null));

export function waveState(view: WaveView): string {
  if (view.interrupted) return "interrupted";
  return shownStandstill(view) === null ? view.stage : "standing still";
}

/** Why the wave is in its state; of one that stands still also since when and which waves wait for it. */
function whyRows(view: WaveView): CardRow[] {
  const standstill = shownStandstill(view);
  if (standstill === null) return row("why", [view.reason, isMultilineDetail(view) ? null : view.detail].filter((part) => part !== null).join(": "));
  const waiting = standstill.waiting.map(({ id, tag }) => `${tag} (${short(id)})`);
  return [...row("why", standstill.reason), ...row("since", standstill.since), ...row("waiting waves", waiting.join(", "))];
}

/** The last row of a wave's card: of a wave that stands still the actions that help, else those valid now. */
function waveNext(view: WaveView): CardRow {
  const standstill = shownStandstill(view);
  return standstill === null ? next(view.actions) : { label: "next", text: standstill.next };
}

/** `docs (request), wave (title)`: what `tasks.update` and `waves.update` changed, each once, last change last. */
function updated(updates: readonly WaveUpdate[]): string {
  const changed = new Map<string, Set<string>>();
  for (const update of updates) {
    const name = update.key ?? "wave";
    const fields = changed.get(name) ?? new Set<string>();
    changed.delete(name);
    for (const field of update.fields) fields.add(field);
    changed.set(name, fields);
  }
  return [...changed].map(([name, fields]) => `${name} (${[...fields].join(", ")})`).join(", ");
}

/** A task: its title, state (`interrupted` over its own) and, once merged, its commit (a wave task's title is its commit's subject). */
export function cardTask({ key, title, state, interrupted, merged }: { key: string; title: string; state: string; interrupted: boolean; merged: string | null }): CardTask {
  const task = { key, title, state: interrupted ? "interrupted" : state };
  return merged === null ? task : { ...task, commit: { sha: short(merged), subject: title } };
}

/** Lines a blocked task's notice keeps of its failure: the failed step, then the output from its first error line on. */
const FAILURE_EXCERPT_LINES = 10;
/** A line of a gate's output that names an error or a failed test. */
const FAILURE_LINE = /\berror\b|\bfail/i;

/**
 * The first lines of a task's failure (`<argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed
 * step, then the output from its first error line on (from its start when no line names one). Its first two lines are
 * the failure's cause (`notify.ts` groups blocks by them).
 */
export function failureExcerpt(failure: string): string[] {
  const [step, ...output] = failure.trimEnd().split("\n");
  const firstError = Math.max(0, output.findIndex((line) => FAILURE_LINE.test(line)));
  return [step, ...output.slice(firstError, firstError + FAILURE_EXCERPT_LINES - 1)];
}

/** Where a blocked task's failure is read whole: its session file, whose gate entry holds it. */
function failureLogRow(task: TaskView): CardRow[] {
  return row("log", task.sessionPath !== null && `${task.sessionPath} (the task's session file: its gate entry holds the failure)`);
}

/** A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole. */
export function taskNoticeCard(task: TaskView, title: string): FactoryCard {
  const built = taskCard(task, title, "attention");
  if (task.state !== "blocked" || task.failure === null) return built;
  const rows = built.rows ?? [];
  return { ...built, rows: [...rows.slice(0, -1), ...failureLogRow(task), ...rows.slice(-1)], text: fenced(failureExcerpt(task.failure).join("\n")) };
}

/** Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log. */
export function blockedTasksCard(tasks: readonly TaskView[], title: string): FactoryCard {
  const [first] = tasks;
  return card("task", "attention", title, {
    tag: first.tag,
    rows: [
      ...tasks.map((task) => ({ label: `task ${short(task.id)}`, text: task.title })),
      ...row("why", first.reason),
      ...tasks.flatMap((task) => failureLogRow(task).map((log) => ({ ...log, label: `log ${short(task.id)}` }))),
      next(first.actions),
    ],
    text: first.failure === null ? undefined : fenced(failureExcerpt(first.failure).join("\n")),
  });
}

/** The failed gate run of a wave blocked by its gates. */
const failedGateOf = (view: WaveView) => (view.stage === "blocked" && view.reason === "gates" ? view.gates.findLast((gate) => !gate.passed) : undefined);
const isMultilineDetail = (view: WaveView): boolean => view.detail !== null && view.detail.includes("\n");

/** A wave's open findings: its last review's and its tasks' notes, none once its points are counted. */
function waveFindings(view: WaveView): CardFinding[] {
  if (view.points !== null) return [];
  return [...findingsOf(view.reviews.at(-1)?.findings ?? [], view.minors), ...view.notes.map((note) => ({ severity: KEPT_SEVERITY, text: `${note.kind}: ${note.text} (task ${note.task})` }))];
}

/** A wave card's text: a multiline detail, the failed gate's output. */
function waveText(view: WaveView): string {
  const failedGate = failedGateOf(view);
  return [isMultilineDetail(view) ? fenced(view.detail) : undefined, failedGate && (fenced(tail(failedGate.log ?? "")) ?? "no output")].filter(Boolean).join("\n\n");
}

/** A wave's last review as a row: the runs while it reviews, else the last verdict. */
function reviewText(view: WaveView): string | undefined {
  const last = view.reviews.at(-1);
  return view.stage === "reviewing" ? `${view.reviews.length + 1} runs` : last && `${last.round}: ${last.verdict}${last.verdict === "failed" ? ` (${last.status})` : ""}`;
}

/** `done 2 · running 1 · pending 3`: a wave's tasks counted by state, in the order a state first occurs. */
function taskCounts(tasks: WaveView["tasks"]): string {
  const byState = Map.groupBy(tasks, (task) => (task.interrupted ? "interrupted" : task.state));
  return [...byState].map(([state, members]) => `${state} ${members.length}`).join(" · ");
}

/** What every card of a wave says of it besides its tasks and rows. */
function waveFields(view: WaveView): Pick<FactoryCard, "tag" | "id" | "state" | "cost" | "progress" | "findings" | "text"> {
  return {
    tag: view.tag,
    id: short(view.id),
    state: waveState(view),
    cost: toCents(view.usage?.cost),
    progress: { done: view.counts.done, total: view.counts.total },
    findings: waveFindings(view),
    text: waveText(view),
  };
}

/** Why the wave does not go on: no runner, its reason or standstill, the waves a queued one waits for. */
function holdRows(view: WaveView): CardRow[] {
  return [
    ...row("interrupted", view.interrupted && `${view.stage}, no runner lives`),
    ...whyRows(view),
    ...row("waits for", view.stage === "queued" && view.after.map(short).join(", ")),
  ];
}

/** The wave's way to its target: its review, its failed gates, its merge. */
function landingRows(view: WaveView): CardRow[] {
  return [
    ...row("review", reviewText(view)),
    ...row("gates failed", failedGateOf(view)?.phase),
    ...row("merged", view.merge !== null && `${short(view.merge.from)}..${short(view.merge.to)} into ${view.target}`),
  ];
}

/** The last rows of a wave's card: what it left open and what to do next. */
function closingRows(view: WaveView): CardRow[] {
  return [...row("open points", view.points !== null && `${view.points.open} of this wave, ${view.points.planOpen} in the plan: plans.report lists them`), waveNext(view)];
}

/**
 * A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;
 * undefined: every started task), its scouts by id and state, and the facts of its stage. The whole view stays with
 * `waves.get` (`waveCard`).
 */
export function waveNoticeCard(view: WaveView, title: string, tone: CardTone, changed?: ReadonlySet<string>): FactoryCard {
  const isShown = (task: WaveView["tasks"][number]) => (changed === undefined ? task.state !== "pending" : changed.has(task.key));
  return card("wave", tone, title, {
    ...waveFields(view),
    tasks: view.tasks.filter(isShown).map(cardTask),
    rows: [
      ...row("wave", view.title),
      ...row("status", taskCounts(view.tasks)),
      ...holdRows(view),
      ...row("can never start", neverStarting(view)),
      ...row("scouts", view.scouts.map((scout) => `${short(scout.id)} ${scout.state}`).join(", ")),
      ...landingRows(view),
      ...closingRows(view),
    ],
  });
}

/** A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings. */
export function waveCard(view: WaveView, title: string, tone: CardTone = "quiet"): FactoryCard {
  return card("wave", tone, title, {
    ...waveFields(view),
    tasks: view.tasks.map(cardTask),
    rows: [
      ...row("wave", view.title),
      ...row("specifications", (view.specifications ?? []).join(", ")),
      ...row("origin", view.origin === null && (view.plan === null ? "none: this wave reports to nobody" : `none: the plan's wave reports to the supervisor sessions of ${view.repo}`)),
      ...row("active", view.stages.join(", ")),
      ...holdRows(view),
      ...row("stacked on", view.stackedOn.map(short).join(", ")),
      ...row("can never start", neverStarting(view)),
      ...row("scouts", view.scouts.map((scout) => `${scout.concern} ${scout.state}${scout.usage === null ? "" : ` ${dollars(scout.usage.cost)}`}`).join(", ")),
      // Parts under half a minute left out; no row before the wave built for one.
      ...row("time", view.time.total >= 30_000 && Object.entries(view.time).filter(([key, ms]) => key === "total" || ms >= 30_000).map(([key, ms]) => `${key} ${duration(ms)}`).join(" · ")),
      ...timeoutsRow(view.timeouts),
      ...landingRows(view),
      ...row("history", view.merge?.ref !== undefined && `${view.merge.ref} (${plural(view.merge.commits ?? 0, "commit")})`),
      ...row("now", slotWait(view.waitingForSlot)),
      ...row("flaky", [...new Set(view.gates.flatMap((gate) => gate.flaky ?? []))].join(", ")),
      ...row("updated", updated(view.updates)),
      ...(view.findings ?? []).map((finding) => ({
        label: `finding ${finding.category}`,
        text: `${finding.impact}, ${finding.task === null ? "the wave" : `task ${short(finding.task)}`}: ${finding.title} (${finding.id})`,
      })),
      ...row("minors", view.points !== null && view.points.fixed + view.points.left > 0 && `fixed ${view.points.fixed}, left ${view.points.left}`),
      ...closingRows(view),
    ],
  });
}

/** `scout <id> reported`, or how it ended. */
export function scoutEndTitle(scout: ScoutView): string {
  return `scout ${short(scout.id)} ${scout.interrupted ? "was interrupted" : scout.state === "done" ? "reported" : scout.state}`;
}

/** A scout: id, state, cost, concern; the report as text, else what it wrote so far. */
export function scoutCard(scout: ScoutView, title: string): FactoryCard {
  return card("scout", "quiet", title, {
    id: short(scout.id),
    state: scout.interrupted ? "interrupted" : scout.state,
    cost: toCents(scout.usage?.cost),
    rows: [
      ...row("concern", scout.concern),
      ...(scout.questions ?? []).flatMap((question) => row("question", question)),
      ...row("error", scout.error),
      ...row("report", scout.reportPath),
      ...row("written", scout.report === null && (scout.written.join(", ") || "nothing yet")),
    ],
    text: scout.report?.trimEnd(),
  });
}

function lastLandText(lastLand: WorkspaceView["lastLand"]): string | null {
  if (lastLand === null) return null;
  if (!lastLand.ok) return `refused (${lastLand.reason}): ${lastLand.detail}`;
  const landed = `landed ${short(lastLand.commit)}`;
  return lastLand.detail === undefined ? landed : `${landed}; ${lastLand.detail}`;
}

function workspaceReviewText(review: WorkspaceView["review"]): string | null {
  if (review === null) return null;
  if (review.state === "running") return "running";
  if (review.failure) return `failed: ${review.failure}`;
  return `${review.verdict}, ${plural(review.findings.length, "finding")}`;
}

const RESOLVE_CONFLICT = "resolve the markers, then workspaces.sync or workspaces.land";

/** The `next` row of a workspace: the actions its state accepts, led by the guidance that is no accepted action. */
function workspaceNext({ state, actions }: WorkspaceView): string[] {
  if (state === "open") return [...actions];
  if (state === "conflict") {
    // The guidance names both, after what has to happen first.
    return [RESOLVE_CONFLICT, ...actions.filter((action) => action !== "workspaces.sync" && action !== "workspaces.land")];
  }
  if (state === "reviewing" || state === "landing") return ["tasks.wait {workspaces}", "workspaces.get", ...actions];
  const reopen = state === "released" ? "workspaces.open {from} to go on with it" : "workspaces.open for new work";
  // A release does nothing on a workspace that has ended.
  return [reopen, ...actions.filter((action) => action !== "workspaces.release")];
}

/** A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and what to do next. */
export function workspaceCard(workspace: WorkspaceView, title: string): FactoryCard {
  const behind = workspace.behind > 0 ? `, ${plural(workspace.behind, "commit")} behind` : "";
  // A failed review's one line only repeats the reason for older readers.
  const findings = workspace.review?.state === "done" && !workspace.review.failure ? workspace.review.findings : [];
  return card("action", "quiet", title, {
    id: short(workspace.id),
    state: workspace.state,
    cost: toCents(workspace.cost),
    rows: [
      ...row("workspace", workspace.title),
      ...row("owner", workspace.owner),
      ...row("branch", `${workspace.branch} on ${workspace.target}${behind}`),
      ...row("path", workspace.path),
      ...row("conflict", workspace.conflict?.files.join(", ")),
      ...row("last land", lastLandText(workspace.lastLand)),
      ...row("review", workspaceReviewText(workspace.review)),
      ...row("review brief", workspace.review?.brief),
      ...findings.flatMap((finding) => row("finding", finding)),
      ...row("commit message", workspace.commitMessage),
      next(workspaceNext(workspace)),
    ],
  });
}

/** The workspaces that hold a worktree, one row each. */
export function workspacesCard({ workspaces }: WorkspacesListAnswer): FactoryCard {
  return card("action", "quiet", workspaces.length === 0 ? "no workspaces" : plural(workspaces.length, "workspace"), {
    rows: workspaces.map((workspace) => ({ label: "workspace", text: `${short(workspace.id)} ${workspace.state}: ${workspace.title}` })),
  });
}

/** A workspace's sync: what merged, the conflict it left, the packages reinstalled. */
export function workspaceSyncCard(sync: WorkspaceSync, id: string): FactoryCard {
  const title = sync.merged === 0 ? `workspace ${short(id)}: nothing merged` : `workspace ${short(id)}: merged ${plural(sync.merged, "commit")} of its target`;
  return card("action", "quiet", title, {
    rows: [
      ...row("base", short(sync.base)),
      ...row("conflict", sync.conflict?.files.join(", ")),
      ...row("reinstalled", sync.reinstalled.join(", ")),
      next(sync.conflict === null ? ["workspaces.land", "workspaces.review"] : [RESOLVE_CONFLICT]),
    ],
  });
}

/** A gate proof: id, state, branch and commit, each step; the failing step's tail as text. */
export function proofCard(proof: ProofView, title: string, tone: CardTone = "quiet"): FactoryCard {
  const runs = proof.state === "running" && !proof.interrupted;
  return card("proof", tone, title, {
    id: short(proof.id),
    state: proof.interrupted ? "interrupted" : proof.state,
    rows: [
      ...row("branch", `${proof.branch} at ${short(proof.commit)}`),
      ...proof.steps.map((step) => ({ label: step.passed ? "passed" : "failed", text: step.command })),
      ...row("flaky", proof.flaky.join(", ")),
      ...row("failing", proof.failing?.step),
      ...row("log", proof.failing?.log),
      { label: "next", text: runs ? "none, it runs (tasks.wait {ids})" : proof.state === "failing" || proof.interrupted ? "fix the branch, then gates.prove again" : "waves.start on it" },
    ],
    text: proof.failing === null ? undefined : (fenced(tail(proof.failing.tail)) ?? "no output"),
  });
}

/** A promotion's rows: what it moves, its state, its end and log. */
function promotionRows(promotion: Promotion): CardRow[] {
  return [
    { label: "promotion", text: `${promotion.state}: ${promotion.from === null ? "none" : short(promotion.from)} -> ${short(promotion.to)}, started ${promotion.startedAt}` },
    ...row("ended", promotion.endedAt),
    ...row("error", promotion.error),
    { label: "log", text: promotion.log },
  ];
}

/** The release the factory runs against master: what waits, what runs, the last promotion. */
export function releaseCard(status: ReleaseStatus): FactoryCard {
  const { tasks, waves } = status.running;
  const title = status.behind ? `the factory's release is ${plural(status.ahead, "commit")} behind master` : "the factory runs master's head";
  return card("action", status.lastPromotion?.state === "failed" ? "attention" : "quiet", title, {
    rows: [
      { label: "current", text: status.current === null ? "none" : `${short(status.current)}${status.promotedAt === null ? "" : `, since ${status.promotedAt}`}` },
      { label: "master", text: short(status.master) },
      ...status.commits.map((subject) => ({ label: "waiting", text: subject })),
      { label: "running", text: `${plural(tasks, "task")}, ${plural(waves, "wave")}` },
      ...(status.lastPromotion === null ? [] : promotionRows(status.lastPromotion)),
      { label: "next", text: releaseNext(status) },
    ],
  });
}

function releaseNext(status: ReleaseStatus): string {
  if (status.canPromote) return "release.promote";
  if (status.promoting) return "none, it promotes (release.status)";
  if (status.behind) return "release.promote once no task or wave runs";
  return "none";
}

/** A promotion just started. */
export function promotionCard(promotion: Promotion): FactoryCard {
  return card("action", "quiet", `promoting ${short(promotion.to)}: scenario tests, then the switch`, {
    rows: [...promotionRows(promotion), { label: "next", text: "none, it promotes (release.status)" }],
  });
}

/** One cell of a table line; null and undefined are empty. */
type Cell = string | number | null | undefined;
type Column<Item> = { name: string; cell: (item: Item) => Cell };
/** What a row and a role's sum share. */
type Measured = { figures: SessionFigures | null; wallMs: number | null; cost: number | null };

/** Decimals kept of a dollar cost and of a rate. */
const COST_DECIMALS = 4;
export const RATE_DECIMALS = 1;
const rounded = (value: number | null | undefined, decimals: number): Cell => (value === null || value === undefined ? null : Number(value.toFixed(decimals)));

const MEASURED_COLUMNS: Column<Measured>[] = [
  { name: "wall_ms", cell: (item) => item.wallMs },
  { name: "cost", cell: (item) => rounded(item.cost, COST_DECIMALS) },
  { name: "output", cell: (item) => item.figures?.output.total },
  { name: "output_reasoning", cell: (item) => item.figures?.output.reasoning },
  { name: "output_tool_arguments", cell: (item) => item.figures?.output.toolArguments },
  { name: "output_text", cell: (item) => item.figures?.output.text },
  { name: "input", cell: (item) => item.figures?.input.total },
  { name: "input_cache_read", cell: (item) => item.figures?.input.cacheRead },
  { name: "input_cache_write", cell: (item) => item.figures?.input.cacheWrite },
  { name: "input_uncached", cell: (item) => item.figures?.input.uncached },
  { name: "failed_calls", cell: (item) => item.figures?.failedCalls },
  { name: "probes", cell: (item) => item.figures?.probes },
  { name: "turns", cell: (item) => item.figures?.turns },
  { name: "peak_context", cell: (item) => item.figures?.peakContext },
  { name: "waiting_ms", cell: (item) => item.figures?.waitingMs },
];

/** The role figures' columns, each group shown only when a row has its role's figures. */
const ROLE_COLUMNS: { has: (row: WaveTableRow) => boolean; columns: Column<WaveTableRow>[] }[] = [
  {
    has: (row) => row.coder !== undefined,
    columns: [
      { name: "coder_output_before_first_change", cell: (row) => row.coder?.outputBeforeFirstChange },
      { name: "coder_lines_changed", cell: (row) => row.coder?.linesChanged },
      { name: "coder_lines_per_thousand_output", cell: (row) => rounded(row.coder?.linesPerThousandOutput, RATE_DECIMALS) },
      { name: "coder_rounds", cell: (row) => row.coder?.rounds.map(({ round, trigger }) => `${round}:${trigger}`).join(" ") },
    ],
  },
  {
    has: (row) => row.orchestrator !== undefined,
    columns: [
      { name: "orchestrator_before_task_output", cell: (row) => row.orchestrator?.beforeFirstTask?.output },
      { name: "orchestrator_before_task_input", cell: (row) => row.orchestrator?.beforeFirstTask?.input },
      { name: "orchestrator_before_task_ms", cell: (row) => row.orchestrator?.beforeFirstTask?.ms },
      { name: "orchestrator_tasks_cut", cell: (row) => row.orchestrator?.tasksCut },
      { name: "orchestrator_longest_chain", cell: (row) => row.orchestrator?.longestChain },
      { name: "orchestrator_relays_changed", cell: (row) => row.orchestrator?.relays.changed },
      { name: "orchestrator_relays_acknowledged", cell: (row) => row.orchestrator?.relays.acknowledged },
    ],
  },
  {
    has: (row) => row.reviewer !== undefined,
    columns: [
      ...SEVERITIES.map((severity) => ({ name: `reviewer_${severity}`, cell: (row: WaveTableRow) => row.reviewer?.findings[severity] })),
      { name: "reviewer_approved", cell: (row) => row.reviewer?.reviews.approved },
      { name: "reviewer_rejected", cell: (row) => row.reviewer?.reviews.rejected },
      { name: "reviewer_failed", cell: (row) => row.reviewer?.reviews.failed },
      { name: "reviewer_tokens_per_review", cell: (row) => rounded(row.reviewer?.tokensPerReview, 0) },
      { name: "reviewer_change_findings", cell: (row) => row.reviewer?.changeFindings.total },
      { name: "reviewer_findings_led_to_change", cell: (row) => row.reviewer?.changeFindings.ledToChange },
    ],
  },
  {
    has: (row) => row.scout !== undefined,
    columns: [{ name: "scout_tokens_per_report", cell: (row) => rounded(row.scout?.tokensPerReport, 0) }],
  },
];

/** Three columns per tool any of `items` called; a tool an item never called leaves its cells empty. */
function toolColumns(items: readonly Measured[]): Column<Measured>[] {
  const tools = [...new Set(items.flatMap((item) => Object.keys(item.figures?.tools ?? {})))].sort();
  return tools.flatMap((tool) => [
    { name: `tool_${tool}_calls`, cell: (item: Measured) => item.figures?.tools[tool]?.calls },
    { name: `tool_${tool}_out_tokens`, cell: (item: Measured) => item.figures?.tools[tool]?.outTokens },
    { name: `tool_${tool}_in_tokens`, cell: (item: Measured) => item.figures?.tools[tool]?.inTokens },
  ]);
}

/** A CSV cell: quoted when it holds a comma, a quote or a line break. */
function csvCell(value: Cell): string {
  if (value === null || value === undefined) return "";
  const text = String(value);
  return /[",\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
}

/** `items` as CSV under a header of the column names. */
function csv<Item>(items: readonly Item[], columns: readonly Column<Item>[]): string {
  const lines = [columns.map((column) => column.name), ...items.map((item) => columns.map((column) => csvCell(column.cell(item))))];
  return lines.map((cells) => cells.join(",")).join("\n");
}

/** The flow as rows: coders running and free, the longest chain, the idle time. */
function flowRows({ coders, longestChain, idleMs }: WaveTable["flow"]): CardRow[] {
  const notCoding = longestChain && Object.entries(longestChain.notCodingMs).map(([state, ms]) => `${state} ${duration(ms ?? 0)}`).join(", ");
  return [
    ...row("coders running", coders && `average ${coders.averageRunning.toFixed(RATE_DECIMALS)}, peak ${coders.peakRunning}`),
    ...row("tasks free", coders && `average ${coders.averageFree.toFixed(RATE_DECIMALS)}, peak ${coders.peakFree}`),
    ...row("longest chain", longestChain && `${longestChain.keys.join(" > ")}: ${duration(longestChain.ms)}, coding ${duration(longestChain.codingMs)}${notCoding ? `, not coding: ${notCoding}` : ""}`),
    ...row("idle", duration(idleMs)),
  ];
}

/** A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows. */
export function waveTableCard(table: WaveTable): FactoryCard {
  const roleColumns = ROLE_COLUMNS.filter((group) => table.rows.some(group.has)).flatMap((group) => group.columns);
  const agentColumns: Column<WaveTableRow>[] = [
    { name: "role", cell: (agent) => agent.role },
    { name: "name", cell: (agent) => agent.name },
    { name: "id", cell: (agent) => agent.id },
    { name: "tier", cell: (agent) => agent.tier },
    { name: "model", cell: (agent) => agent.model },
    ...MEASURED_COLUMNS,
    ...roleColumns,
    ...toolColumns(table.rows),
  ];
  const sums = Object.entries(table.byRole).map(([role, sum]) => ({ role, ...sum! }));
  const sumColumns: Column<(typeof sums)[number]>[] = [
    { name: "role", cell: (sum) => sum.role },
    { name: "count", cell: (sum) => sum.count },
    ...MEASURED_COLUMNS,
    ...toolColumns(sums),
  ];
  return card("wave", "quiet", `table of wave ${table.tag}`, {
    tag: table.tag,
    id: short(table.wave),
    rows: [...row("at", table.at), ...flowRows(table.flow), ...row("estimated", table.estimated)],
    text: ["Agents:", fenced(csv(table.rows, agentColumns), "csv"), "By role:", fenced(csv(sums, sumColumns), "csv")].join("\n"),
  });
}

/** The row naming a changed part: added, removed or changed, by path and section. */
export function changeRow(change: ContractChange): CardRow {
  const label = change.old === null ? "added" : change.new === null ? "removed" : "changed";
  return { label, text: change.section === undefined ? change.path : `${change.path} · ${change.section}` };
}

const UNKNOWN_OLD_TEXT = "not known: the store was edited directly";

/** `contracts.apply` changed a contract the wave's done tasks worked by. */
export function contractCard(view: WaveView, name: string, changes: readonly ContractChange[], done: readonly string[]): FactoryCard {
  const changeRows = changes.flatMap((change) => [changeRow(change), ...row("old", change.old === undefined ? UNKNOWN_OLD_TEXT : change.old ?? undefined), ...row("new", change.new ?? undefined)]);
  return card("contract", "quiet", `contract ${name} changed`, {
    tag: view.tag,
    id: short(view.id),
    rows: [...changeRows, ...row("done tasks", done.join(", ")), { label: "next", text: "the done tasks may need a follow-up task" }],
  });
}

/** A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given) instead of the subject's. */
export function decision(subject: FactoryCard, title: string, text?: string, rows?: CardRow[]): FactoryCard {
  const { findings: _findings, text: _text, ...rest } = subject;
  return card("decision", "quiet", title, { ...rest, text, ...(rows === undefined ? {} : { rows }) });
}

/** `text` under `label`, every continuation line indented as deep as the first. */
function labelled(label: string, text: string): string[] {
  const [first, ...rest] = text.trimEnd().split("\n");
  return [`  ${label}: ${first}`, ...rest.map((line) => `    ${line}`)];
}

/** A card's header line: title, the id when the title lacks it, state, progress, tag, cost. */
function cardHead({ title, id, state, progress, tag, cost }: FactoryCard): string {
  const head = [title, id !== undefined && !title.includes(id) && `id ${id}`, state, progress && `${progress.done}/${progress.total} done`, tag !== undefined && !title.includes(tag) && tag, cost !== undefined && dollars(cost / 100)];
  return head.filter((part) => typeof part === "string" && part !== "").join("  ");
}

/** A task as the agent reads it: its title, its state unless done; with `id` its key and id first, which name it in a call. */
function taskLine({ key, id, title, state }: CardTask): string {
  const line = state === "done" ? title : `${title}  ${state}`;
  return id === undefined ? line : `${key}  ${id}  ${line}`;
}

/** A specification as the agent reads it: `<id>: <title>  $<cost>`, then its repository, landed subjects and task commits one level deeper. */
function specificationLines({ id, title, cost, repo, landed = [], tasks = [] }: CardSpecification): string[] {
  const head = cost === undefined ? `${id}: ${title}` : `${id}: ${title}  ${dollars(cost)}`;
  const details = [
    ...(repo === undefined ? [] : labelled("repo", repo)),
    ...landed.flatMap((commit) => labelled("landed", commit.subject)),
    ...tasks.flatMap((task) => labelled("commit", taskLine(task))),
  ];
  return [`  ${head}`, ...details.map((line) => `  ${line}`)];
}

/** The plan card's parts besides its rows: specifications, minors and summary sections; a merged wave's summary as it is. */
function planLines({ specifications = [], minors, summary = [] }: FactoryCard): string[] {
  return [
    ...specifications.flatMap(specificationLines),
    ...(minors === undefined ? [] : [`  minors: fixed ${minors.fixed}, open ${minors.open}`]),
    ...(typeof summary === "string" ? [summary.trimEnd()] : summary.flatMap((section) => [`  ${section.title}:`, ...section.items.map((item) => `    - ${item.replaceAll("\n", "\n      ")}`)])),
  ];
}

/**
 * A card as the agent reads it: one header line (`cardHead`), `label: text` per row, one line per finding, the text as
 * it is (a report is read whole), then `next:`.
 */
export function cardText(built: FactoryCard): string {
  const { rows = [], findings = [], tasks = [], landing, time, text } = built;
  const lines = [cardHead(built)];
  if (landing !== undefined) lines.push(`  landing: ${landing.target} at ${landing.sha} ${landing.subject}`);
  if (time !== undefined) lines.push(`  time: ${duration(time)}`);
  for (const { label, text: value } of rows) if (label !== "next") lines.push(...labelled(label, value));
  for (const finding of findings) {
    const where = finding.file === undefined ? "" : finding.line === undefined ? `${finding.file}  ` : `${finding.file}:${finding.line}  `;
    lines.push(`  ${finding.severity}  ${where}${oneLine(finding.text)}`);
  }
  for (const task of tasks) lines.push(`  ${taskLine(task)}`);
  lines.push(...planLines(built));
  if (text !== undefined) lines.push(text.trimEnd());
  for (const { label, text: value } of rows) if (label === "next") lines.push(`  next: ${value}`);
  return lines.join("\n");
}

/** The row labels a line notice keeps beside its head. */
const LINE_ROW_LABELS = ["open points", "plan", "error"];

/** A card's head and the rows labelled `LINE_ROW_LABELS` as one line. */
function headLine(built: FactoryCard): string {
  const kept = (built.rows ?? []).filter((row) => LINE_ROW_LABELS.includes(row.label)).map((row) => ` · ${row.label}: ${row.text}`);
  return oneLine([cardHead(built), ...kept].join(""));
}

/** A card as one line: its `headLine`, then `next:`. */
export function cardLine(built: FactoryCard): string {
  const next = (built.rows ?? []).filter((row) => row.label === "next").map((row) => `  next: ${row.text}`);
  return oneLine([headLine(built), ...next].join(""));
}

/**
 * What the agent's text keeps unscrubbed: besides the files of log and report rows, `paths` (`scrub`'s `keepPaths`) or
 * `everything`, for a view that holds another sender's words and scrubs the rest itself.
 */
export type Keeps = "files" | "paths" | "everything";

/** What a card is about, enough to look it up: its kind and short id. */
type CardSubject = { kind: CardKind; id: string };

const NOTICED_KINDS: readonly CardKind[] = ["task", "wave", "scout", "proof"];

/** The subject a notice key starts with (`task:<id>:…`); undefined for a key that names none. */
function noticeSubject(key: string): CardSubject | undefined {
  const [prefix, id] = key.split(":");
  const kind = NOTICED_KINDS.find((each) => each === prefix);
  return kind === undefined ? undefined : { kind, id: short(id) };
}

/** The quiet card in place of one that could not be built: its error as a row, `subject` when known. */
function failedCard(title: string, error: unknown, subject?: CardSubject): FactoryCard {
  const name = subject === undefined ? "the card" : `the card of ${subject.kind} ${subject.id}`;
  return card(subject?.kind ?? "action", "quiet", title, { id: subject?.id, rows: [{ label: "error", text: `${name} could not be built: ${oneLine(errorText(error))}` }] });
}

/**
 * The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of
 * them, scrubbed but for what `keeps` names. A build that throws is a quiet card titled `fallback` that names the error
 * and `subject`, and its text.
 * The text leaves out the card's text and rows that are one of `sent` (the request or message the agent sent): the card
 * shows it to people, the agent holds it already.
 */
export function present(build: () => FactoryCard | FactoryCard[], fallback: string, keeps: Keeps = "files", sent: unknown[] = [], subject?: CardSubject): { card: FactoryCard; text: string } {
  try {
    const [first, ...more] = [build()].flat();
    const receipt = { ...first, text: sent.includes(first.text) ? undefined : first.text, rows: first.rows?.filter((row) => !sent.includes(row.text)) };
    const nested = more.map((subject) => cardText(subject).replace(/^/gm, "  "));
    const text = [cardText(receipt), ...nested].join("\n");
    if (keeps === "everything") return { card: first, text };
    return { card: first, text: keeps === "paths" ? scrub(text, true) : scrubAround(text, [first, ...more].flatMap(filesOf)) };
  } catch (error) {
    const failed = failedCard(fallback, error, subject);
    return { card: failed, text: scrub(cardText(failed)) };
  }
}

/** Rows a notice's brief keeps: why its subject stopped and which gate step failed. */
const BRIEF_ROW_LABELS = ["why", "waiting waves", "interrupted tasks", "gates failed", "failing", "error"];
/** Characters a brief keeps of one row or line; the details hold the rest. */
const BRIEF_PART_CHARS = 160;
/** A line of a gate's output that names an error, when no failing test is named. */
const ERROR_LINE = /\berror\b/i;

function clipped(text: string): string {
  const line = oneLine(text);
  return line.length <= BRIEF_PART_CHARS ? line : `${line.slice(0, BRIEF_PART_CHARS - 1)}…`;
}

/** The one line of a failure's output that decides what to do: its first failing test, else its first error line. */
function failingLine(output: string): string | undefined {
  const failingTest = failingTests(output)[0];
  if (failingTest !== undefined) return `failing test: ${failingTest}`;
  return output.split("\n").find((line) => ERROR_LINE.test(line));
}

/** The files a card names for the agent to open: its log and report rows. */
function filesOf({ rows = [] }: FactoryCard): string[] {
  return rows.filter((row) => row.label === "log" || row.label === "report").map((row) => row.text);
}

/** Where the agent reads what a card's brief leaves out: its log or report file, else the action that shows its subject. */
function detailsOf(built: FactoryCard): string | undefined {
  const { kind, id } = built;
  const [file] = filesOf(built);
  if (file !== undefined) return file;
  if (id === undefined) return undefined;
  if (kind === "task") return `tasks.get id=${id}`;
  if (kind === "wave" || kind === "contract") return `waves.get id=${id}`;
  if (kind === "scout") return `scouts.get id=${id}`;
  return undefined;
}

/**
 * How a notice's brief departs from its card: `withText` keeps the card's text verbatim (a question or message the
 * supervisor acts on exactly); `details` names where the rest is read when the card cannot (a plan's store).
 */
export type BriefOptions = { withText?: boolean; details?: string };

/**
 * What the agent reads of a notice, at most three lines: the card's head; why it stopped and the failing line of its
 * output; `next:` and where the details are. `withText` keeps the card's text whole between them: the question the
 * supervisor answers exactly. A merged wave's summary stands there as written, unscrubbed: it is for the user.
 * The whole card reaches people only (`pi/supervisor-session.ts`).
 */
function brief(built: FactoryCard, { withText = false, details = detailsOf(built) }: BriefOptions): string {
  const rows = built.rows ?? [];
  const summary = typeof built.summary === "string" ? built.summary.trimEnd() : undefined;
  const isVerbatim = withText || summary !== undefined;
  const output = isVerbatim ? undefined : built.text && failingLine(built.text);
  const landing = built.landing === undefined ? [] : [`landing: ${built.landing.target} at ${built.landing.sha}`];
  const facts = [...landing, ...rows.filter((row) => BRIEF_ROW_LABELS.includes(row.label)).map((row) => `${row.label}: ${row.text}`), ...(output === undefined ? [] : [output])];
  const next = rows.filter((row) => row.label === "next").map((row) => `next: ${row.text}`);
  // The details keep their path: it is what the agent reads next.
  const ending = [...next.map((line) => scrub(line)), ...(details === undefined ? [] : [`details: ${scrub(details, true)}`])];
  const lines = [
    summary === undefined ? cardHead(built) : headLine(built),
    ...(facts.length === 0 ? [] : [`  ${facts.map(clipped).join(" · ")}`]),
    ...(withText && built.text !== undefined ? [built.text.trimEnd()] : []),
  ];
  const endingLine = ending.length === 0 ? "" : `\n  ${ending.map(oneLine).join(" · ")}`;
  const summaryLines = summary === undefined ? "" : `\n${summary}`;
  return `factory: ${scrub(lines.join("\n"))}${summaryLines}${endingLine}`;
}

/** The notice `key` to `origin` of the card `build` makes; one that cannot be built names the error and the subject of `key`. */
export function notice(key: string, origin: string, title: string, build: () => FactoryCard, options: BriefOptions = {}): Notice {
  const { card, text } = present(build, title, "files", [], noticeSubject(key));
  return { key, origin, text: `factory: ${text}`, brief: brief(card, options), card, needsAnswer: false };
}

/** `notice` of a card with a summary for the user, its text the brief: the summary whole, no other detail. */
export function summaryNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice {
  const built = notice(key, origin, title, build);
  return { ...built, text: built.brief };
}

/** `notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`. */
export function lineNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice {
  const { card } = present(build, title, "files", [], noticeSubject(key));
  const text = `factory: ${scrub(cardLine(card))}`;
  return { key, origin, text, brief: text, card, needsAnswer: false };
}
