/**
 * A plan's list of points: brainstorm `point` records whose `from` is the plan record and whose wave is of the plan
 * store; what reviewers and coders noted that no round acted on.
 * - The factory appends a merged wave's points (`recordWavePoints`); `points.close` (`actions-plans.ts`) edits their state
 * - A point's id (its item's `key`) is computed from its content: a point is added only when no item carries its key,
 *   so the same point twice stays once and a dropped one never comes back
 * - Open minor points are fixed by minors tasks inside the plan's waves (contract minors-carry): a merged wave's carry
 *   into the next wave of the store, and the closing task of the plan's last wave (`closingMinorsTask`, handed to the
 *   wave's review by the runner); a merged wave settles exactly the points its done minors tasks were given
 * - A minors task answers each point in `findings` of its `coder_done` (contract finding-answers), read from the task's
 *   session (`task/task-views.ts`): only `fixed` closes one. A point it does not name stays open without a why, so the
 *   closing task takes it up once more. `left` notes of older tasks give a why too
 */
import { createHash } from "node:crypto";
import type { Finding, FindingAnswer } from "agent-definitions/contracts";
import type { Item } from "memory-store";
import type { Brainstorm, PointKind } from "./brainstorm.ts";
import { storePlanRecord } from "./plan-store.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { answeredFinding, indentedInItem } from "../task/findings.ts";
import { minorFindings } from "../task/state.ts";
import { sessionSummary } from "../task/task-views.ts";
import { tasksWithIds } from "../task/tasks.ts";
import { loadSettings } from "../base/config.ts";
import { resolveSettings } from "../base/settings.ts";
import type { PointsSummary, WaveStage, WaveView } from "../answers.ts";
import { waveFinal, type NewWaveEvent, type WaveEvent, type WaveFold } from "../wave/wave-record.ts";
import { appendWaveEvents, listWaves, noteToSupervisor, planNameOf, pokeWaveRunner } from "../wave/wave-store.ts";
import { validateTaskSpecs } from "../wave/wave-tasks.ts";
import { lookWave } from "../wave/wave-views.ts";
import { tipOf } from "../central-worktree/central.ts";

/** Something a reviewer or coder noted, as a plan's list keeps it. */
export interface Point {
  /** 8 hex chars, `pointId`: the same point always has the same id. */
  id: string;
  kind: PointKind;
  state: "open" | "closed";
  text: string;
  /** Its place in the code: a medium finding's file and line; null for a note, and for a finding that cites none. */
  file: string | null;
  line: number | null;
  /** The wave it came from. */
  waveId: string;
  wave: string;
  /** The key of the wave's task it came from; null: the wave's own review. */
  task: string | null;
  /** Why the plan's minors task left it; null otherwise. */
  why: string | null;
}

type PointContent = Pick<Point, "task" | "kind" | "file" | "line" | "text">;

const ID_LENGTH = 8;

export function pointId(waveId: string, point: PointContent): string {
  const content = JSON.stringify([waveId, point.task, point.kind, point.file, point.line, point.text]);
  return createHash("sha256").update(content).digest("hex").slice(0, ID_LENGTH);
}

function minorContent(task: string | null, minor: { file: string; line: number | null; text: string }): PointContent {
  return { task, kind: "minor", file: minor.file === "" ? null : minor.file, line: minor.line, text: minor.text };
}

/** The id the medium `finding` has on the plan's list; `task`: the key of the task its review judged, null: the wave's own review. */
export function findingPointId(waveId: string, task: string | null, finding: Finding): string {
  return pointId(waveId, minorContent(task, answeredFinding(finding)));
}

/** The wave's points from its view and log (rules: contract `points-1-open-points`). */
export function wavePoints(view: WaveView, events: readonly WaveEvent[]): Point[] {
  const point = (content: PointContent, state: Point["state"] = "open", why: string | null = null): Point => ({
    id: pointId(view.id, content),
    ...content,
    state,
    waveId: view.id,
    wave: view.tag,
    why,
  });
  const minors = view.minors.map((finding) => point(minorContent(finding.task ?? null, finding)));
  const notes = view.notes.flatMap((note) =>
    note.kind === "risk" || note.kind === "contract_change" ? [point({ task: note.task, kind: note.kind, file: null, line: null, text: note.text })] : [],
  );
  const handovers = events.flatMap((event) => {
    if (event.kind !== "note" || event.to === undefined) return [];
    const task = view.tasks.find((candidate) => candidate.taskId !== null && candidate.taskId === event.taskId)?.key ?? null;
    return [point({ task, kind: "handover", file: null, line: null, text: event.text })];
  });
  const byId = new Map<string, Point>();
  for (const each of [...minors, ...notes, ...handovers]) if (!byId.has(each.id)) byId.set(each.id, each);
  return [...byId.values()];
}

type PointItem = Item<Brainstorm["logs"]["point"]["record"]["fields"]>;

const orNull = (value: string) => (value === "" ? null : value);

function toPoint(item: PointItem): Point {
  return {
    id: item.key,
    kind: item.kind,
    state: item.state as Point["state"],
    text: item.text,
    file: orNull(item.file),
    line: item.line === 0 ? null : item.line,
    waveId: item.waveId,
    wave: item.wave,
    task: orNull(item.task),
    why: orNull(item.why),
  };
}

/** The point records of `store`: from its plan record and of one of its waves, dropped ones included; null for a store without a plan record. */
async function storePointItems(store: string): Promise<{ brainstorm: Brainstorm; planRecord: string; items: PointItem[] } | null> {
  const brainstormPlan = await storePlanRecord(store);
  if (brainstormPlan === null) return null;
  const planRecord = brainstormPlan.record.id;
  const waveIds = new Set((await listWaves({ plan: store })).map((wave) => wave.declaration.id));
  const items = await brainstormPlan.brainstorm.logs.point.query((item) => item.from.includes(planRecord) && waveIds.has(item.waveId));
  return { brainstorm: brainstormPlan.brainstorm, planRecord, items };
}

export async function appendPoints(store: string, points: readonly Point[]): Promise<void> {
  const storeItems = await storePointItems(store);
  if (storeItems === null) return;
  const { brainstorm, planRecord, items } = storeItems;
  const knownKeys = new Set(items.map((item) => item.key));
  const newPoints = points.filter((point) => !knownKeys.has(point.id));
  for (const { id, ...point } of newPoints) {
    const values = { ...point, key: id, file: point.file ?? "", line: point.line ?? 0, task: point.task ?? "", why: point.why ?? "", from: [planRecord] };
    await brainstorm.logs.point.add(values, "factory");
  }
}

/** The plan's list: every point of its waves but the dropped ones, oldest first. */
export async function planPoints(store: string): Promise<Point[]> {
  const storeItems = await storePointItems(store);
  if (storeItems === null) return [];
  return storeItems.items.filter((item) => item.state !== "dropped").map(toPoint);
}

/** What became of a point: its state on the plan's list and why the plan's minors task left it. */
export type PointOutcome = { state: "open" | "closed" | "dropped"; why: string | null };

/** Every point ever on the plan's list by its id, dropped ones included. */
export async function pointOutcomes(store: string): Promise<Map<string, PointOutcome>> {
  const items = (await storePointItems(store))?.items ?? [];
  return new Map(items.map(({ key, state, why }) => [key, { state: state as PointOutcome["state"], why: orNull(why) }]));
}

const countOpen = (points: readonly Point[]) => points.filter((point) => point.state === "open").length;

/** A minor point no minors task gave a reason for leaving open: one a minors task is still to be given. */
const isOpenMinorWithoutWhy = (point: Point): boolean => point.kind === "minor" && point.state === "open" && point.why === null;

/** The stages of a wave that still takes a carried minors task: it has not begun its review. */
const CARRY_TARGET_STAGES: readonly WaveStage[] = ["queued", "orchestrating", "building"];

/** Whether `fixMinors` is on in `repo`: the factory adds minors tasks there. */
async function isFixingMinors(repo: string): Promise<boolean> {
  return resolveSettings([await loadSettings(repo)]).fixMinors;
}

/** The wave's done minors tasks (`tasks` events `by: "plan"`), each with the ids of the points it was given. */
function doneMinorsTasks(view: WaveView, events: readonly WaveEvent[]): { key: string; points: string[] }[] {
  const isDone = (key: string) => view.tasks.some((task) => task.key === key && task.state === "done");
  const given = events.flatMap((event) => (event.kind === "tasks" && event.by === "plan" ? event.tasks.map((task) => ({ key: task.key, points: event.points ?? [] })) : []));
  return given.filter((task) => isDone(task.key));
}

const pointLine = (point: Point) => `- [${point.id}] ${point.file ?? ""}${point.line === null ? "" : `:${point.line}`}: ${indentedInItem(point.text)} (wave ${point.wave})`;

/** The key of the minors task made for the wave `madeFor`. */
const minorsKey = (madeFor: string) => `minors-${madeFor.slice(0, ID_LENGTH)}`;

/**
 * The events adding a minors task for `points` to the wave `fold` (under its log lock), keyed by the wave it was made
 * for: `minors-<first 8 of its id>`; null when the wave has that task already. `closing`: the wave's closing one.
 * `needs`: the merged commit a carried one is about; the task waits until the wave's branch holds it.
 */
function minorsTask(fold: Pick<WaveFold, "tasks">, madeFor: string, title: string, points: readonly Point[], kind: { closing: true } | { needs: string }): { key: string; events: NewWaveEvent[] } | null {
  const key = minorsKey(madeFor);
  if (fold.tasks.some((task) => task.key === key)) return null;
  const request = `The plan's reviews kept these medium findings. Fix the valid ones, and answer every point when you hand over; its id stands in the brackets.\n\n${points.map(pointLine).join("\n")}`;
  // No final review follows the closing one: it gets a review of its own.
  const tasks = validateTaskSpecs([{ key, title, request, model: "small", ...("closing" in kind ? { review: true } : {}) }], fold.tasks, "factory");
  const event: NewWaveEvent = { kind: "tasks", tasks, by: "plan", points: points.map((point) => point.id), ...kind };
  return { key, events: [event] };
}

/** What a task's coder answered to the points and findings it was given (`SessionSummary.findingAnswers`). */
async function coderAnswers(taskId: string): Promise<FindingAnswer[]> {
  const record = (await tasksWithIds([taskId])).get(taskId);
  if (record === undefined) return [];
  return (await sessionSummary({ dir: record.sessionDir, id: record.sessionId })).findingAnswers;
}

/** What the minors task `key` made of its points, by point id; an older task's `left` note counts as `left_open`. */
async function pointAnswers(view: WaveView, key: string): Promise<Map<string, FindingAnswer>> {
  const noted = view.notes.flatMap((note): FindingAnswer[] =>
    note.kind === "left" && note.task === key && note.point !== undefined ? [{ finding: note.point, answer: "left_open", reason: note.text }] : [],
  );
  const taskId = view.tasks.find((task) => task.key === key)?.taskId ?? null;
  const answers = taskId === null ? [] : await coderAnswers(taskId);
  return new Map([...noted, ...answers].map((answer) => [answer.finding, answer]));
}

/**
 * Settles each still open point a done minors task of the wave was given, by the last answer such a task gave to it:
 * `fixed` closes it, any other stays open with the answer's reason as its why. Points none was given stay as they are.
 */
async function settleMinorPoints(store: string, view: WaveView, events: readonly WaveEvent[]): Promise<Pick<PointsSummary, "fixed" | "left">> {
  const settled = { fixed: 0, left: 0 };
  const done = doneMinorsTasks(view, events);
  const storeItems = done.length === 0 ? null : await storePointItems(store);
  if (storeItems === null) return settled;
  const givenIds = new Set(done.flatMap((task) => task.points));
  const givenOpenItems = storeItems.items.filter((item) => item.state === "open" && givenIds.has(item.key));
  const answersByTask = await Promise.all(done.map((task) => pointAnswers(view, task.key)));
  const lastAnswers = new Map(answersByTask.flatMap((answers) => [...answers]));
  for (const item of givenOpenItems) {
    const answer = lastAnswers.get(item.key);
    const isFixed = answer?.answer === "fixed";
    if (answer !== undefined) await storeItems.brainstorm.logs.point.edit(item.id, isFixed ? { state: "closed" } : { why: answer.reason }, "factory", item.seq);
    if (isFixed) settled.fixed++;
    else settled.left++;
  }
  return settled;
}

/**
 * The merged wave's own open minor points without a why become one minors task in the next wave of the store that has
 * not begun its review (declaration order); none such, or `fixMinors` off: they stay open. Its runner finds the task on
 * its next look.
 */
async function carryMinorPoints(store: string, view: WaveView): Promise<void> {
  const own = (await planPoints(store)).filter((point) => point.waveId === view.id && isOpenMinorWithoutWhy(point));
  if (own.length === 0 || !(await isFixingMinors(view.repo))) return;
  const isTarget = (stage: WaveStage) => CARRY_TARGET_STAGES.includes(stage);
  const others = (await listWaves({ plan: store })).filter((wave) => wave.declaration.id !== view.id);
  // Carried before: the wave that took them may have begun its review since, and the one after it must not get them too.
  if (others.some((wave) => wave.fold.tasks.some((task) => task.key === minorsKey(view.id)))) return;
  const next = others.find((wave) => isTarget(wave.fold.stage));
  if (next === undefined) return;
  const title = `Fix the medium findings of wave ${view.tag}`;
  const target = next.declaration.id;
  // The wave landed before its points are recorded: the tip holds its code.
  const needs = await tipOf(view.repo, next.fold.target);
  const appended = await appendWaveEvents(target, (fold) => (isTarget(fold.stage) ? (minorsTask(fold, view.id, title, own, { needs })?.events ?? null) : null));
  if (appended === null) return;
  // A building target merges the code in and starts the task; a failed poke only delays that to the target's next look.
  try {
    await pokeWaveRunner(target);
  } catch (error) {
    await noteToSupervisor(view.id, `the carried minors task reached wave ${target.slice(0, ID_LENGTH)}, but poking its runner failed: ${errorText(error)}`, null);
  }
}

/**
 * Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its
 * open minor points on; answers the counts after settling. For a wave with a plan only.
 */
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary> {
  const store = view.plan;
  if (store === null) throw new Error(`wave ${view.id} has no plan: its points have no list to go to`);
  const points = wavePoints(view, events);
  await appendPoints(store, points);
  const settled = await settleMinorPoints(store, view, events);
  await carryMinorPoints(store, view);
  const list = await planPoints(store);
  const listed = new Map(list.map((point) => [point.id, point]));
  const ownNow = points.map((point) => listed.get(point.id) ?? point);
  return { ...settled, open: countOpen(ownNow), planOpen: countOpen(list) };
}

/**
 * The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor
 * point of the store without a why and the wave's own medium findings so far, but those a done minors task of the wave
 * answered. Null without a plan record, with `fixMinors` off, while another wave of the store is not final, or with no
 * point left. `pending`: the events the stage choice will append, not yet in the log; the medium findings of a `review`
 * among them count as the wave's own. The caller checks that the wave has no closing task yet (`hasClosingMinorsTask`).
 */
export async function closingMinorsTask(fold: WaveFold, pending: readonly NewWaveEvent[]): Promise<{ key: string; events: NewWaveEvent[] } | null> {
  const store = fold.plan;
  if (store === null || (await storePointItems(store)) === null || !(await isFixingMinors(fold.repo))) return null;
  const others = (await listWaves({ plan: store })).filter((wave) => wave.declaration.id !== fold.id);
  if (!others.every((wave) => waveFinal(wave.fold.stage))) return null;
  const { view, events } = await lookWave(fold.id);
  const answersHere = await Promise.all(doneMinorsTasks(view, events).map((task) => pointAnswers(view, task.key)));
  const answeredHere = new Set(answersHere.flatMap((answers) => [...answers.keys()]));
  const listed = (await planPoints(store)).filter(isOpenMinorWithoutWhy);
  const pendingMinors = pending.flatMap((event) => (event.kind === "review" ? minorFindings(event.round, event.findings) : []));
  const own = wavePoints({ ...view, minors: [...view.minors, ...pendingMinors] }, events).filter((point) => point.kind === "minor");
  const byId = new Map([...listed, ...own].map((point) => [point.id, point]));
  const points = [...byId.values()].filter((point) => !answeredHere.has(point.id));
  if (points.length === 0) return null;
  return minorsTask(fold, fold.id, `Fix the open medium findings of plan ${planNameOf(store)}`, points, { closing: true });
}

/** What `points.close` answers: the points as they were before, and the list's open count after. */
export type ClosedPoints = { store: string; changed: Point[]; dropped: boolean; open: number };

export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints> {
  const ids = [...new Set(pointIds)];
  const storeItems = await storePointItems(store);
  const items = new Map((storeItems?.items ?? []).filter((item) => item.state !== "dropped").map((item) => [item.key, item]));
  const unknownIds = ids.filter((id) => !items.has(id));
  if (unknownIds.length > 0) throw new FactoryError("not_found", `No point ${unknownIds.join(", ")} on the list of ${store}`);
  const changedItems = ids.map((id) => items.get(id) as PointItem);
  for (const item of changedItems) await storeItems?.brainstorm.logs.point.edit(item.id, { state: dropped ? "dropped" : "closed" }, "supervisor", item.seq);
  return { store, changed: changedItems.map(toPoint), dropped, open: countOpen(await planPoints(store)) };
}
