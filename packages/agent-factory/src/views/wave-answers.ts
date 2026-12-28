/**
 * The answers of `waves.get` (`waveDetail`) and `waves.list` (`listWaveAnswer`): wave looks (`wave-views.ts`) joined
 * with their reported findings, the orchestrators' views, the tree and agents table (`treeInput`, `view-rows.ts`) and
 * the session's brainstorm (`brainstormAnswer`); its workspaces are the tree input's, so answer and tree agree.
 * - A wave removed while a listing reads is left out, one this release cannot read too: the tree's `unknown` names it
 * - Each part of a listing and each source it reads is computed on first use, so a part not asked for costs nothing
 */
import { ANSWER_VERSIONS, WAVES_LIST_FULL_PARTS, type BrainstormAnswer, type BrainstormLook, type OrchestratorView, type Unknown, type WaveFinding, type WaveListRow, type WavesListAnswer, type WavesListPart, type WavesListParts, type WavesListPartsAnswer, type WaveView } from "../answers.ts";
import { brainstormSession, findBrainstorm, sessionBrainstormLook } from "../plan/brainstorm.ts";
import { readReportedFindings } from "memory-store/exploration";
import { basename } from "node:path";
import { answeredReview } from "../task/findings.ts";
import { taskMarkdown } from "../task/task-shape.ts";
import { FactoryError } from "../base/util.ts";
import { waveFinal, type WaveFile } from "../wave/wave-record.ts";
import { findWave, listReadableWaves, readWave, UnreadableWave } from "../wave/wave-store.ts";
import { lookWave, sessionPart, type WaveLook } from "../wave/wave-views.ts";
import { isWavesAddCall, turnsTime, type WaveOrchestrator } from "../wave/orchestrator-session.ts";
import { agentTable, factoryTree, LISTED_WINDOW, sessionCost, type RunsInput, type TreeInput } from "./view-rows.ts";
import { namedOnce, openWorkspaces, runsInput, treeInput } from "./tree-input.ts";
import { brainstormAnswer } from "./brainstorm-answer.ts";

/**
 * The findings reported for a wave, out of the log of its repository. `repo` is the wave's primary checkout: its folder
 * name is the log's, without asking git, so a wave whose repository is gone still shows.
 */
export async function waveFindings({ id, repo }: { id: string; repo: string }): Promise<WaveFinding[]> {
  const reported = await readReportedFindings(basename(repo));
  return reported
    .filter((finding) => finding.wave === id)
    .map(({ id, category, impact, title, task }) => ({ id, category, impact, title, task: task || null }));
}

/** `waves.get`'s answer: the wave's view with its contracts, findings, task reviews and each task's request and files, its agents and what their numbers could not know. */
export async function waveDetail(id: string) {
  const file = await findWave(id);
  const { view, agents, unknown } = await lookWave(file.declaration.id, (await listReadableWaves({ scope: "open" })).waves);
  const { fold } = await readWave(view.id);
  const tasks = view.tasks.map((task) => {
    const folded = fold.tasks.find((candidate) => candidate.key === task.key)!;
    const { files } = folded;
    return { ...task, request: taskMarkdown(folded), ...(files === undefined ? {} : { files }) };
  });
  return { wave: { ...view, tasks, taskReviews: fold.taskReviews.map(answeredReview), contracts: fold.contracts ?? [], findings: await waveFindings(file.declaration) }, agents, unknown };
}

/** What `waves.list` narrows its listing by; `repo` a primary checkout. */
export interface WaveListing {
  repo?: string;
  tag?: string;
  origin?: string;
  open?: boolean;
  id?: string;
  plan?: string;
  all?: boolean;
  /** Names the session's brainstorm without its content: building that takes most of a long session's listing. */
  brief?: boolean;
  /** The parts to answer, each equal to the same part of the full answer; default `WAVES_LIST_FULL_PARTS`. */
  parts?: readonly WavesListPart[];
}

/** `compute`, run on the first call only: every caller shares its result. */
function lazy<T>(compute: () => Promise<T>): () => Promise<T> {
  let result: Promise<T> | undefined;
  return () => (result ??= compute());
}

/** `waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent. */
export function listWaveAnswer(listing: Omit<WaveListing, "parts">): Promise<WavesListAnswer>;
export function listWaveAnswer(listing: WaveListing): Promise<WavesListPartsAnswer>;
export async function listWaveAnswer(listing: WaveListing): Promise<WavesListPartsAnswer> {
  const { repo, tag, origin, plan } = listing;
  const asked = new Set(listing.parts ?? WAVES_LIST_FULL_PARTS);
  const openScope = listing.open === true ? "open" : "recent";
  const scope = listing.all === true ? "all" : openScope;
  const { waves: chosen, unreadable } = listing.id === undefined ? await listReadableWaves({ repo, tag, plan, scope }) : { waves: [await findWave(listing.id)], unreadable: [] };
  const files = chosen.filter((file) => (origin === undefined || file.declaration.origin === origin) && (listing.open !== true || !waveFinal(file.fold.stage)));
  // Every open wave, for the upstreams of each listed one and what its removal would take from others (`waveUpstreams`, `removalBlockers`): a targeted or tag-narrowed answer misses them.
  const isNarrowed = listing.id !== undefined || plan !== undefined || tag !== undefined;
  // A session's tree holds every wave it ever declared: those outside the listing from their folds.
  const isSessionTotal = origin !== undefined && listing.id === undefined && plan === undefined;
  const ended = isSessionTotal ? { shownIds: new Set(files.map((file) => file.declaration.id)), filter: { repo, tag } } : undefined;
  const window: TreeInput["window"] = listing.all === true ? { kind: "all" } : LISTED_WINDOW;

  const looks = lazy(async () => lookListed(files, isNarrowed ? (await listReadableWaves()).waves : chosen));
  const treeSource = lazy(async () => treeInput(await looks(), { origin, repo, ended, unreadable, window }));
  const runs = lazy(async (): Promise<RunsInput> => (asked.has("tree") ? treeSource() : runsInput(await looks(), { origin, ended, window })));
  const readAt = lazy(async () => {
    await runs();
    return new Date().toISOString();
  });
  const brainstorm = lazy(async () => {
    if (origin === undefined || listing.brief === true) return { brainstorm: null, unknown: [] };
    const look = asked.has("tree") ? (await treeSource()).brainstorm : await sessionBrainstormLook(origin);
    return look === null ? { brainstorm: null, unknown: [] } : readableBrainstorm(look);
  });
  const tree = async () => {
    const input = await treeSource();
    const { brainstorm: answer, unknown } = await brainstorm();
    return factoryTree({ ...input, brainstorm: answer === null ? null : input.brainstorm, unknown: namedOnce([...input.unknown, ...unknown]) }, await readAt());
  };
  const agents = lazy(async () => agentTable(await runs(), await readAt()));

  const builders: { [Part in WavesListPart]: () => Promise<WavesListParts[Part]> } = {
    waves: async () => (await looks()).map((look) => look.view),
    orchestrators: async () => orchestratorViews(await looks()),
    plans: async () => [...(await runs()).plans],
    tree,
    agents,
    brainstormRef: async () => (origin === undefined ? null : brainstormRefOf(origin)),
    brainstorm: async () => (await brainstorm()).brainstorm,
    workspaces: async () => [...(asked.has("tree") ? (await treeSource()).workspaces : await openWorkspaces(repo))],
    waveRows: async () => (await looks()).map((look) => waveListRow(look.view)),
    activeAgents: async () => (await agents()).rows.filter((agent) => agent.active),
    cost: async () => sessionCost(await runs()),
  };
  const parts = await Promise.all([...asked].map(async (part) => [part, await builders[part]()] as const));
  return { version: ANSWER_VERSIONS["waves.list"], ...Object.fromEntries(parts) };
}

/** The looks of `files`, a wave removed since the listing left out. `known`: every open wave among them. */
async function lookListed(files: readonly WaveFile[], known: readonly WaveFile[]): Promise<WaveLook[]> {
  const looks = await Promise.all(files.map((file) => lookWave(file.declaration.id, known).catch((error: unknown) => (error instanceof FactoryError && error.code === "not_found" ? null : Promise.reject(error)))));
  return looks.filter((look) => look !== null);
}

function waveListRow({ id, tag, repo, title, stage, reason, running, interrupted, attention, counts, origin, createdAt, usage, merge, reviews, tasks }: WaveView): WaveListRow {
  const endedAt = merge?.at ?? reviews.at(-1)?.at ?? null;
  return { id, tag, repo, title, stage, reason, running, interrupted, attention, counts, origin, createdAt, usage, endedAt, tasks: tasks.map((task) => ({ id: task.id, state: task.state })) };
}

/** What names the brainstorm of the session `origin`, without reading its logs. */
function brainstormRefOf(origin: string): WavesListParts["brainstormRef"] {
  const mark = brainstormSession(origin);
  const brainstorm = mark === null ? null : findBrainstorm(mark.repo);
  return brainstorm === null ? null : { repo: brainstorm.repo, store: brainstorm.store };
}

/** The brainstorm's answer; null, the wave in `unknown`, when a wave of its plans cannot be read: a plan judged without it could look finished. */
async function readableBrainstorm(look: BrainstormLook): Promise<{ brainstorm: BrainstormAnswer | null; unknown: Unknown[] }> {
  try {
    return { brainstorm: await brainstormAnswer(look), unknown: [] };
  } catch (error) {
    if (error instanceof UnreadableWave) return { brainstorm: null, unknown: [error.unknown] };
    throw error;
  }
}

/** The orchestrators of the waves `looks`, those before their first turn or without a plan left out. */
function orchestratorViews(looks: readonly WaveLook[]): OrchestratorView[] {
  return looks.flatMap(({ view, orchestrator }) => (orchestrator === null || view.plan === null ? [] : [orchestratorView(view, view.plan, orchestrator)]));
}

function orchestratorView({ id, tag }: WaveView, plan: string, { turns, summary, subject, questions, agent }: WaveOrchestrator): OrchestratorView {
  const { usage } = sessionPart(summary);
  const { context } = summary;
  const calls = turns.flatMap((turn) => turn.calls);
  return {
    wave: id,
    tag,
    plan,
    agent,
    usage,
    context,
    time: turnsTime(turns),
    doing: subject !== null && typeof subject === "object" ? { task: subject.task } : subject,
    contracts: calls.filter((call) => call.name === "contract_write").map((call) => ({ name: String(call.arguments.name), op: call.arguments.op })),
    tasks: calls.filter(isWavesAddCall).flatMap((call) => (call.arguments.tasks as Record<string, unknown>[]).map((task) => ({ key: String(task.key), title: String(task.title) }))),
    questions,
  };
}
