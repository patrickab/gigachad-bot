/**
 * Scouts: read-only explorers of a caller's working directory that write its repository's map (`repo-map` package) and report.
 * - A scout is a directory `scouts/<caller key>/<id>/` under the factory home; grouping by caller (a task, a wave or a
 *   session, or a plan) keeps a task's cost sum to its own scouts' files
 * - `scout.jsonl` holds one item, its declaration and state; a state edit is based on the item just read and a final
 *   state is never edited, so a runner's late `done` never undoes a cancel
 * - Its usage is its session's (found from its caller's agent records, read through `agentSessionEntries` and summed
 *   by `metrics.ts`): it holds a killed scout's calls too
 * - A scout is a detached job (`base/job.ts`, `scoutJob`) whose id is its directory: the job module holds and reads
 *   its runner's pid lock `<dir>/lock`, taken before the declaration exists, so a scout without a live holder is not starting
 * - Read what the answer needs: a caller that knows the session's usage takes `scoutFacts`, not `scoutView` (which parses
 *   the session); polls and counts read the lock before any record, as folders of ended scouts are never pruned
 * - `sendScout` takes its caller, plan, primary checkout and wave overrides from its caller (the scouts namespace finds
 *   them from pi-slots, task and wave records). Its store is the repository's map (`repoStoreName`), its `writes` the
 *   directories whose overview it may write; its file notes are not limited
 * - The declaration keeps no wave: the runner reads a task caller's wave from its task record for the scout's run facts
 * - A caller joins a queued or running scout of the same map on the same concern, answer and report form instead of
 *   starting one, whatever its plan
 * - The scout runs on its role's model: the wave's settings, else the repository's; the supervisor may pick mini, small or big (`scoutTier`)
 * - A scout's role is its type (`SUBAGENTS`, `subagents.ts`) and its row of the role table: an explainer has other tools
 *   and prompts, its own tier, and joins explainers only. The type's entry says which parameters it takes (`subagentParams`)
 * - Its parameters are stored whole in the column `params`. Records of older releases hold them in `questions`, `writes` and
 *   `length` instead: `storedParams` alone reads both forms, nothing else touches those columns
 * - A request may name a contract (`answer`): the scout then hands over a value of its schema beside the report,
 *   through its own version of `submit_report` (`reportContract`), and is done only with both
 * - A scout explores its caller's folder as it is, or a commit the request names, whatever that folder holds
 * - Imports only Bun, `node:` and plain plugin modules
 */
import { existsSync, realpathSync } from "node:fs";
import { mkdir, readdir, readFile } from "node:fs/promises";
import { basename, join, resolve } from "node:path";
import { repoStoreName } from "memory-store/repo-map";
import { git, snapshotCommit } from "../base/git.ts";
import { readJob, startJob, stopJob, type JobKind } from "../base/job.ts";
import { lockHeld } from "../base/lock.ts";
import { choice, json, line, lines, Log, record, StaleEdit, text, type Item } from "memory-store";
import type { Json } from "harness-bridge";
import { compile, obj, str, type Properties } from "harness-bridge/schema";
import { type AgentLaunch, FINAL_SCOUT_STATES, type ScoutState, type ScoutView as PublishedScoutView, THINKING_LEVELS, type Tier, TIERS, type Usage, type WaveOverrides } from "../answers.ts";
import { agentSessions, callerKey, readAgentRecords, type AgentCaller } from "./agent-runs.ts";
import { agentSessionEntries } from "./thread-transcript.ts";
import { runCommand } from "../base/run.ts";
import { factoryHome } from "../base/home.ts";
import { AGENT_CONTRACTS, SUBMIT_REPORT, type AgentContract, type SubmitReport } from "agent-definitions/contracts";
import { checkOf } from "./hand-over.ts";
import { loadSettings } from "../base/config.ts";
import { resolveSettings, roleTier } from "../base/settings.ts";
import type { RunnerEnv } from "../base/spawn.ts";
import { sessionUsage } from "./metrics.ts";
import { attemptUndo, byId, checked, errorText, FactoryError, ifMissing, oneLine, short } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";
import { SCOUT_LENGTHS, SUBAGENT_TYPES, SUBAGENTS, SUPERVISOR_SCOUT_TIERS, type SubagentParams, type SubagentTaskParams, type SubagentType } from "./subagents.ts";

export const SCOUT_LIMIT = 4;

export const checkSubmitReport = checkOf(SUBMIT_REPORT, ({ report }) => {
  if (report.trim() === "") throw new FactoryError("invalid", "report: a blank report says nothing, hand over what you found");
});

/** A scout's report, with the value of its named contract where its starter asked for one. */
export type ScoutReport = SubmitReport & { answer?: Json };

/** The `submit_report` a scout hands over with: the general one, or one that also takes an `answer` of the contract `answerContract`. */
export function reportContract(answerContract: string | null): AgentContract<ScoutReport> {
  if (answerContract === null) return SUBMIT_REPORT;
  const report = str({ description: "A short report beside `answer`, in the form your instructions and brief ask for; not blank. A program reads `answer` by itself: do not repeat it here" });
  const answer = { ...AGENT_CONTRACTS[answerContract]!.schema, description: "Your result, which a program reads by itself: put all of it here and do not repeat it in the report" };
  return { ...SUBMIT_REPORT, schema: obj({ report, answer }) as AgentContract<ScoutReport>["schema"] };
}

/** `path` as repo-map's DirectoryPath: no leading `./`, no trailing `/`; `.` is the root (""). */
export function directoryPath(path: string): string {
  const directory = path.trim().replace(/^(\.\/)+/, "").replace(/\/+$/, "");
  return directory === "." ? "" : directory;
}

// `import.meta.dirname`, not Bun's `import.meta.dir`: inside Pi the latter is not this directory.
export const SCOUT_RUNNER_PATH = join(import.meta.dirname, "scout-runner.ts");

/** Where the refs of the scouts' snapshots are: each is deleted when its scout ends. */
export const SCOUT_SNAPSHOT_REFS = "refs/factory/scouts/";

/** The ref that keeps the commit a scout's folder is made of alive while the scout runs. */
export function scoutSnapshotRef(id: string): string {
  return `${SCOUT_SNAPSHOT_REFS}${id}`;
}

/** The message of the commit that snapshots a scout's caller's folder. */
const folderSnapshotMessage = (id: string) => `chore: the folder of scout ${id}`;

/** Whether the scout's folder `root` holds the commit its request named rather than a snapshot of its caller's folder. */
export async function isAtNamedCommit(root: string, id: string): Promise<boolean> {
  const message = await git(runCommand, root, ["log", "-1", "--format=%s"]);
  return message !== folderSnapshotMessage(id);
}

/** A scout's parameters as read: those its type does not take have their default too. `writes`: the directories (`directoryPath`) whose overview it may write; scouts stored before hold map paths. */
export type ScoutParams = SubagentTaskParams & Required<Pick<SubagentTaskParams, "questions" | "writes" | "length">>;

export interface ScoutDeclaration {
  id: string;
  role: SubagentType;
  caller: AgentCaller;
  /** The primary checkout of `cwd`. */
  repo: string;
  /** The caller's working directory, whose state the scout explores unless its request named a commit. */
  cwd: string;
  concern: string;
  params: ScoutParams;
  /** The name of the contract its `answer` has, null when none was asked for. */
  answerContract: string | null;
  /** The map's store of `repo` (`repoStoreName`): the scout reads and writes it. */
  mapStore: string;
  /** The caller's plan store, null for a caller without a plan. */
  plan: string | null;
  /**
   * The commit its map tools read pages at and check writes against: the one its request named, else `cwd`'s checkout
   * with its uncommitted changes when the scout started (`mapSnapshot`), which git may prune after the scout's run.
   */
  commit: string;
  agent: AgentLaunch;
  createdAt: string;
}

/** A scout to be stored: a parameter not given is left out. */
export type NewScout = Omit<ScoutDeclaration, "params"> & { params: SubagentTaskParams };

/** A scout as this package answers it: clients of `answers.ts` read all but `answer`. */
export interface ScoutView extends PublishedScoutView {
  /** The form its starter asked the report in; absent: the report has the usual sections. */
  form?: string;
  /** The value of the contract its starter named, as the scout gave it; null before it is done and when none was asked for. */
  answer: Json | null;
}

export function scoutsDir(): string {
  return join(factoryHome(), "scouts");
}

export function scoutDir(caller: AgentCaller, id: string): string {
  return join(scoutsDir(), callerKey(caller), id);
}

/** The scout runner's pid lock. */
export function scoutLockPath(dir: string): string {
  return join(dir, "lock");
}

/** Where a done scout's runner leaves the `answer` it handed over. */
export function scoutAnswerPath(dir: string): string {
  return join(dir, "answer.json");
}

async function listNames(dir: string): Promise<string[]> {
  return (await ifMissing(readdir(dir), [])).sort();
}

export async function scoutDirs(caller?: AgentCaller): Promise<string[]> {
  const keys = caller === undefined ? await listNames(scoutsDir()) : [callerKey(caller)];
  const dirs: string[] = [];
  for (const key of keys) {
    for (const name of await listNames(join(scoutsDir(), key))) if (!name.includes(".")) dirs.push(join(scoutsDir(), key, name));
  }
  return dirs;
}

const fixed = { editable: false } as const;
const nullableLine = { editable: false, nullable: true } as const;

const scout = record("scout", {
  describe: "A scout: its declaration and state",
  fields: {
    role: choice(SUBAGENT_TYPES, { editable: false, initial: "scout" }),
    caller_kind: choice(["task", "wave", "session", "plan", "workspace", "planner"] as const, fixed),
    caller_id: line(nullableLine),
    repo: line(fixed),
    cwd: line(fixed),
    map_store: line(fixed),
    commit: line(fixed),
    created_at: line(fixed),
    plan: line(nullableLine),
    tier: choice(TIERS, fixed),
    model: line(fixed),
    thinking: choice(THINKING_LEVELS, nullableLine),
    concern: text(fixed),
    answer_contract: line(nullableLine),
    params: json<SubagentTaskParams>({ editable: false, nullable: true }),
    // The next three: read only where `params` is null (`storedParams`)
    questions: lines(fixed),
    writes: lines(fixed),
    length: choice(SCOUT_LENGTHS, { editable: false, initial: "normal" }),
    state: choice(["queued", "running", "done", "failed", "cancelled"] as const, fixed),
    error: text(nullableLine),
    running_since: line(nullableLine),
    ended_at: line(nullableLine),
  },
});

export function scoutLog(dir: string): Log<typeof scout.fields> {
  return new Log(scout, join(dir, "scout.jsonl"), {});
}

/** Who writes: the scout's runner and child carry its id, everyone else is the factory. */
function writer(): string {
  return process.env[AGENT_VALUE.scoutId] ? "scout" : "factory";
}

async function readScoutItem(dir: string): Promise<Item<typeof scout.fields>> {
  const [item] = await scoutLog(dir).state();
  if (item === undefined) throw new FactoryError("not_found", `no scout in ${dir}`);
  return item;
}

/** Stores the scout as queued in `dir`; refused where one is stored already. */
export async function writeScoutDeclaration(dir: string, declaration: NewScout): Promise<void> {
  await mkdir(dir, { recursive: true });
  const log = scoutLog(dir);
  if ((await log.state()).length > 0) throw new FactoryError("invalid", `scout ${declaration.id} exists in ${dir}`);
  const { caller, createdAt, params, agent, mapStore, answerContract, id: _id, ...rest } = declaration;
  const oneLineQuestions = params.questions?.map((question) => question.replace(/\s*\n\s*/g, " "));
  const written = oneLineQuestions === undefined ? params : { ...params, questions: oneLineQuestions };
  await log.add({ ...rest, map_store: mapStore, caller_kind: caller.kind, caller_id: caller.id, tier: agent.tier, model: agent.model, thinking: agent.thinking, created_at: createdAt, answer_contract: answerContract, params: written, state: "queued" }, writer());
}

/** The parameters of a stored scout, of either form of record. */
function storedParams({ params, questions, writes, length }: Item<typeof scout.fields>): ScoutParams {
  return { questions: [], writes: [], length: "normal", ...(params ?? { questions, writes, length }) };
}

function scoutDeclaration(dir: string, item: Item<typeof scout.fields>): ScoutDeclaration {
  return {
    id: basename(dir),
    // `initial` fills a field on write only: a scout stored without a role has none to read
    role: item.role ?? "scout",
    caller: { kind: item.caller_kind, id: item.caller_id },
    repo: item.repo,
    cwd: item.cwd,
    concern: item.concern,
    params: storedParams(item),
    // A scout stored before has no such field
    answerContract: item.answer_contract ?? null,
    mapStore: item.map_store,
    plan: item.plan,
    commit: item.commit,
    agent: { tier: item.tier, model: item.model, thinking: item.thinking },
    createdAt: item.created_at,
  };
}

/** Sets the scout's state unless it is final already; a stale read is read again. */
export async function recordScoutState(dir: string, state: ScoutState, error?: string): Promise<void> {
  const log = scoutLog(dir);
  for (;;) {
    const item = await readScoutItem(dir);
    if (FINAL_SCOUT_STATES.includes(item.state)) return;
    const now = new Date().toISOString();
    const isFirstRunning = state === "running" && item.running_since === null;
    const changes = {
      state,
      error: error ?? null,
      ...(isFirstRunning ? { running_since: now } : {}),
      ...(FINAL_SCOUT_STATES.includes(state) ? { ended_at: now } : {}),
    };
    try {
      await log.edit(item.id, changes, writer(), item.seq);
      return;
    } catch (caught) {
      if (!(caught instanceof StaleEdit)) throw caught;
    }
  }
}

export interface ScoutFold {
  state: ScoutState;
  error: string | null;
  /** When it began running, null before. */
  runningSince: string | null;
  /** When it reached its final state, null before. */
  endedAt: string | null;
}

type Scout = { declaration: ScoutDeclaration; fold: ScoutFold };

export async function readScout(dir: string): Promise<Scout> {
  const item = await readScoutItem(dir);
  const fold = { state: item.state, error: item.error, runningSince: item.running_since, endedAt: item.ended_at };
  return { declaration: scoutDeclaration(dir, item), fold };
}

/** Scouts as detached jobs: the id is the scout's directory; the job ends with a final scout state. */
export const scoutJob: JobKind<Scout> = {
  name: "scout",
  runner: SCOUT_RUNNER_PATH,
  files: (dir) => ({ lock: scoutLockPath(dir), log: join(dir, "runner.log") }),
  ids: (origin) => scoutDirs(origin === undefined ? undefined : { kind: "session", id: origin }),
  read: readScout,
  ended: (scout) => FINAL_SCOUT_STATES.includes(scout.fold.state),
  origin: ({ declaration }) => (declaration.caller.kind === "session" ? declaration.caller.id : null),
};

const written = record("written", {
  describe: "A map entry the scout wrote: an overview (path: its directory) or a file note (path: the file)",
  fields: { path: line({ editable: false }) },
});

/** The log of the scout's map writes, one item per accepted overview or note and per confirmed note path. */
export function writtenLog(dir: string): Log<typeof written.fields> {
  return new Log(written, join(dir, "written.jsonl"), {});
}

/** The directories and files the scout wrote, in add order, each once. */
export async function writtenPaths(dir: string): Promise<string[]> {
  const items = await writtenLog(dir).state();
  return [...new Set(items.map((item) => item.path))];
}

/** The unrounded usage of the scout's latest session (from its caller's agent records), null before it started one. */
async function readScoutUsage(declaration: Pick<ScoutDeclaration, "id" | "caller">): Promise<Usage | null> {
  const session = agentSessions(await readAgentRecords(declaration.caller), `scout:${declaration.id}`).at(-1);
  const entries = session === undefined ? [] : await agentSessionEntries(session);
  return entries.length === 0 ? null : sessionUsage(entries);
}

/**
 * The scout's view without its usage: reads the scout's own files, never its session. A done scout whose report cannot be
 * read says why in `error`, and still names the file while there is one.
 */
export async function scoutFacts(dir: string): Promise<Omit<ScoutView, "usage">> {
  const { record, state } = await readJob(scoutJob, dir);
  const { declaration, fold } = record;
  const { cwd: _cwd, params, answerContract, ...rest } = declaration;
  const reportPath = join(dir, "report.md");
  const isDone = fold.state === "done";
  let report: string | null = null;
  let reportFailure: string | null = null;
  if (isDone) {
    try {
      report = await readFile(reportPath, "utf8");
    } catch (error) {
      reportFailure = `its report cannot be read: ${oneLine(errorText(error))}`;
    }
  }
  const hasAnswer = isDone && answerContract !== null;
  const answer = hasAnswer ? (JSON.parse(await readFile(scoutAnswerPath(dir), "utf8")) as Json) : null;
  return {
    ...rest,
    ...params,
    state: fold.state,
    error: fold.error ?? reportFailure,
    running: state === "running",
    interrupted: state === "interrupted",
    runningSince: fold.runningSince,
    endedAt: fold.endedAt,
    report,
    reportPath: isDone && existsSync(reportPath) ? reportPath : null,
    answer,
    written: await writtenPaths(dir),
    contextHandle: `scout:${declaration.id}`,
  };
}

/** The scout's view; `usage.cost` in dollars, unrounded. */
export async function scoutView(dir: string): Promise<ScoutView> {
  const facts = await scoutFacts(dir);
  return { ...facts, usage: await readScoutUsage(facts) };
}

/** The scouts (of `caller`, default all) with a live runner that have not ended; only a held lock's record is read. */
export async function liveScouts(caller?: AgentCaller): Promise<{ dir: string; scout: Scout }[]> {
  const live: { dir: string; scout: Scout }[] = [];
  for (const dir of await scoutDirs(caller)) {
    if (!(await lockHeld(scoutLockPath(dir)))) continue;
    const scout = await readScout(dir).catch(() => undefined);
    if (scout !== undefined && !scoutJob.ended(scout)) live.push({ dir, scout });
  }
  return live;
}

/** How many of `caller`'s scouts run now: state `running` with a live runner. */
export async function runningScouts(caller: AgentCaller): Promise<number> {
  const live = await liveScouts(caller);
  return live.filter(({ scout }) => scout.fold.state === "running").length;
}

/** Cancels the scout in `dir` unless it ended: state `cancelled`, then its runner (and the child) stopped. */
export async function cancelScout(dir: string): Promise<void> {
  const { fold } = await readScout(dir);
  if (FINAL_SCOUT_STATES.includes(fold.state)) return;
  await recordScoutState(dir, "cancelled");
  await stopJob(scoutJob, dir);
}

/**
 * Cancels every scout of `caller` that has not ended (a cancelled task or wave), except those `isKept` holds for. One that
 * could not be cancelled keeps no other from it: it is logged and answered with its error, as it may still run and spend.
 */
export async function cancelScouts(caller: AgentCaller, isKept: (declaration: ScoutDeclaration) => boolean = () => false): Promise<string[]> {
  const cancel = async (dir: string) => {
    if (!isKept((await readScout(dir)).declaration)) await cancelScout(dir);
  };
  const failures: string[] = [];
  for (const dir of await scoutDirs(caller)) await attemptUndo(failures, `scout ${short(basename(dir))}`, () => cancel(dir));
  for (const failure of failures) console.error(`${new Date().toISOString()} cancelling ${failure}`);
  return failures;
}

/** Writes the scout's record (`queued`) under its lock and starts its runner; a runner that does not start records `failed`. Resolves with its directory. */
export async function startScout(declaration: NewScout, env: RunnerEnv = process.env): Promise<string> {
  const dir = scoutDir(declaration.caller, declaration.id);
  await startJob(scoutJob, dir, {
    env: { ...env, [AGENT_VALUE.scoutId]: declaration.id },
    cwd: import.meta.dirname,
    declare: () => writeScoutDeclaration(dir, declaration),
    discard: () => recordScoutState(dir, "failed", "its runner did not start"),
  });
  return dir;
}

/** A scout started for a plan, whoever started it. */
export type PlanScout = { id: string; role: SubagentType; caller: AgentCaller; concern: string; questions: string[]; state: ScoutState | "interrupted"; written: string[]; reportPath: string | null };

/** Every scout of `plan` (its store), oldest first. */
export async function planScouts(plan: string): Promise<PlanScout[]> {
  const scouts = await Promise.all((await scoutDirs()).map(async (dir) => ({ dir, plan: (await readScout(dir)).declaration.plan })));
  const ofPlan = scouts.filter((scout) => scout.plan === plan);
  const facts = await Promise.all(ofPlan.map(({ dir }) => scoutFacts(dir)));
  facts.sort((a, b) => a.createdAt.localeCompare(b.createdAt));
  return facts.map(({ id, role, caller, concern, questions, state, interrupted, written, reportPath }) => ({
    id,
    role,
    caller,
    concern,
    questions,
    state: interrupted ? "interrupted" : state,
    written,
    reportPath,
  }));
}

const SCOUT_WAIT_MS = 15 * 60_000;
const WAIT_POLL_MS = 200;

/** `path` with its symlinks resolved; as given (absolute) when it does not exist. */
export function realPath(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return resolve(path);
  }
}

/** The given parameters of a `scouts.start` call, null ones left out: refused where `type` does not take one or its value is wrong. */
export function subagentParams(type: SubagentType, given: Readonly<Record<string, unknown>> = {}): SubagentParams {
  const taken: Properties = SUBAGENTS[type].params;
  const params = Object.fromEntries(Object.entries(given).filter(([, value]) => value !== undefined && value !== null));
  const unknownNames = Object.keys(params).filter((name) => !Object.hasOwn(taken, name));
  if (unknownNames.length > 0) {
    const refused = unknownNames.map((name) => `params.${name}`).join(", ");
    throw new FactoryError("invalid", `scouts.start: unknown ${refused}; type ${type} takes the params ${Object.keys(taken).join(", ")}`);
  }
  // Checked below their key, so that a refusal names `params.<name>`
  const checkedCall = checked(compile(obj({ params: obj(taken) })), { params }, "scouts.start");
  return checkedCall.params as SubagentParams;
}

// DECISION GATE: Scout tier: the supervisor (a session caller) picks mini, small or big for a type that allows it (`mayPickTier`: a plain scout); a factory agent's scout and every explainer pick none and run on their role's tier
/** The tier `tier` a scout of `type` and a `caller` runs on; undefined: its role's. */
export function scoutTier(caller: AgentCaller["kind"], tier: unknown, type: SubagentType): Tier | undefined {
  if (tier === undefined) return undefined;
  if (!SUBAGENTS[type].mayPickTier) throw new FactoryError("refused", `type ${type} runs on the ${type} role's tier: give no tier`);
  if (caller !== "session") throw new FactoryError("refused", `a ${caller}'s ${type} runs on the ${type} role's tier: only the supervisor picks a tier`);
  if (!SUPERVISOR_SCOUT_TIERS.includes(tier as never)) throw new FactoryError("invalid", `scouts.start: tier must be one of ${SUPERVISOR_SCOUT_TIERS.join(", ")}`);
  return tier as Tier;
}

async function scoutAgent(repo: string, waveOverrides: WaveOverrides | null, role: SubagentType, tier: Tier | undefined): Promise<AgentLaunch> {
  const settings = resolveSettings([waveOverrides ?? (await loadSettings(repo))]);
  // DECISION GATE: Scout model: factory, the supervisor's tier, else the calling wave's overrides, else the repo's tier of the scout's role
  const launchTier = tier ?? roleTier(settings, role);
  return { tier: launchTier, model: settings.models[launchTier], thinking: null };
}

/** Waits until the scout in `dir` ended or was interrupted, 15 minutes at the latest. */
export async function waitForScout(dir: string, signal?: AbortSignal): Promise<{ scout: ScoutView; timedOut: boolean }> {
  const deadline = Date.now() + SCOUT_WAIT_MS;
  for (;;) {
    const { state } = await readJob(scoutJob, dir);
    if (state !== "running" || signal?.aborted) return { scout: await scoutView(dir), timedOut: false };
    if (Date.now() >= deadline) return { scout: await scoutView(dir), timedOut: true };
    await Bun.sleep(WAIT_POLL_MS);
  }
}

/** A concern compared as scouts are joined: trimmed, whitespace runs as one space, case ignored. */
const concernKey = (concern: string) => concern.trim().replace(/\s+/g, " ").toLowerCase();

/** The dir of a queued or running scout that answers `request` as it asks: same map, type, concern, answer and report form; null without one. */
async function runningScoutOn(mapStore: string, { type, task, answer, params }: ScoutRequest): Promise<string | null> {
  const key = concernKey(task);
  const answerContract = answer ?? null;
  const joinable = (await liveScouts()).find(
    ({ scout: { declaration } }) =>
      declaration.mapStore === mapStore &&
      declaration.role === type &&
      declaration.answerContract === answerContract &&
      declaration.params.form === params.form &&
      concernKey(declaration.concern) === key,
  );
  return joinable?.dir ?? null;
}

/**
 * `repo`: the primary checkout of `dir`. `waveOverrides`: the settings of the wave whose models it runs on, null: the repository's.
 * `params`: those the agent and its record are given; `writes` as given. `tier`: the supervisor's pick (`scoutTier`); absent: the role's.
 * `commit`: a commit of `repo` the scout explores instead of the state of `dir`. `answer`: the name of a contract in
 * `AGENT_CONTRACTS` whose value the scout hands over beside its report.
 */
export type ScoutRequest = {
  type: SubagentType;
  task: string;
  params: SubagentTaskParams;
  caller: AgentCaller;
  plan: string | null;
  repo: string;
  waveOverrides: WaveOverrides | null;
  dir: string;
  commit?: string;
  tier?: Tier;
  answer?: string;
};

/** The commit a scout's folder is made of and the one its map tools work at. */
type ScoutCommits = { folder: string; map: string };

/** Both the commit the request names, else snapshots of its `dir` as it is now. */
async function scoutCommits({ repo, dir, commit, caller }: ScoutRequest, id: string): Promise<ScoutCommits> {
  if (commit !== undefined) {
    const named = await git(runCommand, repo, ["rev-parse", "--verify", `${commit}^{commit}`]);
    return { folder: named, map: named };
  }
  await git(runCommand, dir, ["rev-parse", "HEAD"]).catch(() => {
    throw new FactoryError("refused", `${dir} has no commit to take the scout's snapshot on`);
  });
  // The toplevel, not `dir`: snapshotTree stages `.` relative to its root, so a subdir would miss files.
  const toplevel = await git(runCommand, dir, ["rev-parse", "--show-toplevel"]);
  const folder = await snapshotCommit(runCommand, toplevel, folderSnapshotMessage(id));
  return { folder, map: await mapSnapshot(caller, toplevel, folder) };
}

/**
 * The commit a scout's map tools work at: what the caller's own check of the map reads, so that an overview the scout
 * writes is current there. A task's check reads its folder's full snapshot (`folderSnapshot`), every other caller's
 * the files of its index as the working tree has them, which leaves untracked files out.
 */
async function mapSnapshot(caller: AgentCaller, toplevel: string, folderSnapshot: string): Promise<string> {
  if (caller.kind === "task") return folderSnapshot;
  return snapshotCommit(runCommand, toplevel, "chore: the tracked files of a scout's caller", { trackedOnly: true });
}

/** The scout for `request`: the one of its type and its repository's map working on the task (joined), else a new one. `dir`: the scout's directory. */
export async function sendScout(request: ScoutRequest, env?: RunnerEnv): Promise<{ dir: string; joined: boolean }> {
  const { repo, type, task, caller, plan, dir } = request;
  const answerContract = request.answer ?? null;
  if (answerContract !== null && !Object.hasOwn(AGENT_CONTRACTS, answerContract)) {
    throw new FactoryError("invalid", `scouts.start: unknown answer ${answerContract}; the contracts are ${Object.keys(AGENT_CONTRACTS).join(", ")}`);
  }
  const mapStore = await repoStoreName(repo);
  const joinedDir = await runningScoutOn(mapStore, request);
  if (joinedDir !== null) return { dir: joinedDir, joined: true };
  const writes = request.params.writes?.map(directoryPath);
  const params = writes === undefined ? request.params : { ...request.params, writes };
  const agent = await scoutAgent(repo, request.waveOverrides, type, request.tier);
  const id = crypto.randomUUID();
  const commits = await scoutCommits(request, id);
  const declaration = { id, role: type, caller, repo, cwd: dir, concern: task, params, answerContract, mapStore, plan, commit: commits.map, agent, createdAt: new Date().toISOString() };
  const ref = scoutSnapshotRef(id);
  await git(runCommand, repo, ["update-ref", ref, commits.folder]);
  try {
    return { dir: await startScout(declaration, env), joined: false };
  } catch (error) {
    await git(runCommand, repo, ["update-ref", "-d", ref]);
    throw new FactoryError("failed", `the scout did not start (${errorText(error)})`);
  }
}

/** The folder of the scout whose id is `id` or starts with it. */
export async function scoutDirOf(id: string): Promise<string> {
  return byId(await scoutDirs(), (dir) => dir.split("/").at(-1) ?? "", id, "scout");
}
