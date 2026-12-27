/**
 * The `spawn_subagent` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait. It
 * takes the call of the action, `{type, task, tier?, params?}`; a factory agent gives no `tier` and none of `CALL_PARAMS`.
 * - A coder's report is owed to it: `held` (its `agent_before_settle`) waits until every owed scout ended, so the
 *   coder's turn does not end before its scouts reported. A supervisor's report is a factory notice
 * - One report per scout: a waited call (`notices.claim`) and the notifier (`notices.pending`) claim the same key in
 *   the core, and the notifier skips the scouts a call waits for. The wait itself names no session, so `scouts.get`
 *   leaves the claim to the call. A joined scout's notice stays due to the session that started it
 * - Scouts are started and read through the CLI child (`callFactoryToolChild`, `factoryCall`), in the caller's cwd.
 *   A wait is one child (`scouts.get` with `wait`) per scout, ended by its abort signal
 * - The agent tool table (`agent-tools.ts`) builds a factory agent's tool from `FACTORY_AGENT_SPAWN_TOOL`,
 *   `describeFactoryAgentSpawnTool` and `spawnForFactoryAgent`; a supervisor's Pi session registers its own
 *   (`pi/spawn-subagent-tool.ts`)
 * - `RETIRED_SCOUT_TOOL` is the tool's form before subagents had types: orchestrator threads of an older release know
 *   only its name and arguments, which `callOfRetiredScout` turns into today's call
 */
import { obj, oneOf, opt, str } from "harness-bridge/schema";
import { present, scoutCard, scoutEndTitle } from "../views/cards.ts";
import { FINAL_SCOUT_STATES } from "../answers.ts";
import type { ScoutView } from "../agents/scouts.ts";
import { FactoryError, isRecord, short } from "../base/util.ts";
import { CALL_PARAMS, describeSubagentsOrFault, SPAWN_SUBAGENT_TOOL_NAME, SUBAGENT_START_PARAMS, SUBAGENT_TYPES, SUBAGENTS } from "../agents/subagents.ts";
import { callFactoryToolChild, factoryCall, factoryView } from "./factory-call.ts";

/** The custom message that carries a scout's report to a coder. */
export const SCOUT_REPORT_TYPE = "factory-scout";

const STOP_CHECK_MS = 200;

/** The scout once it ended; as it stands when `signal` aborts or after the 15 minutes `scouts.get` waits at most. */
async function waitForScoutEnd(id: string, cwd: string, signal: AbortSignal | undefined): Promise<ScoutView> {
  try {
    // Without `origin`: with it the action claims the report, which `claimReport` would take for the notifier's delivery.
    return (await factoryCall("scouts.get", { id, wait: true }, { cwd, signal })).scout;
  } catch (error) {
    if (!signal?.aborted) throw error;
    // An abort during the child's startup kills it before it can answer.
    return (await factoryCall("scouts.get", { id }, { cwd })).scout;
  }
}

/** Whether this call claimed the scout's report notice: false when the notifier delivered it already. */
const claimReport = async (id: string, { cwd, origin }: ScoutCaller) => (await factoryCall("notices.claim", { origin, scout: id }, { cwd, origin })).claimed;

/** Who calls the tool: the cwd the scout explores and the session its notices and joins are recorded for. */
export type ScoutCaller = { cwd: string; origin: string };
/** What the tool reads of a session's context. */
export type ScoutContext = { cwd: string; sessionManager: { getSessionId(): string } };
const callerOf = (ctx: ScoutContext): ScoutCaller => ({ cwd: ctx.cwd, origin: ctx.sessionManager.getSessionId() });

/** Whether the scout's report notice is due to the caller's session: false for a joined scout of somebody else. */
const isNoticeDueTo = ({ origin }: ScoutCaller, scout: ScoutView) => scout.caller.kind === "session" && scout.caller.id === origin;

type ScoutCallAnswer = { text: string; result: { scout: ScoutView; timedOut: boolean; joined: boolean } };

export interface ScoutToolOptions {
  /** Whether the session is a coder's: a task's own session. */
  isCoder(): boolean;
  /** Whether the coder's turn end waits for its scouts: its task is `running` (default: `isCoder`). */
  holds?(): boolean;
}

export interface ScoutTracker {
  /** One scout call, `{type, task, tier?, params?}`: the answer as text and the full view. */
  call(params: unknown, signal: AbortSignal | undefined, ctx: ScoutContext): Promise<ScoutCallAnswer>;
  /** `call` for a caller without a session context. */
  callAs(params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer>;
  /** Waits until every scout owed to the coder ended (or `stop` says so) and answers their reports, each once. */
  held(stop: () => boolean): Promise<ScoutReportDraft[]>;
  /** The scouts a supervisor's call waits for now: the notifier leaves them to the call. */
  waiting: ReadonlySet<string>;
}

export type ScoutReportDraft = { type: "custom_message"; customType: typeof SCOUT_REPORT_TYPE; content: string; display: true; details: { scout: string } };

export function scoutEnded(scout: ScoutView): boolean {
  return FINAL_SCOUT_STATES.includes(scout.state) || scout.interrupted;
}

/** `factory: scout <id> reported` (or how it ended) and its card's text. */
export function scoutReportText(scout: ScoutView): string {
  const title = scoutEndTitle(scout);
  return `factory: ${present(() => scoutCard(scout, title), title).text}`;
}

/** The agent's text of a `scouts.start` answer. */
const answerText = async (scout: ScoutView, timedOut: boolean, joined: boolean, cwd: string) => (await factoryView("scouts.start", {}, { scout, timedOut, joined }, cwd)).text;

/** The `params` of a call: null when they are no object, which the action refuses. */
function paramsOf(call: Record<string, unknown>): Record<string, unknown> | null {
  const params = call.params ?? {};
  return isRecord(params) ? params : null;
}

/** `call` with its `wait` set; `params` or a `wait` of the wrong form stay as given, for the action to refuse. */
function withWait(call: Record<string, unknown>, wait: boolean): Record<string, unknown> {
  const params = paramsOf(call);
  const isWrongForm = params === null || (params.wait !== undefined && typeof params.wait !== "boolean");
  return isWrongForm ? call : { ...call, params: { ...params, wait } };
}

export function createScoutTracker(options: ScoutToolOptions): ScoutTracker {
  /** The coder's scouts whose report it has not had, each with the cwd of the call that started it. */
  const owed = new Map<string, string>();
  const waiting = new Set<string>();

  const callAs = async (params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer> => {
    const { cwd } = caller;
    const call = isRecord(params) ? params : {};
    const coder = options.isCoder();
    const started = await callFactoryToolChild({
      params: { ...withWait(call, false), action: "scouts.start" },
      role: "supervisor",
      cwd,
      origin: caller.origin,
      signal,
    });
    const { scout, joined } = started.result as { scout: ScoutView; joined: boolean };
    const holds = coder && (options.holds?.() ?? true);
    const later = holds ? "its report arrives as a message before your turn ends" : coder ? "read its report with scouts.get" : "its report arrives as a factory report";
    if (holds) owed.set(scout.id, cwd);
    if (paramsOf(call)?.wait !== true) return { text: `${await answerText(scout, false, joined, cwd)}\n${later}`, result: { scout, timedOut: false, joined } };
    if (!coder) waiting.add(scout.id);
    let view: ScoutView;
    try {
      view = await waitForScoutEnd(scout.id, cwd, signal);
    } finally {
      waiting.delete(scout.id);
    }
    if (!scoutEnded(view)) return { text: `${await answerText(view, true, joined, cwd)}\n${later}`, result: { scout: view, timedOut: true, joined } };
    if (coder) owed.delete(view.id);
    // The notifier may have claimed it before this call waited for it: then it was delivered there.
    else if (isNoticeDueTo(caller, view) && !(await claimReport(view.id, caller))) {
      return { text: `scout ${short(view.id)} ${view.state}: its report arrived as a factory report`, result: { scout: view, timedOut: false, joined } };
    }
    return { text: await answerText(view, false, joined, cwd), result: { scout: view, timedOut: false, joined } };
  };

  return {
    waiting,
    callAs,
    call: (params, signal, ctx) => callAs(params, signal, callerOf(ctx)),

    async held(stop) {
      const drafts: ScoutReportDraft[] = [];
      const stopped = new AbortController();
      const isStopped = () => {
        if (stop()) stopped.abort();
        return stopped.signal.aborted;
      };
      const collectReport = async (id: string, cwd: string) => {
        const scout = await waitForScoutEnd(id, cwd, stopped.signal).catch(() => undefined);
        // A scout whose record is gone reports nothing more.
        if (scout !== undefined && !scoutEnded(scout)) return;
        if (!owed.delete(id) || scout === undefined) return;
        drafts.push({ type: "custom_message", customType: SCOUT_REPORT_TYPE, content: scoutReportText(scout), display: true, details: { scout: id } });
      };
      const stopCheck = setInterval(isStopped, STOP_CHECK_MS);
      try {
        // Again for a scout that outlasts one wait.
        while (owed.size > 0 && !isStopped()) await Promise.all([...owed].map(([id, cwd]) => collectReport(id, cwd)));
      } finally {
        clearInterval(stopCheck);
      }
      return drafts;
    },
  };
}

const { tier: _tier, ...FACTORY_AGENT_PARAMS } = SUBAGENT_START_PARAMS;

/** The tool of a factory agent: it always waits, and the subagent explores the agent's own folder on its type's tier. */
export const FACTORY_AGENT_SPAWN_TOOL = {
  name: SPAWN_SUBAGENT_TOOL_NAME,
  label: "Subagent",
  promptSnippet: "Give a read-only agent one task and wait for its report",
  parameters: obj(FACTORY_AGENT_PARAMS),
};

/** Names a faulty definition instead of failing: a thread lists its tools as a whole. */
export const describeFactoryAgentSpawnTool = (): string =>
  `Give a read-only agent one task in your folder; the call waits for its report, 15 minutes at the latest.\n${describeSubagentsOrFault(CALL_PARAMS)}`;

const { questions, length, writes } = SUBAGENTS.scout.params;
const RETIRED_SCOUT_PARAMS = { questions, length, writes };

export const RETIRED_SCOUT_TOOL = {
  name: "scout",
  label: "Scout",
  description: "Send a read-only scout into your folder: it answers a concern (and questions); the call waits for its report, 15 minutes at the latest.",
  promptSnippet: "Ask a read-only scout about the code and wait for its report",
  parameters: obj({
    concern: str({ description: "What the scout finds out" }),
    role: opt(oneOf(SUBAGENT_TYPES, { description: "scout (default) or explainer, which checks and explains what its concern gives it" })),
    ...RETIRED_SCOUT_PARAMS,
  }),
};

/** Today's call for the arguments of the retired `scout` tool; those its type does not take never had an effect and are left out. */
export function callOfRetiredScout({ concern, role, ...given }: Record<string, unknown>): Record<string, unknown> {
  const type = SUBAGENT_TYPES.find((name) => name === (role ?? "scout"));
  const hasNoEffect = (name: string) => type !== undefined && Object.hasOwn(RETIRED_SCOUT_PARAMS, name) && !Object.hasOwn(SUBAGENTS[type].params, name);
  const params = Object.fromEntries(Object.entries(given).filter(([name]) => !hasNoEffect(name)));
  return { type: type ?? role, task: concern, params };
}

// Instead of where its report would arrive: a factory agent cannot read it later.
const LATE_REPORT = "its report did not arrive in time: go on without it";

/** A factory agent's call through `tracker`: it waits, and a report that is late is given up. */
export async function spawnForFactoryAgent(tracker: ScoutTracker, params: unknown, signal: AbortSignal | undefined, caller: ScoutCaller): Promise<ScoutCallAnswer> {
  const call = isRecord(params) ? params : {};
  const callParams = Object.keys(paramsOf(call) ?? {}).filter((name) => Object.hasOwn(CALL_PARAMS, name));
  const refused = [...(Object.hasOwn(call, "tier") ? ["tier"] : []), ...callParams.map((name) => `params.${name}`)];
  if (refused.length > 0) {
    throw new FactoryError("invalid", `give no ${refused.join(", ")}: a factory agent waits for the report of a subagent that runs in its own folder on the tier of its type`);
  }
  const answer = await tracker.callAs(withWait(call, true), signal, caller);
  const { scout, timedOut, joined } = answer.result;
  if (!timedOut) return answer;
  return { text: `${await answerText(scout, true, joined, caller.cwd)}\n${LATE_REPORT}`, result: answer.result };
}
