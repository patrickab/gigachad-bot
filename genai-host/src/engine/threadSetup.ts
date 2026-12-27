/**
 * Turn-start refresh (contract thread-config): before an engine call that can start a role thread's agent process,
 * the thread's place is resolved again; when its config version changed since the last applied one, the new
 * definition, model and thinking are applied. Without it a thread kept the setup of the day it was created. What the
 * version covers, among it copied agent dir files and the skills in listed folders: `roleDefinition.ts`.
 *
 * - Consumes: the backend's thread records (role, deviations and agent, `ThreadRecords`) over its internal routes; the tool server's
 *   `latestGrant`, to adopt a thread without record and to keep its gigachad grant; the place resolver (`roleDefinition.ts`); agent-factory's grants and
 *   their recorded MCP entries (`factoryGrants.ts`); `Engine.setAgent`, the only way a definition reaches the engine
 * - Provides: `createThreadSetup`, whose `refresh` the engine bridge (`index.ts`) awaits before such a call;
 *   `configVersionStore`, the config version each thread last applied, which the bridge also sets at thread start;
 *   `backendThreadRecords`, the records over the backend's request function (`../tools/backend.ts`);
 *   `runnableThinking`, the one rule for the thinking level under the preview model pin, here and in the bridge
 *
 * Invariants:
 * - genai-host never reads a definition back from the engine: the thread's grants are the last gigachad grant bound to
 *   it (`latestGrant`) and the last factory grant recorded with its entry (`factoryGrants.ts`)
 * - A thread without record is adopted only when it has a bound gigachad grant: role from the last bound one,
 *   deviations `{harness, model, thinking}` of the session now; a 409 means the backend created one meanwhile, which
 *   is read again. Without record and grant: left untouched
 * - A running thread is skipped: a running turn is never changed
 * - An unchanged version does nothing else: no `setAgent`, no `setModel`
 * - A changed version applies only when the resolved harness is the thread's (a thread's harness never changes); then
 *   the bound gigachad and factory grants are kept unless their tools differ from the place's (or are unknown), in
 *   which case a fresh grant is bound before `setAgent` and revoked when it fails; old tokens stay valid, so a running
 *   agent process keeps its tools. Factory grants are looked up and bound with the thread's Pi session id (its
 *   summary's `harnessSessionId`, contract factory-pi-engine), so a moved thread's grant recorded without it is renewed. `setModel` only when model or thinking differ (the preview pin replaces the
 *   resolved model, `runnableThinking` the level it lacks). The version is stored after both
 * - `refresh` never rejects: a failure stores no version, is logged in full and gives the thread one notice until a
 *   refresh succeeds; the caller goes on with the thread's previous definition. Refreshes of one thread run one after
 *   another
 * - A thread's agent is read again like its files; one that is gone or broken is such a failure
 * - `setAgent` applies from the thread's next agent process start, so a running process is not disturbed
 * - Versions persist in their state file (a `jsonFileRecord` of `../json.ts`); without one they live in memory
 */
import type { AgentRegistry, Engine, McpServer, ModelId, ResolvedPlace, SessionId, SessionSummary, ThinkingLevel } from "harness-bridge";
import type { BoundGrant, RunningToolServer } from "harness-bridge/tools";
import type { PreviewPin } from "../gateway/previewModel.ts";
import { isRecord, jsonFileRecord } from "../json.ts";
import { BackendError, threadPath, type BackendRequest } from "../tools/backend.ts";
import { recordedAgent } from "./agents.ts";
import type { FactoryGrants, ThreadGrant } from "./factoryGrants.ts";
import { parseDeviations, placeSetup, resolveThreadPlace, type Deviations, type PlaceOptions, type ThreadConfig } from "./roleDefinition.ts";

const SETUP_NOTICE = "This thread's setup could not be refreshed: it runs with its previous setup.";
const THINKING_LEVELS_ASCENDING: readonly ThinkingLevel[] = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
const HTTP_NOT_FOUND = 404;
const HTTP_CONFLICT = 409;
/** Every thread start and turn waits for this lookup. */
const PLUGIN_LOOKUP_TIMEOUT_MS = 3000;

/** The backend's thread records (contract thread-config, internal routes). */
export type ThreadRecords = {
  /** The thread's record; undefined when it has none. */
  threadConfig(threadId: string): Promise<ThreadConfig | undefined>;
  /** Create the thread's record; false when one exists already. */
  createThreadConfig(threadId: string, config: ThreadConfig): Promise<boolean>;
  /** Whether the project `workspace` belongs to has a gigachad plugin. */
  hasPlugins(workspace: string): Promise<boolean>;
};

export function backendThreadRecords(requestBackend: BackendRequest): ThreadRecords {
  return {
    async threadConfig(threadId) {
      try {
        return await requestBackend<ThreadConfig>("GET", threadPath(threadId, "config"));
      } catch (error) {
        if (error instanceof BackendError && error.status === HTTP_NOT_FOUND) return undefined;
        throw error;
      }
    },
    async createThreadConfig(threadId, config) {
      try {
        await requestBackend("POST", threadPath(threadId, "config"), { body: config });
        return true;
      } catch (error) {
        if (error instanceof BackendError && error.status === HTTP_CONFLICT) return false;
        throw error;
      }
    },
    async hasPlugins(workspace) {
      const path = `/plugins?${new URLSearchParams({ workspace })}`;
      const signal = AbortSignal.timeout(PLUGIN_LOOKUP_TIMEOUT_MS);
      const { plugins } = await requestBackend<{ plugins: unknown[] }>("GET", path, { signal });
      return plugins.length > 0;
    },
  };
}

/** The config version each thread last applied. */
export type ConfigVersions = {
  get(session: SessionId): Promise<string | undefined>;
  set(session: SessionId, version: string): Promise<void>;
  delete(session: SessionId): Promise<void>;
};

export type ThreadSetupOptions = {
  toolServer: RunningToolServer;
  records: ThreadRecords;
  versions: ConfigVersions;
  places: PlaceOptions;
  agents: AgentRegistry;
  factoryGrants: FactoryGrants;
  /** The preview model pin, which decides the model a model change names in place of the resolved one. */
  previewPin?: PreviewPin;
};

export type ThreadSetup = {
  /** Apply `session`'s place when its config version changed; never rejects. */
  refresh(engine: Engine, session: SessionId): Promise<void>;
};

/** What a refresh learned of the thread so far; `summary` is read at most once. */
type ThreadState = {
  session: SessionId;
  /** The gigachad grant last bound to the thread. */
  gigachadGrant: BoundGrant | undefined;
  summary(): Promise<SessionSummary>;
};

export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup {
  const queuedRefreshes = new Map<SessionId, Promise<void>>();
  const noticedSessions = new Set<SessionId>();

  async function refreshOrNotice(engine: Engine, session: SessionId): Promise<void> {
    try {
      await refreshThread(engine, session, options);
      noticedSessions.delete(session);
    } catch (error) {
      console.error(`genai-host: refreshing the setup of thread ${session} failed: ${error instanceof Error ? error.message : String(error)}`);
      if (noticedSessions.has(session)) return;
      noticedSessions.add(session);
      options.toolServer.notice(session, { level: "warning", text: SETUP_NOTICE });
    }
  }

  return {
    refresh(engine, session) {
      const previous = queuedRefreshes.get(session) ?? Promise.resolve();
      const refreshed = previous.then(() => refreshOrNotice(engine, session));
      queuedRefreshes.set(session, refreshed);
      void refreshed.then(() => {
        if (queuedRefreshes.get(session) === refreshed) queuedRefreshes.delete(session);
      });
      return refreshed;
    },
  };
}

async function refreshThread(engine: Engine, session: SessionId, options: ThreadSetupOptions): Promise<void> {
  const thread: ThreadState = {
    session,
    gigachadGrant: options.toolServer.latestGrant(session),
    summary: once(() => engine.getSession(session)),
  };
  const config = await threadConfig(thread, options);
  if (config === undefined) return;
  const summary = await thread.summary();
  if (summary.status === "running") return;

  const ref = recordedAgent(config.agent);
  const agent = ref && { ref, registry: options.agents };
  const place = await resolveThreadPlace(summary.workspace, config.role, parseDeviations(config.deviations), options.places, agent);
  if (place.version === (await options.versions.get(session))) return;
  if (place.harness === summary.harness) {
    await applyDefinition(engine, thread, config.role, place, options);
    await applyModel(engine, summary, place, options.previewPin);
  } else {
    console.warn(`genai-host: thread ${session} runs on ${summary.harness}, its place now on ${place.harness}: its setup stays`);
  }
  await options.versions.set(session, place.version);
}

/** The thread's record, adopting a thread without one that has a bound gigachad grant; undefined: leave it. */
async function threadConfig(thread: ThreadState, options: ThreadSetupOptions): Promise<ThreadConfig | undefined> {
  const recorded = await options.records.threadConfig(thread.session);
  if (recorded !== undefined || thread.gigachadGrant === undefined) return recorded;

  const { harness, model, thinking } = await thread.summary();
  const deviations: Deviations = { harness, model, ...(thinking === null ? {} : { thinking }) };
  const adopted = { role: thread.gigachadGrant.role, deviations };
  if (await options.records.createThreadConfig(thread.session, adopted)) return adopted;
  const createdMeanwhile = await options.records.threadConfig(thread.session);
  if (createdMeanwhile === undefined) throw new Error(`the backend refused a record for ${thread.session} but has none`);
  return createdMeanwhile;
}

/** Give the thread `place`'s definition through `setAgent`, keeping its bound grants whose tools are unchanged. */
async function applyDefinition(
  engine: Engine,
  thread: ThreadState,
  role: string,
  place: ResolvedPlace,
  options: ThreadSetupOptions,
): Promise<void> {
  const { toolServer, factoryGrants } = options;
  const setup = await placeSetup(place, toolServer);
  const boundGigachadGrant = thread.gigachadGrant;
  const engineSession = (await thread.summary()).harnessSessionId as SessionId | undefined;
  const boundFactoryGrant = await factoryGrants.latestBound(thread.session, engineSession);
  const isGigachadGrantCurrent = boundGigachadGrant !== undefined && isSameToolSet(boundGigachadGrant.tools, setup.gigachadTools);
  const isFactoryGrantCurrent = boundFactoryGrant !== undefined && isSameToolSet(boundFactoryGrant.tools, setup.factoryTools);

  const freshGrants: ThreadGrant[] = [];
  /** The MCP entry of a fresh grant `issue` answers, bound to the thread. */
  async function freshEntry(issue: () => ThreadGrant | Promise<ThreadGrant>): Promise<McpServer> {
    const grant = await issue();
    freshGrants.push(grant);
    await grant.bind(thread.session, engineSession);
    return grant.mcpServer;
  }
  try {
    // The factory grant first, as for a new thread: its CLI call may fail
    const factoryTools = setup.factoryTools;
    const factoryEntry =
      factoryTools === undefined
        ? undefined
        : isFactoryGrantCurrent
          ? boundFactoryGrant.mcpServer
          : await freshEntry(() => factoryGrants.issue({ role, tools: factoryTools }));
    const gigachadTools = setup.gigachadTools;
    const gigachadEntry =
      gigachadTools === undefined
        ? undefined
        : isGigachadGrantCurrent
          ? boundGigachadGrant.mcpServer
          : await freshEntry(() => toolServer.issue({ role, tools: gigachadTools }));
    const grantEntries = [gigachadEntry, factoryEntry].filter((entry) => entry !== undefined);
    const agent = { ...setup.agent, mcpServers: [...setup.agent.mcpServers, ...grantEntries] };
    await engine.setAgent(thread.session, agent);
  } catch (error) {
    await Promise.allSettled(freshGrants.map((grant) => grant.revoke()));
    throw error;
  }
}

/** Switch the thread to `place`'s model and thinking where they differ from its own. */
async function applyModel(engine: Engine, summary: SessionSummary, place: ResolvedPlace, pin: PreviewPin | undefined): Promise<void> {
  const model = pin ? ((await pin.runs(place.model)) as ModelId) : place.model;
  const thinking = pin ? await runnableThinking(engine, model, place.thinking) : place.thinking;
  const isModelChanged = model !== summary.model;
  const isThinkingChanged = thinking !== undefined && thinking !== summary.thinking;
  if (!isModelChanged && !isThinkingChanged) return;
  await engine.setModel(summary.id, { model, ...(thinking === undefined ? {} : { thinking }) });
}

/**
 * The thinking level to ask of the engine in place of `thinking` for a thread on `modelId` under the preview model pin.
 *
 * - A level the model lacks becomes its nearest one, the lower of two equally near; undefined when it has none
 * - For a model or level the engine does not know, `thinking` stays: the engine judges it
 */
export async function runnableThinking(
  engine: Engine,
  modelId: string,
  thinking: ThinkingLevel | undefined,
): Promise<ThinkingLevel | undefined> {
  if (thinking === undefined || !THINKING_LEVELS_ASCENDING.includes(thinking)) return thinking;
  const models = (await engine.harnesses()).flatMap((harness) => harness.models);
  const model = models.find((candidate) => candidate.id === modelId);
  if (model === undefined) return thinking;

  const requestedRank = THINKING_LEVELS_ASCENDING.indexOf(thinking);
  const distance = (level: ThinkingLevel) => Math.abs(THINKING_LEVELS_ASCENDING.indexOf(level) - requestedRank);
  const supportedLevels = THINKING_LEVELS_ASCENDING.filter((level) => model.thinkingLevels.includes(level));
  return supportedLevels.sort((left, right) => distance(left) - distance(right))[0];
}

/** Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. */
export function configVersionStore(statePath?: string): ConfigVersions {
  const versions = jsonFileRecord<Map<string, string>>(statePath, {
    empty: () => new Map(),
    fromJson(json, path) {
      const isVersionMap = isRecord(json) && Object.values(json).every((version) => typeof version === "string");
      if (!isVersionMap) throw new Error(`${path} is no map of thread config versions`);
      return new Map(Object.entries(json as Record<string, string>));
    },
    toJson: (current) => Object.fromEntries(current),
  });

  return {
    get: async (session) => (await versions.value()).get(session),
    set: (session, version) => versions.change((current) => current.set(session, version)),
    delete: (session) => versions.change((current) => current.delete(session)),
  };
}

/** `read` called on first use only, its answer kept. */
function once<T>(read: () => Promise<T>): () => Promise<T> {
  let answer: Promise<T> | undefined;
  return () => (answer ??= read());
}

/** Whether a grant on `granted` serves exactly the tools a place lists; a place listing none needs no grant. */
function isSameToolSet(granted: readonly string[], listed: readonly string[] | undefined): boolean {
  if (listed === undefined) return true;
  const grantedTools = new Set(granted);
  const listedTools = new Set(listed);
  return grantedTools.size === listedTools.size && [...listedTools].every((tool) => grantedTools.has(tool));
}
