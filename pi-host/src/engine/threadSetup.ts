/**
 * Turn-start refresh (contract thread-config): before an engine call that can start a role thread's agent process,
 * the thread's place is resolved again; when its config version changed since the last applied one, the new
 * definition, model and thinking are applied. Without it a thread kept the setup of the day it was created.
 *
 * - Consumes: the backend's thread records (role and deviations, `ThreadRecords`); the tool server's bound-token
 *   state file (`tools/host.ts`, `{token, session, role, tools}` per token) to adopt a thread without record and to
 *   know its gigachad grant's tools; the place resolver (`roleDefinition.ts`); the fork's stored definitions
 *   (`forkDefinition.ts`); agent-factory's grants (`factoryGrants.ts`)
 * - Provides: `createThreadSetup`, whose `refresh` the engine bridge (`index.ts`) awaits before such a call;
 *   `configVersionStore`, the config version each thread last applied, which the bridge also sets at thread start
 *
 * Invariants:
 * - A thread without record is adopted only when it has a bound gigachad token: role from that token (the one its
 *   stored gigachad entry carries, else the last bound), deviations `{harness, model, thinking}` of the session now;
 *   a 409 means the backend created one meanwhile, which is read again. Without record and token: left untouched
 * - A running thread is skipped: a running turn is never changed
 * - An unchanged version does nothing else: no definition write, no `setModel`
 * - A changed version applies only when the resolved harness is the thread's (a thread's harness never changes); then
 *   the stored gigachad and factory MCP entries are kept unless their tools differ from the place's (or are unknown),
 *   in which case a fresh grant is bound before the write and revoked when the write fails; old tokens stay valid,
 *   so a running agent process keeps its tools. The definition is written only when it differs; `setModel` only when
 *   model or thinking differ (the preview pin replaces the resolved model). The version is stored after both
 * - `refresh` never rejects: a failure stores no version, is logged in full and gives the thread one notice until a
 *   refresh succeeds; the caller goes on with the stored definition. Refreshes of one thread run one after another
 * - The fork reads the stored definition when it starts the thread's agent process, so a running process is not
 *   disturbed; the engine's in-memory copy (`contextBreakdown`, `fork`) is not updated by the write
 * - Versions persist in their state file (written whole, temp file and rename); without one they live in memory
 */
import { readFile } from "node:fs/promises";
import type { Engine, McpServer, ModelId, ResolvedPlace, SessionId, SessionSummary } from "harness-bridge";
import type { ToolGrant, ToolServer } from "harness-bridge/tools";
import { isRecord } from "../json.ts";
import { FACTORY_SERVER, writeAtomically, type FactoryGrants } from "./factoryGrants.ts";
import { forkDefinition, isSameForkDefinition, type ForkDefinition, type ForkDefinitionStore } from "./forkDefinition.ts";
import { parseDeviations, placeSetup, resolveThreadPlace, type Deviations, type PlaceOptions, type ThreadConfig } from "./roleDefinition.ts";

const SETUP_NOTICE = "This thread's setup could not be refreshed: it runs with its previous setup.";
const BEARER_PREFIX = "Bearer ";

/** The backend's thread records (contract thread-config, internal routes). */
export type ThreadRecords = {
  /** The thread's record; undefined when it has none. */
  threadConfig(threadId: string): Promise<ThreadConfig | undefined>;
  /** Create the thread's record; false when one exists already. */
  createThreadConfig(threadId: string, config: ThreadConfig): Promise<boolean>;
};

/** The config version each thread last applied. */
export type ConfigVersions = {
  get(session: SessionId): Promise<string | undefined>;
  set(session: SessionId, version: string): Promise<void>;
  delete(session: SessionId): Promise<void>;
};

export type ThreadSetupOptions = {
  toolServer: ToolServer;
  /** The tool server's bound-token state file. */
  tokenStatePath: string;
  records: ThreadRecords;
  versions: ConfigVersions;
  definitions: ForkDefinitionStore;
  places: PlaceOptions;
  factoryGrants: FactoryGrants;
  /** The preview model pin: the model every model change names instead of the resolved one. */
  pinnedModel?: string;
};

export type ThreadSetup = {
  /** Apply `session`'s place when its config version changed; never rejects. */
  refresh(engine: Engine, session: SessionId): Promise<void>;
};

/** A token of the tool server's state file. */
type BoundToken = { token: string; session: string; role: string; tools: string[] };

/** What a refresh learned of the thread so far, each read at most once. */
type ThreadState = {
  session: SessionId;
  tokens: BoundToken[];
  summary(): Promise<SessionSummary>;
  stored(): Promise<ForkDefinition | undefined>;
};

export function createThreadSetup(options: ThreadSetupOptions): ThreadSetup {
  const queuedRefreshes = new Map<SessionId, Promise<void>>();
  const noticedSessions = new Set<SessionId>();

  async function refreshOrNotice(engine: Engine, session: SessionId): Promise<void> {
    try {
      await refreshThread(engine, session, options);
      noticedSessions.delete(session);
    } catch (error) {
      console.error(`pi-host: refreshing the setup of thread ${session} failed: ${error instanceof Error ? error.message : String(error)}`);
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
    tokens: (await readBoundTokens(options.tokenStatePath)).filter((bound) => bound.session === session),
    summary: once(() => engine.getSession(session)),
    stored: once(() => options.definitions.read(session)),
  };
  const config = await threadConfig(thread, options);
  if (config === undefined) return;
  const summary = await thread.summary();
  if (summary.status === "running") return;

  const place = await resolveThreadPlace(summary.workspace, config.role, parseDeviations(config.deviations), options.places);
  if (place.version === (await options.versions.get(session))) return;
  if (place.harness === summary.harness) {
    await applyDefinition(thread, summary, config.role, place, options);
    await applyModel(engine, summary, place, options.pinnedModel);
  } else {
    console.warn(`pi-host: thread ${session} runs on ${summary.harness}, its place now on ${place.harness}: its setup stays`);
  }
  await options.versions.set(session, place.version);
}

/** The thread's record, adopting a thread without one that has a bound gigachad token; undefined: leave it. */
async function threadConfig(thread: ThreadState, options: ThreadSetupOptions): Promise<ThreadConfig | undefined> {
  const recorded = await options.records.threadConfig(thread.session);
  if (recorded !== undefined || thread.tokens.length === 0) return recorded;

  const { harness, model, thinking } = await thread.summary();
  const deviations: Deviations = { harness, model, ...(thinking === null ? {} : { thinking }) };
  const adopted = { role: (await tokenOfThread(thread, options.toolServer)).role, deviations };
  if (await options.records.createThreadConfig(thread.session, adopted)) return adopted;
  const createdMeanwhile = await options.records.threadConfig(thread.session);
  if (createdMeanwhile === undefined) throw new Error(`the backend refused a record for ${thread.session} but has none`);
  return createdMeanwhile;
}

/** The thread's gigachad token: the one its stored gigachad entry carries, else the last bound to it. */
async function tokenOfThread(thread: ThreadState, toolServer: ToolServer): Promise<BoundToken> {
  const storedEntry = (await thread.stored())?.mcpServers.find((entry) => entry.name === toolServer.name);
  return thread.tokens.find((bound) => bound.token === bearerToken(storedEntry)) ?? thread.tokens.at(-1)!;
}

/** Store `place`'s definition when it differs from the stored one, keeping grants whose tools are unchanged. */
async function applyDefinition(
  thread: ThreadState,
  summary: SessionSummary,
  role: string,
  place: ResolvedPlace,
  options: ThreadSetupOptions,
): Promise<void> {
  const { toolServer, factoryGrants } = options;
  const setup = await placeSetup(place, toolServer);
  const stored = await thread.stored();
  const storedGigachadEntry = stored?.mcpServers.find((entry) => entry.name === toolServer.name);
  const storedFactoryEntry = stored?.mcpServers.find((entry) => entry.name === FACTORY_SERVER);
  const storedToken = thread.tokens.find((bound) => bound.token === bearerToken(storedGigachadEntry));
  const storedFactoryTools = storedFactoryEntry && (await factoryGrants.boundTools(storedFactoryEntry));
  const isGigachadGrantCurrent = storedToken !== undefined && isSameToolSet(storedToken.tools, setup.gigachadTools);
  const isFactoryGrantCurrent = storedFactoryTools !== undefined && isSameToolSet(storedFactoryTools, setup.factoryTools);

  const freshGrants: ToolGrant[] = [];
  /** The MCP entry of a fresh grant `issue` answers, bound to the thread. */
  async function freshEntry(issue: () => ToolGrant | Promise<ToolGrant>): Promise<McpServer> {
    const grant = await issue();
    freshGrants.push(grant);
    await grant.bind(thread.session);
    return grant.mcpServer;
  }
  try {
    // The factory grant first, as for a new thread: its CLI call may fail
    const factoryTools = setup.factoryTools;
    const factoryEntry =
      factoryTools === undefined
        ? undefined
        : isFactoryGrantCurrent
          ? storedFactoryEntry
          : await freshEntry(() => factoryGrants.issue({ role, tools: factoryTools }));
    const gigachadTools = setup.gigachadTools;
    const gigachadEntry =
      gigachadTools === undefined
        ? undefined
        : isGigachadGrantCurrent
          ? storedGigachadEntry
          : await freshEntry(() => toolServer.issue({ role, tools: gigachadTools }));
    const grantEntries = [gigachadEntry, factoryEntry].filter((entry) => entry !== undefined);
    const agent = { ...setup.agent, mcpServers: [...setup.agent.mcpServers, ...grantEntries] };
    const body = await forkDefinition(summary.harness, agent);
    if (stored !== undefined && isSameForkDefinition(stored, body)) return;
    await options.definitions.write(thread.session, body);
  } catch (error) {
    await Promise.allSettled(freshGrants.map((grant) => grant.revoke()));
    throw error;
  }
}

/** Switch the thread to `place`'s model and thinking where they differ from its own. */
async function applyModel(engine: Engine, summary: SessionSummary, place: ResolvedPlace, pinnedModel: string | undefined): Promise<void> {
  const model = (pinnedModel as ModelId | undefined) ?? place.model;
  const isModelChanged = model !== summary.model;
  const isThinkingChanged = place.thinking !== undefined && place.thinking !== summary.thinking;
  if (!isModelChanged && !isThinkingChanged) return;
  await engine.setModel(summary.id, { model, ...(place.thinking === undefined ? {} : { thinking: place.thinking }) });
}

/** Versions kept in `statePath`, read on first use and written whole after each change; in memory without one. */
export function configVersionStore(statePath?: string): ConfigVersions {
  let loaded: Promise<Map<string, string>> | undefined;
  let pendingWrite: Promise<void> = Promise.resolve();
  const versions = () => (loaded ??= statePath ? readVersions(statePath) : Promise.resolve(new Map()));

  async function change(update: (current: Map<string, string>) => void): Promise<void> {
    const current = await versions();
    update(current);
    if (statePath === undefined) return;
    const content = JSON.stringify(Object.fromEntries(current), null, 2);
    const write = pendingWrite.then(() => writeAtomically(statePath, content));
    pendingWrite = write.catch(() => undefined);
    await write;
  }

  return {
    get: async (session) => (await versions()).get(session),
    set: (session, version) => change((current) => current.set(session, version)),
    delete: (session) => change((current) => current.delete(session)),
  };
}

async function readVersions(statePath: string): Promise<Map<string, string>> {
  let content: string;
  try {
    content = await readFile(statePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return new Map();
    throw error;
  }
  const parsed: unknown = JSON.parse(content);
  const isVersionMap = isRecord(parsed) && Object.values(parsed).every((version) => typeof version === "string");
  if (!isVersionMap) throw new Error(`${statePath} is no map of thread config versions`);
  return new Map(Object.entries(parsed as Record<string, string>));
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

function bearerToken(entry: McpServer | undefined): string | undefined {
  const authorization = entry && "url" in entry ? entry.headers?.Authorization : undefined;
  return authorization?.startsWith(BEARER_PREFIX) ? authorization.slice(BEARER_PREFIX.length) : undefined;
}

/** The tool server's bound tokens; a missing state file holds none. */
async function readBoundTokens(statePath: string): Promise<BoundToken[]> {
  let content: string;
  try {
    content = await readFile(statePath, "utf8");
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === "ENOENT") return [];
    throw error;
  }
  const parsed: unknown = JSON.parse(content);
  if (!Array.isArray(parsed) || !parsed.every(isBoundToken)) throw new Error(`${statePath} is no list of bound tokens`);
  return parsed;
}

function isBoundToken(value: unknown): value is BoundToken {
  if (!isRecord(value)) return false;
  const isToolList = Array.isArray(value.tools) && value.tools.every((tool) => typeof tool === "string");
  return typeof value.token === "string" && typeof value.session === "string" && typeof value.role === "string" && isToolList;
}
