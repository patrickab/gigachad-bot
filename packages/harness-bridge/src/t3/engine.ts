// The `Engine` on the t3 fork: each operation as calls on one wire connection, failures as `EngineError`.
// - A session is a fork thread, launched in a project for its workspace (one project per workspace root,
//   reused when it exists) with strategy `existing_worktree`, so the thread keeps the workspace path verbatim
// - `createSession` answers only once the fork has recorded the thread's workspace: the launch answers before its
//   background preparation, whose `thread.metadata.update` (branch and path, also for a non-git folder) moves
//   `updatedAt` once more. Seen as `updatedAt` past `createdAt` in the thread's snapshot, or as the thread's
//   `thread.metadata-updated` event after it
// - A preparation that fails before that update leaves the turn item `turn-item:launch:<commandId>:preparation-failed`
//   (type `error`, `runId: null`) in the stream instead; createSession rejects `invalid_input` with its message.
//   Trap: a failure after the update (a synchronous setup script) shows only as that item on the resolved session,
//   since the fork marks no successful end of a run-less `existing_worktree` preparation
// - The agent definition is translated (and refused when the harness cannot apply it) before anything is sent, then
//   PUT for the client-chosen thread id before the launch; `definitions` remembers it (with the session's tool gate)
//   for a later `fork`, `contextBreakdown` and `setAgent`
// - A turn is a fork run; `awaitTurn` follows the run named by the `TurnId`
// - Operation groups live in modules of their own, each called with the wire and the operation's arguments:
//   `turnControl.ts`, `events.ts`, `transcript.ts`, `sessionListing.ts`, `nativeImport.ts`, `checkpoints.ts`,
//   `contextUsage.ts`, `modelSelection.ts`, `commands.ts`, `dialogs.ts`, `sessionDeletion.ts`, `usage.ts`, `browser.ts`,
//   `statusItems.ts`, `contextEdits.ts`, `pendingMessages.ts`, `removeTurn.ts`, `contextBreakdown.ts`, `runHooks.ts`,
//   `injectedContext.ts`; `setAgent` delegates to `sessionSetup.ts`, which declares no capability
// - Run hooks are kept per engine (= per connection) in `runHooks.ts`'s registry: `createSession` checks them before
//   anything is sent, launches a session with `beforeTool` gated (its agent and runtime mode from `runHooks.ts`) and
//   registers them once the session exists, `deleteSession` and `close` end them
// - `projectFor` is the one way a session's project is found or created; `importNative` is handed it and
//   `definitions` too, so an imported session's definition is stored as a created one's
// - The engine's capabilities are the union of the groups' `CAPABILITIES`. `capabilitiesOfHarness` is the one
//   per-harness declaration: a bare harness declares them all except those its conformance run has not proven
//   (the union of the groups' `UNPROVEN_CAPABILITIES_BY_HARNESS` for it), every other harness none, since no
//   session can be created on it. A group declares its capabilities in its own module; this file is not edited for it.
//   `harnesses()` lists it, and an operation group handed it rejects `unsupported` on a session whose harness lacks
//   a capability the call uses (`turnControl.ts`'s `send`, `nativeImport.ts`'s `importNative` and `resyncNative`)
// - `answerSecret` rejects `unsupported` here
// Works with `wire.ts` (transport), `mapping.ts` (shapes), `threadRuns.ts` (following runs),
// `agentDefinition.ts` (what a definition may be) and `errors.ts`.
import { isAbsolute } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type Checkpoint,
  type CheckpointId,
  type ContextBreakdown,
  type ContextUsage,
  type Cursor,
  type DialogAnswer,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type FileDiff,
  type Harness,
  type HarnessCommand,
  type HarnessId,
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type ModelId,
  type Page,
  type PendingMessage,
  type ResyncResult,
  type RunHooks,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageMeter,
} from "harness-bridge";

import { isBareHarness, ThreadDefinitions, translateDefinition } from "./agentDefinition";
import * as browserGroup from "./browser";
import * as checkpointGroup from "./checkpoints";
import * as commandGroup from "./commands";
import * as contextBreakdownGroup from "./contextBreakdown";
import * as contextEditGroup from "./contextEdits";
import * as contextUsageGroup from "./contextUsage";
import * as dialogGroup from "./dialogs";
import { translatingWireErrors, unsupported } from "./errors";
import * as eventGroup from "./events";
import * as injectedContextGroup from "./injectedContext";
import { decodeTurnId, projectionSummary, toHarness, turnResultOf } from "./mapping";
import * as modelSelectionGroup from "./modelSelection";
import * as nativeImportGroup from "./nativeImport";
import * as pendingMessageGroup from "./pendingMessages";
import * as removeTurnGroup from "./removeTurn";
import * as runHookGroup from "./runHooks";
import * as sessionDeletionGroup from "./sessionDeletion";
import * as sessionListingGroup from "./sessionListing";
import * as sessionSetup from "./sessionSetup";
import * as statusItemGroup from "./statusItems";
import { subscribeThread, watchThreadRuns } from "./threadRuns";
import * as transcriptGroup from "./transcript";
import * as turnControlGroup from "./turnControl";
import type { UnprovenCapabilitiesByHarness } from "./turnControl";
import * as usageGroup from "./usage";
import type { Wire } from "./wire";
import { SUMMARY_FIELDS, type T3Project, type T3Provider, type T3ShellSnapshot, type T3ThreadProjection, type T3ThreadStreamItem } from "./wireTypes";

/** The fork's placeholder of an untitled thread: the first message's `titleSeed` replaces it and starts title generation. */
const DEFAULT_SESSION_TITLE = "New thread";
/** The fork's event for the launch's workspace update (and any later metadata update) of a thread. */
const WORKSPACE_RECORDED_EVENT = "thread.metadata-updated";
const TURN_ITEM_EVENT = "turn-item.updated";
const PREPARATION_FAILED_ITEM_ID_SUFFIX = ":preparation-failed";

/** A turn item as far as the launch wait reads it: the fork's failed-preparation item carries a `failure`. */
type LaunchTurnItem = { id: string; type: string; runId: string | null; failure?: { message: string } };

/** The turn items a stream value carries: a snapshot's whole list, or the one item of a `turn-item.updated` event. */
function turnItemsOf(item: T3ThreadStreamItem): LaunchTurnItem[] {
  if (item.kind === "snapshot") return (item.projection as { turnItems?: LaunchTurnItem[] }).turnItems ?? [];
  if (item.kind === "event" && item.event.type === TURN_ITEM_EVENT) return [item.event.payload as LaunchTurnItem];
  return [];
}

function isPreparationFailure(item: LaunchTurnItem): boolean {
  return item.type === "error" && item.runId === null && item.id.endsWith(PREPARATION_FAILED_ITEM_ID_SUFFIX);
}
const ORCHESTRATION_HTTP_HEADERS = { "x-t3-orchestration-protocol": "2" };

/** What an operation group module declares of its capabilities. */
type OperationGroup = {
  CAPABILITIES: ReadonlySet<Capability>;
  UNPROVEN_CAPABILITIES_BY_HARNESS?: UnprovenCapabilitiesByHarness;
};

const OPERATION_GROUPS: OperationGroup[] = [
  turnControlGroup,
  eventGroup,
  transcriptGroup,
  sessionListingGroup,
  nativeImportGroup,
  checkpointGroup,
  contextUsageGroup,
  modelSelectionGroup,
  commandGroup,
  dialogGroup,
  sessionDeletionGroup,
  usageGroup,
  browserGroup,
  statusItemGroup,
  contextEditGroup,
  pendingMessageGroup,
  removeTurnGroup,
  contextBreakdownGroup,
  runHookGroup,
  injectedContextGroup,
];
const ENGINE_CAPABILITIES: ReadonlySet<Capability> = new Set(
  OPERATION_GROUPS.flatMap((group) => [...group.CAPABILITIES]),
);
const NO_CAPABILITIES: ReadonlySet<Capability> = new Set();

/** Engine capabilities a bare harness does not declare: no conformance run proves them for it. */
function unprovenCapabilitiesOf(harness: HarnessId): Set<Capability> {
  return new Set(OPERATION_GROUPS.flatMap((group) => group.UNPROVEN_CAPABILITIES_BY_HARNESS?.[harness] ?? []));
}

function capabilitiesOfHarness(harness: HarnessId): ReadonlySet<Capability> {
  if (!isBareHarness(harness)) return NO_CAPABILITIES;
  const unproven = unprovenCapabilitiesOf(harness);
  return new Set([...ENGINE_CAPABILITIES].filter((capability) => !unproven.has(capability)));
}

export class T3Engine implements Engine {
  readonly capabilities: ReadonlySet<Capability> = ENGINE_CAPABILITIES;
  private readonly definitions: ThreadDefinitions;
  private readonly runHooks: runHookGroup.RunHookRegistry;

  constructor(private readonly wire: Wire) {
    this.definitions = new ThreadDefinitions(wire);
    this.runHooks = new runHookGroup.RunHookRegistry(wire, capabilitiesOfHarness);
  }

  async harnesses(): Promise<Harness[]> {
    this.refreshModelCatalogInBackground();
    const config = await translatingWireErrors(
      this.wire.call<{ providers: T3Provider[] }>("server.getConfig", {}),
    );
    const availableProviders = config.providers.filter((provider) => provider.enabled && provider.installed);
    return availableProviders.map((provider) =>
      toHarness(provider, capabilitiesOfHarness(provider.instanceId as HarnessId)),
    );
  }

  /**
   * Ask the fork for new models, as T3's model picker does: its interval check skips the model list of a provider with
   * usage windows (Claude). It fetches the manifest at most every 5 min and re-probes only when it changed.
   * A failure only delays new models, so it must not fail the listing; the next listing asks again.
   */
  private refreshModelCatalogInBackground(): void {
    this.wire.call("server.refreshProviders", { modelCatalogOnly: true }).catch(() => undefined);
  }

  async createSession(input: {
    agent: AgentDefinition;
    harness: HarnessId;
    model: ModelId;
    thinking?: ThinkingLevel;
    workspace: string;
    title?: string;
    hooks?: RunHooks;
  }): Promise<SessionSummary> {
    runHookGroup.requireHookSupport(capabilitiesOfHarness, input.harness, input.hooks);
    const toolGate = runHookGroup.toolGateOf(input.hooks);
    const agent = runHookGroup.gatedAgent(input.agent, input.harness, toolGate);
    const definition = await translateDefinition(input.harness, agent);
    if (!isAbsolute(input.workspace)) {
      throw new EngineError("invalid_input", `The workspace must be an absolute path, got ${input.workspace}`);
    }
    const project = await this.projectFor(input.workspace);
    const thinkingOptions =
      input.thinking === undefined
        ? {}
        : { options: modelSelectionGroup.thinkingOptionsFor(
            (await modelSelectionGroup.listedModelOf(this.wire, input.harness, input.model)).wireModel,
            input.thinking,
          ) };
    const threadId = crypto.randomUUID();
    await this.definitions.put(threadId, definition, toolGate);
    const launch = await translatingWireErrors(
      this.wire.call<{ projection: T3ThreadProjection }>("orchestration.launchThread", {
        commandId: crypto.randomUUID(),
        threadId,
        projectId: project.id,
        title: input.title ?? DEFAULT_SESSION_TITLE,
        modelSelection: { instanceId: input.harness, model: input.model, ...thinkingOptions },
        runtimeMode: runHookGroup.runtimeModeFor(input.hooks),
        interactionMode: "default",
        workspaceStrategy: { type: "existing_worktree", worktreePath: input.workspace },
      }),
    );
    const session = await this.afterWorkspaceRecorded(launch.projection.thread.id);
    if (input.hooks !== undefined) await this.registerHooksOrDelete(session.id, input.hooks);
    return session;
  }

  /** Registers `hooks`; when that fails the new session is deleted, as the caller has no id to clean it up. */
  private async registerHooksOrDelete(id: SessionId, hooks: RunHooks): Promise<void> {
    try {
      await this.runHooks.register(id, hooks);
    } catch (error) {
      await this.deleteSession(id).catch(() => undefined);
      throw error;
    }
  }

  attachHooks(id: SessionId, hooks: RunHooks): Promise<void> {
    return runHookGroup.attachHooks(this.wire, this.runHooks, id, hooks);
  }

  async getSession(id: SessionId): Promise<SessionSummary> {
    const projection = await translatingWireErrors(
      this.wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: id, fields: SUMMARY_FIELDS }),
    );
    return projectionSummary(projection);
  }

  send(id: SessionId, input: Parameters<Engine["send"]>[1]): Promise<TurnId> {
    return turnControlGroup.send(this.wire, id, input, capabilitiesOfHarness);
  }

  interrupt(id: SessionId): Promise<void> {
    return turnControlGroup.interrupt(this.wire, id);
  }

  async awaitTurn(turn: TurnId): Promise<TurnResult> {
    const { threadId, runId } = decodeTurnId(turn);
    return watchThreadRuns(this.wire, threadId, (runs) => {
      const run = runs.get(runId);
      if (run === undefined) throw new EngineError("not_found", `Unknown turn ${turn}`);
      return turnResultOf(run);
    });
  }

  async close(): Promise<void> {
    this.runHooks.unregisterAll();
    this.wire.close();
  }

  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent> {
    return eventGroup.events(this.wire, scope, from);
  }

  transcript(id: SessionId, opts?: { cursor?: Cursor; limit?: number }): Promise<Page<TranscriptItem>> {
    return transcriptGroup.transcript(this.wire, id, opts);
  }

  image(id: ImageId): Promise<Uint8Array> {
    return transcriptGroup.image(this.wire, id);
  }

  list(opts?: Parameters<Engine["list"]>[0]): Promise<Page<SessionSummary>> {
    return sessionListingGroup.list(this.wire, opts);
  }

  search(query: string, opts?: { workspace?: string; limit?: number }): Promise<SearchMatch[]> {
    return sessionListingGroup.search(this.wire, query, opts);
  }

  archive(id: SessionId, archived: boolean): Promise<void> {
    return sessionListingGroup.archive(this.wire, id, archived);
  }

  pin(id: SessionId, pinned: boolean): Promise<void> {
    return sessionListingGroup.pin(this.wire, id, pinned);
  }

  importNative(input: { harness: HarnessId; path: string; agent?: AgentDefinition }): Promise<SessionSummary> {
    return nativeImportGroup.importNative(this.wire, input, {
      capabilitiesOf: capabilitiesOfHarness,
      definitions: this.definitions,
      projectFor: (workspace) => this.projectFor(workspace),
    });
  }

  resyncNative(id: SessionId): Promise<ResyncResult> {
    return nativeImportGroup.resyncNative(this.wire, id, capabilitiesOfHarness);
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    return checkpointGroup.checkpoints(this.wire, id);
  }

  rewind(id: SessionId, checkpoint: CheckpointId, opts?: { restoreFiles?: boolean }): Promise<void> {
    return checkpointGroup.rewind(this.wire, id, checkpoint, opts);
  }

  fork(id: SessionId, checkpoint?: CheckpointId): Promise<SessionSummary> {
    return checkpointGroup.fork(this.wire, this.definitions, id, checkpoint);
  }

  diff(id: SessionId, range?: { from?: CheckpointId; to?: CheckpointId }): Promise<FileDiff[]> {
    return checkpointGroup.diff(this.wire, id, range);
  }

  usage(harness: HarnessId): Promise<UsageMeter[]> {
    return usageGroup.usage(this.wire, capabilitiesOfHarness, harness);
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return contextUsageGroup.contextUsage(this.wire, id);
  }

  browser(id: SessionId): Promise<{ streamUrl: string }> {
    return browserGroup.browser(this.wire, capabilitiesOfHarness, id);
  }

  async answerSecret(): Promise<void> {
    throw unsupported("secrets");
  }

  setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary> {
    return modelSelectionGroup.setModel(this.wire, capabilitiesOfHarness, id, input);
  }

  commands(id: SessionId): Promise<HarnessCommand[]> {
    return commandGroup.commands(this.wire, capabilitiesOfHarness, id);
  }

  runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null> {
    return commandGroup.runCommand(this.wire, capabilitiesOfHarness, id, input);
  }

  pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    return dialogGroup.pendingDialogs(this.wire, capabilitiesOfHarness, id);
  }

  answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    return dialogGroup.answerDialog(this.wire, capabilitiesOfHarness, requestId, answer);
  }

  deleteSession(id: SessionId): Promise<void> {
    // Ended first: the interrupt inside the deletion must not reach `onRunEnd`, whose `continue` would race it.
    this.runHooks.unregister(id);
    return sessionDeletionGroup.deleteSession(this.wire, capabilitiesOfHarness, id);
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return pendingMessageGroup.pendingMessages(this.wire, capabilitiesOfHarness, id);
  }

  removeTurn(id: SessionId, turn: TurnId, opts?: { dryRun?: boolean; restoreFiles?: boolean }): Promise<TurnId[]> {
    return removeTurnGroup.removeTurn(this.wire, capabilitiesOfHarness, id, turn, opts);
  }

  contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return contextBreakdownGroup.contextBreakdown(this.wire, capabilitiesOfHarness, this.definitions, id);
  }

  setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    return sessionSetup.setAgent(this.wire, this.definitions, id, agent);
  }

  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    return injectedContextGroup.injectContext(this.wire, capabilitiesOfHarness, id, input);
  }

  /** The session's summary once the fork has recorded the workspace of its launch; see the header. */
  private async afterWorkspaceRecorded(threadId: string): Promise<SessionSummary> {
    const isWorkspaceRecorded = (item: T3ThreadStreamItem) =>
      item.kind === "snapshot"
        ? Date.parse(item.projection.thread.updatedAt) > Date.parse(item.projection.thread.createdAt)
        : item.kind === "event" && item.event.type === WORKSPACE_RECORDED_EVENT;
    const waitForRecord = async () => {
      for await (const item of subscribeThread(this.wire, threadId)) {
        const preparationFailure = turnItemsOf(item).find(isPreparationFailure);
        if (preparationFailure) {
          const message = preparationFailure.failure?.message ?? "The fork's workspace preparation failed";
          throw new EngineError("invalid_input", message);
        }
        if (isWorkspaceRecorded(item)) return;
      }
      throw new EngineError("unavailable", `The fork ended the subscription of thread ${threadId} before its launch settled`);
    };
    await translatingWireErrors(waitForRecord());
    return this.getSession(threadId as SessionId);
  }

  /** The project whose root is `workspace`, created when there is none: the fork allows one per root. */
  private async projectFor(workspace: string): Promise<T3Project> {
    const response = await translatingWireErrors(
      this.wire.http("/api/orchestration/shell", { headers: ORCHESTRATION_HTTP_HEADERS }),
    );
    if (!response.ok) throw new EngineError("unavailable", `Reading the fork's projects answered ${response.status}`);
    const shell = await response.json().then(
      (body) => body as T3ShellSnapshot,
      () => {
        throw new EngineError("unavailable", "The fork's project list is not JSON");
      },
    );
    const existing = shell.projects.find((project) => project.workspaceRoot === workspace);
    if (existing) return existing;
    return translatingWireErrors(
      this.wire.call<T3Project>("projects.mutate", {
        type: "project.create",
        commandId: crypto.randomUUID(),
        projectId: crypto.randomUUID(),
        title: workspace,
        workspaceRoot: workspace,
      }),
    );
  }
}
