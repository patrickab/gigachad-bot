// The `Engine` on the t3 fork: each operation as calls on one wire connection, failures as `EngineError`.
// - A session is a fork thread, launched in a project for its workspace (one project per workspace root,
//   reused when it exists) with strategy `existing_worktree`, so the thread keeps the workspace path verbatim
// - `createSession` answers only once the fork has recorded the thread's workspace: the launch answers before its
//   background preparation, whose `thread.metadata.update` (branch and path, also for a non-git folder) moves
//   `updatedAt` once more. Seen as `updatedAt` past `createdAt` in the thread's snapshot, or as the thread's
//   `thread.metadata-updated` event after it; nothing marks a preparation that fails before that update
// - A turn is a fork run; `awaitTurn` follows the run named by the `TurnId`
// - Operation groups live in modules of their own, each called with the wire and the operation's arguments:
//   `turnControl.ts`, `events.ts`, `transcript.ts`, `sessionListing.ts`, `checkpoints.ts`, `contextUsage.ts`
// - The engine's capabilities are the union of the groups' `CAPABILITIES`; every harness gets the same set
// - `usage`, `browser` and `answerSecret` reject `unsupported` here
// Works with `wire.ts` (transport), `mapping.ts` (shapes), `threadRuns.ts` (following runs),
// `agentDefinition.ts` (what a definition may be) and `errors.ts`.
import { isAbsolute } from "node:path";

import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type Checkpoint,
  type CheckpointId,
  type ContextUsage,
  type Cursor,
  type Engine,
  type EngineEvent,
  type FileDiff,
  type Harness,
  type HarnessId,
  type ImageId,
  type ModelId,
  type Page,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageMeter,
} from "harness-bridge";

import { definitionLaunchFields } from "./agentDefinition";
import * as checkpointGroup from "./checkpoints";
import * as contextUsageGroup from "./contextUsage";
import { translatingWireErrors, unsupported } from "./errors";
import * as eventGroup from "./events";
import { decodeTurnId, toHarness, toSessionSummary, turnResultOf } from "./mapping";
import * as sessionListingGroup from "./sessionListing";
import { subscribeThread, watchThreadRuns } from "./threadRuns";
import * as transcriptGroup from "./transcript";
import * as turnControlGroup from "./turnControl";
import type { Wire } from "./wire";
import type { T3Project, T3Provider, T3ShellSnapshot, T3ThreadProjection, T3ThreadStreamItem } from "./wireTypes";

const DEFAULT_SESSION_TITLE = "New session";
/** The fork's event for the launch's workspace update (and any later metadata update) of a thread. */
const WORKSPACE_RECORDED_EVENT = "thread.metadata-updated";
const ORCHESTRATION_HTTP_HEADERS = { "x-t3-orchestration-protocol": "2" };

const OPERATION_GROUPS = [turnControlGroup, eventGroup, transcriptGroup, sessionListingGroup, checkpointGroup, contextUsageGroup];
const ENGINE_CAPABILITIES: ReadonlySet<Capability> = new Set(
  OPERATION_GROUPS.flatMap((group) => [...group.CAPABILITIES]),
);

export class T3Engine implements Engine {
  readonly capabilities: ReadonlySet<Capability> = ENGINE_CAPABILITIES;

  constructor(private readonly wire: Wire) {}

  async harnesses(): Promise<Harness[]> {
    const config = await translatingWireErrors(
      this.wire.call<{ providers: T3Provider[] }>("server.getConfig", {}),
    );
    const availableProviders = config.providers.filter((provider) => provider.enabled && provider.installed);
    return availableProviders.map((provider) => toHarness(provider, this.capabilities));
  }

  async createSession(input: {
    agent: AgentDefinition;
    harness: HarnessId;
    model: ModelId;
    thinking?: ThinkingLevel;
    workspace: string;
    title?: string;
  }): Promise<SessionSummary> {
    const definitionFields = definitionLaunchFields(input.harness, input.agent);
    if (!isAbsolute(input.workspace)) {
      throw new EngineError("invalid_input", `The workspace must be an absolute path, got ${input.workspace}`);
    }
    const project = await this.projectFor(input.workspace);
    const thinkingOptions = input.thinking === undefined ? {} : { options: [{ id: "thinking", value: input.thinking }] };
    const launch = await translatingWireErrors(
      this.wire.call<{ projection: T3ThreadProjection }>("orchestration.launchThread", {
        ...definitionFields,
        commandId: crypto.randomUUID(),
        threadId: crypto.randomUUID(),
        projectId: project.id,
        title: input.title ?? DEFAULT_SESSION_TITLE,
        modelSelection: { instanceId: input.harness, model: input.model, ...thinkingOptions },
        runtimeMode: "full-access",
        interactionMode: "default",
        workspaceStrategy: { type: "existing_worktree", worktreePath: input.workspace },
      }),
    );
    return this.afterWorkspaceRecorded(launch.projection.thread.id);
  }

  async getSession(id: SessionId): Promise<SessionSummary> {
    const projection = await translatingWireErrors(
      this.wire.call<T3ThreadProjection>("orchestration.getThreadProjection", { threadId: id, fields: ["runs"] }),
    );
    return toSessionSummary(projection);
  }

  send(id: SessionId, input: Parameters<Engine["send"]>[1]): Promise<TurnId> {
    return turnControlGroup.send(this.wire, id, input);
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

  importNative(input: { harness: HarnessId; path: string }): Promise<SessionSummary> {
    return sessionListingGroup.importNative(this.wire, input);
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    return checkpointGroup.checkpoints(this.wire, id);
  }

  rewind(id: SessionId, checkpoint: CheckpointId): Promise<void> {
    return checkpointGroup.rewind(this.wire, id, checkpoint);
  }

  fork(id: SessionId, checkpoint?: CheckpointId): Promise<SessionSummary> {
    return checkpointGroup.fork(this.wire, id, checkpoint);
  }

  diff(id: SessionId, range?: { from?: CheckpointId; to?: CheckpointId }): Promise<FileDiff[]> {
    return checkpointGroup.diff(this.wire, id, range);
  }

  async usage(): Promise<UsageMeter[]> {
    throw unsupported("usage");
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return contextUsageGroup.contextUsage(this.wire, id);
  }

  async browser(): Promise<{ streamUrl: string }> {
    throw unsupported("browser");
  }

  async answerSecret(): Promise<void> {
    throw unsupported("secrets");
  }

  /** The session's summary once the fork has recorded the workspace of its launch; see the header. */
  private async afterWorkspaceRecorded(threadId: string): Promise<SessionSummary> {
    const isWorkspaceRecorded = (item: T3ThreadStreamItem) =>
      item.kind === "snapshot"
        ? Date.parse(item.projection.thread.updatedAt) > Date.parse(item.projection.thread.createdAt)
        : item.kind === "event" && item.event.type === WORKSPACE_RECORDED_EVENT;
    const waitForRecord = async () => {
      for await (const item of subscribeThread(this.wire, threadId)) {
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
