// The `Engine` of the Pi engine, on one connection to the Pi service (`client.ts`).
// - Every operation of specifications 139 and 140 is delegated to a service method of a fixed name: the session
//   methods (`SESSION_METHODS`) and those of the operation groups under `service/` (each names its methods in its module)
// - `capabilities` is the union of the built-in operation groups' declarations (`PI_BARE_CAPABILITIES`); every
//   operation a group serves is called as it is, a method an older running service lacks rejects `unavailable` there
//   (`client.ts`)
// - `send` refuses context blocks before calling; the text parts of the message are joined into Pi's prompt, its
//   image parts and output schema passed through
// - `events` of a session scope rejects `not_found` for an unknown session at its first `next()`; the service's event
//   log knows no sessions, so the check is a `getSession` made beside the subscription. Its iteration ends right after
//   the session's `session.deleted`, here, since the wire has no frame that ends one
// - Run hooks are this connection's (`runHooks.ts`): `createSession`'s `hooks`, `attachHooks`, ended by `close`;
//   they act through this engine's own operations
// - `importNative` / `resyncNative` reject `unsupported`: Pi's session files are listed and continued in place, so
//   capabilities `importSessions` and `resyncSessions` are never declared (contract `pi-engine`)
// - `diff`, `browser` and `answerSecret` reject `unsupported`: no operation group builds them (contract `pi-daily-use`)
import {
  EngineError,
  type AgentDefinition,
  type Capability,
  type Checkpoint,
  type CheckpointId,
  type ContextBlock,
  type ContextBreakdown,
  type ContextUsage,
  type Cursor,
  type DialogAnswer,
  type DialogRequest,
  type Engine,
  type EngineEvent,
  type Harness,
  type HarnessCommand,
  type HarnessId,
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type JsonSchema,
  type ModelId,
  type Page,
  type PendingMessage,
  type RunHooks,
  type SearchMatch,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UsageMeter,
  type UserContent,
} from "harness-bridge";

import type { ServiceClient } from "./client";
import { ConnectionRunHooks } from "./runHooks";
import {
  CHECKPOINT_METHODS,
  type CheckpointsInput,
  type RemoveTurnInput,
  type RewindInput,
} from "./service/checkpoints";
import { COMMAND_METHODS } from "./service/commands";
import { CONTEXT_USAGE_METHODS } from "./service/contextUsage";
import { DIALOG_METHODS } from "./service/dialogs";
import { FORK_METHODS, type ForkInput } from "./service/fork";
import { IMAGE_METHODS } from "./service/images";
import { INJECTED_CONTEXT_METHODS } from "./service/injectedContext";
import { MARK_METHODS, type ArchiveInput, type PinInput } from "./service/marks";
import { MODEL_SWITCH_METHODS } from "./service/modelSwitch";
import { SESSION_METHODS } from "./service/protocol";
import { SEARCH_METHODS, type SearchInput } from "./service/search";
import { SESSION_DELETION_METHODS, type DeleteSessionInput } from "./service/sessionDeletion";
import { PI_BARE_CAPABILITIES, type WireHarness } from "./service/sessionMethods";
import type { CreateSessionInput, ListOptions } from "./service/sessions";
import { SET_AGENT_METHODS } from "./service/setAgent";
import { TURN_CONTROL_METHODS, type SendInput as WireSendInput } from "./service/turnControl";
import { USAGE_METER_METHODS, type UsageInput } from "./service/usageMeters";

type SendInput = {
  message: UserContent[];
  delivery?: "send" | "steer" | "queue";
  context?: ContextBlock[];
  outputSchema?: JsonSchema;
};

export class PiEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability> = new Set<Capability>(PI_BARE_CAPABILITIES);
  private readonly runHooks: ConnectionRunHooks;

  constructor(private readonly connection: ServiceClient) {
    this.runHooks = new ConnectionRunHooks(this, connection);
  }

  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent> {
    const events = this.connection.events(scope, from);
    if (!("session" in scope)) return events;
    return endingAtDeletion(afterSessionCheck(events, this.getSession(scope.session)));
  }

  close(): Promise<void> {
    this.runHooks.close();
    return this.connection.close();
  }

  async importNative(): Promise<never> {
    throw unsupported("importSessions");
  }

  async resyncNative(): Promise<never> {
    throw unsupported("resyncSessions");
  }

  async harnesses(): Promise<Harness[]> {
    const harnesses = await this.connection.call<WireHarness[]>(SESSION_METHODS.harnesses);
    return harnesses.map((harness) => ({ ...harness, capabilities: new Set(harness.capabilities) }));
  }

  usage(harness: HarnessId): Promise<UsageMeter[]> {
    const input: UsageInput = { harness };
    return this.connection.call<UsageMeter[]>(USAGE_METER_METHODS.usage, input);
  }

  createSession(input: CreateSessionInput & { hooks?: RunHooks }): Promise<SessionSummary> {
    const { hooks, ...session } = input;
    return this.runHooks.createHookedSession(hooks, (toolGate) =>
      this.connection.call<SessionSummary>(SESSION_METHODS.createSession, { ...session, toolGate }),
    );
  }

  attachHooks(id: SessionId, hooks: RunHooks): Promise<void> {
    return this.runHooks.attach(id, hooks);
  }

  getSession(id: SessionId): Promise<SessionSummary> {
    return this.connection.call<SessionSummary>(SESSION_METHODS.getSession, { id });
  }

  list(opts: ListOptions = {}): Promise<Page<SessionSummary>> {
    return this.connection.call<Page<SessionSummary>>(SESSION_METHODS.list, opts);
  }

  search(query: string, opts: { workspace?: string; limit?: number } = {}): Promise<SearchMatch[]> {
    const input: SearchInput = { query, ...opts };
    return this.connection.call<SearchMatch[]>(SEARCH_METHODS.search, input);
  }

  archive(id: SessionId, archived: boolean): Promise<void> {
    const input: ArchiveInput = { id, archived };
    return this.connection.call<void>(MARK_METHODS.archive, input);
  }

  pin(id: SessionId, pinned: boolean): Promise<void> {
    const input: PinInput = { id, pinned };
    return this.connection.call<void>(MARK_METHODS.pin, input);
  }

  async send(id: SessionId, input: SendInput): Promise<TurnId> {
    const images = input.message.filter((part) => part.type === "image");
    if ((input.context ?? []).length > 0) throw unsupported("contextInjection");
    const text = input.message.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n");
    if (text === "" && images.length === 0) throw new EngineError("invalid_input", "The message holds no text");
    const wireInput: WireSendInput = { id, text, images, delivery: input.delivery, outputSchema: input.outputSchema };
    return this.connection.call<TurnId>(TURN_CONTROL_METHODS.send, wireInput);
  }

  interrupt(id: SessionId): Promise<void> {
    return this.connection.call<void>(TURN_CONTROL_METHODS.interrupt, { id });
  }

  awaitTurn(turn: TurnId): Promise<TurnResult> {
    return this.connection.call<TurnResult>(TURN_CONTROL_METHODS.awaitTurn, { turn });
  }

  transcript(id: SessionId, opts: { cursor?: Cursor; limit?: number } = {}): Promise<Page<TranscriptItem>> {
    return this.connection.call<Page<TranscriptItem>>(SESSION_METHODS.transcript, { id, ...opts });
  }

  image(id: ImageId): Promise<Uint8Array> {
    return this.connection.call<Uint8Array>(IMAGE_METHODS.image, { id });
  }

  contextUsage(id: SessionId): Promise<ContextUsage> {
    return this.connection.call<ContextUsage>(CONTEXT_USAGE_METHODS.contextUsage, { id });
  }

  checkpoints(id: SessionId): Promise<Checkpoint[]> {
    const input: CheckpointsInput = { id };
    return this.connection.call<Checkpoint[]>(CHECKPOINT_METHODS.checkpoints, input);
  }

  rewind(id: SessionId, checkpoint: CheckpointId, opts: { restoreFiles?: boolean } = {}): Promise<void> {
    const input: RewindInput = { id, checkpoint, ...opts };
    return this.connection.call<void>(CHECKPOINT_METHODS.rewind, input);
  }

  fork(id: SessionId, checkpoint?: CheckpointId): Promise<SessionSummary> {
    const input: ForkInput = { id, checkpoint };
    return this.connection.call<SessionSummary>(FORK_METHODS.fork, input);
  }

  async diff(): Promise<never> {
    throw unsupported("diffs");
  }

  async browser(): Promise<never> {
    throw unsupported("browser");
  }

  async answerSecret(): Promise<never> {
    throw unsupported("secrets");
  }

  setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary> {
    return this.connection.call<SessionSummary>(MODEL_SWITCH_METHODS.setModel, { id, ...input });
  }

  commands(id: SessionId): Promise<HarnessCommand[]> {
    return this.connection.call<HarnessCommand[]>(COMMAND_METHODS.commands, { id });
  }

  runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null> {
    return this.connection.call<TurnId | null>(COMMAND_METHODS.runCommand, { id, ...input });
  }

  pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    return this.connection.call<DialogRequest[]>(DIALOG_METHODS.pendingDialogs, { id });
  }

  answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    return this.connection.call<void>(DIALOG_METHODS.answerDialog, { requestId, answer });
  }

  deleteSession(id: SessionId): Promise<void> {
    const input: DeleteSessionInput = { id };
    return this.connection.call<void>(SESSION_DELETION_METHODS.deleteSession, input);
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return this.connection.call<PendingMessage[]>(TURN_CONTROL_METHODS.pendingMessages, { id });
  }

  removeTurn(
    id: SessionId,
    turn: TurnId,
    opts: { dryRun?: boolean; restoreFiles?: boolean } = {},
  ): Promise<TurnId[]> {
    const input: RemoveTurnInput = { id, turn, ...opts };
    return this.connection.call<TurnId[]>(CHECKPOINT_METHODS.removeTurn, input);
  }

  contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return this.connection.call<ContextBreakdown>(CONTEXT_USAGE_METHODS.contextBreakdown, { id });
  }

  setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    return this.connection.call<void>(SET_AGENT_METHODS.setAgent, { id, agent });
  }

  injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    return this.connection.call<InjectResult>(INJECTED_CONTEXT_METHODS.injectContext, { id, ...input });
  }
}

function unsupported(capability: Capability): EngineError {
  return new EngineError("unsupported", `The Pi engine does not support this: requires capability "${capability}"`, capability);
}

/** `events` of one session, done right after its `session.deleted`. */
function endingAtDeletion(events: AsyncIterable<EngineEvent>): AsyncIterable<EngineEvent> {
  return {
    [Symbol.asyncIterator]: () => {
      const iterator = events[Symbol.asyncIterator]();
      let isDeleted = false;
      const end = async (): Promise<IteratorResult<EngineEvent>> => {
        await iterator.return?.();
        return { done: true, value: undefined };
      };
      return {
        next: async () => {
          if (isDeleted) return end();
          const step = await iterator.next();
          isDeleted = !step.done && step.value.type === "session.deleted";
          return step;
        },
        return: end,
      };
    },
  };
}

/**
 * `events`, whose first `next()` rejects `not_found` when `sessionCheck` does; the check delays no event's
 * subscription. Any other failure of the check is the connection's, which the iteration reports itself (done after
 * `close`, `unavailable` for a lost connection).
 */
function afterSessionCheck(events: AsyncIterable<EngineEvent>, sessionCheck: Promise<unknown>): AsyncIterable<EngineEvent> {
  const failure = sessionCheck.then(
    () => null,
    (error: unknown) => (error instanceof EngineError && error.code === "not_found" ? error : null),
  );
  return {
    [Symbol.asyncIterator]: () => {
      const iterator = events[Symbol.asyncIterator]();
      let isChecked = false;
      const end = async (): Promise<IteratorResult<EngineEvent>> =>
        (await iterator.return?.()) ?? { done: true, value: undefined };
      return {
        next: async () => {
          if (!isChecked) {
            const error = await failure;
            isChecked = true;
            if (error !== null) {
              await end();
              throw error;
            }
          }
          return iterator.next();
        },
        return: end,
      };
    },
  };
}
