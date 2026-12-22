// The `Engine` of the Pi engine, on one connection to the Pi service (`client.ts`).
// - Every operation of specification-139 is delegated to a service method of a fixed name: the session methods
//   (`SESSION_METHODS`) and those of the operation groups under `service/` (each names its methods in its module)
// - `capabilities` is the union of the built-in operation groups' declarations (`PI_BARE_CAPABILITIES`). An operation
//   a capability gates rejects `unsupported` with it here, before the call, while no group declares it; `setAgent`,
//   gated by none, rejects `unavailable` until its group serves its method. So filling a group changes no line here
// - `send` refuses what is not supported before calling: images without `images`, context blocks and an output schema
//   always; the text parts of the message are joined into Pi's prompt, its image parts passed through
// - `events` of a session scope rejects `not_found` for an unknown session at its first `next()`; the service's event
//   log knows no sessions, so the check is a `getSession` made beside the subscription
// - Run hooks are this connection's (`runHooks.ts`): `createSession`'s `hooks`, `attachHooks`, ended by `close`;
//   they act through this engine's own operations
// - `importNative` / `resyncNative` reject `unsupported`: Pi's session files are listed and continued in place, so
//   capabilities `importSessions` and `resyncSessions` are never declared (contract `pi-engine`)
// - Operations of specification-140 reject `unsupported` with the capability the contract gates them by
import {
  EngineError,
  type AgentDefinition,
  type Capability,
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
  type ImageId,
  type InjectedContext,
  type InjectResult,
  type JsonSchema,
  type ModelId,
  type Page,
  type PendingMessage,
  type RunHooks,
  type SessionId,
  type SessionSummary,
  type ThinkingLevel,
  type TranscriptItem,
  type TurnId,
  type TurnResult,
  type UserContent,
} from "harness-bridge";

import type { ServiceClient } from "./client";
import { ConnectionRunHooks } from "./runHooks";
import { COMMAND_METHODS } from "./service/commands";
import { CONTEXT_USAGE_METHODS } from "./service/contextUsage";
import { DIALOG_METHODS } from "./service/dialogs";
import { IMAGE_METHODS } from "./service/images";
import { INJECTED_CONTEXT_METHODS } from "./service/injectedContext";
import { MODEL_SWITCH_METHODS } from "./service/modelSwitch";
import { SESSION_METHODS } from "./service/protocol";
import { PI_BARE_CAPABILITIES, servedMethods, type WireHarness } from "./service/sessionMethods";
import type { CreateSessionInput, ListOptions } from "./service/sessions";
import { SET_AGENT_METHODS } from "./service/setAgent";
import { TURN_CONTROL_METHODS, type SendInput as WireSendInput } from "./service/turnControl";

type SendInput = {
  message: UserContent[];
  delivery?: "send" | "steer" | "queue";
  context?: ContextBlock[];
  outputSchema?: JsonSchema;
};

const SERVED_METHODS: ReadonlySet<string> = new Set(servedMethods());

export class PiEngine implements Engine {
  readonly capabilities: ReadonlySet<Capability> = new Set<Capability>(PI_BARE_CAPABILITIES);
  private readonly runHooks: ConnectionRunHooks;

  constructor(private readonly connection: ServiceClient) {
    this.runHooks = new ConnectionRunHooks(this, connection);
  }

  events(scope: { session: SessionId } | { all: true }, from?: Cursor): AsyncIterable<EngineEvent> {
    const events = this.connection.events(scope, from);
    if (!("session" in scope)) return events;
    return afterSessionCheck(events, this.getSession(scope.session));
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

  async usage(): Promise<never> {
    throw unsupported("usage");
  }

  createSession(input: CreateSessionInput & { hooks?: RunHooks }): Promise<SessionSummary> {
    const { hooks, ...session } = input;
    return this.runHooks.createHookedSession(hooks, () =>
      this.connection.call<SessionSummary>(SESSION_METHODS.createSession, session),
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

  async search(): Promise<never> {
    throw unsupported("search");
  }

  async archive(): Promise<never> {
    throw unsupported("archive");
  }

  async pin(): Promise<never> {
    throw unsupported("pin");
  }

  async send(id: SessionId, input: SendInput): Promise<TurnId> {
    const images = input.message.filter((part) => part.type === "image");
    if (images.length > 0) this.requireCapability("images");
    if ((input.context ?? []).length > 0) throw unsupported("contextInjection");
    if (input.outputSchema !== undefined) throw unsupported("structuredOutput");
    const text = input.message.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n");
    if (text === "" && images.length === 0) throw new EngineError("invalid_input", "The message holds no text");
    const wireInput: WireSendInput = { id, text, images, delivery: input.delivery };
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

  async image(id: ImageId): Promise<Uint8Array> {
    return this.callGated<Uint8Array>("images", IMAGE_METHODS.image, { id });
  }

  async contextUsage(id: SessionId): Promise<ContextUsage> {
    return this.callGated<ContextUsage>("contextUsage", CONTEXT_USAGE_METHODS.contextUsage, { id });
  }

  async checkpoints(): Promise<never> {
    throw unsupported("checkpoints");
  }

  async rewind(): Promise<never> {
    throw unsupported("checkpoints");
  }

  async fork(): Promise<never> {
    throw unsupported("fork");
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

  async setModel(id: SessionId, input: { model?: ModelId; thinking?: ThinkingLevel }): Promise<SessionSummary> {
    return this.callGated<SessionSummary>("modelSwitch", MODEL_SWITCH_METHODS.setModel, { id, ...input });
  }

  async commands(id: SessionId): Promise<HarnessCommand[]> {
    return this.callGated<HarnessCommand[]>("commands", COMMAND_METHODS.commands, { id });
  }

  async runCommand(id: SessionId, input: { name: string; args?: string }): Promise<TurnId | null> {
    return this.callGated<TurnId | null>("commands", COMMAND_METHODS.runCommand, { id, ...input });
  }

  async pendingDialogs(id: SessionId): Promise<DialogRequest[]> {
    return this.callGated<DialogRequest[]>("dialogs", DIALOG_METHODS.pendingDialogs, { id });
  }

  async answerDialog(requestId: string, answer: DialogAnswer): Promise<void> {
    return this.callGated<void>("dialogs", DIALOG_METHODS.answerDialog, { requestId, answer });
  }

  async deleteSession(): Promise<never> {
    throw unsupported("delete");
  }

  pendingMessages(id: SessionId): Promise<PendingMessage[]> {
    return this.connection.call<PendingMessage[]>(TURN_CONTROL_METHODS.pendingMessages, { id });
  }

  async removeTurn(): Promise<never> {
    throw unsupported("checkpoints");
  }

  async contextBreakdown(id: SessionId): Promise<ContextBreakdown> {
    return this.callGated<ContextBreakdown>("contextUsage", CONTEXT_USAGE_METHODS.contextBreakdown, { id });
  }

  async setAgent(id: SessionId, agent: AgentDefinition): Promise<void> {
    if (!SERVED_METHODS.has(SET_AGENT_METHODS.setAgent)) throw notBuilt("setAgent");
    return this.connection.call<void>(SET_AGENT_METHODS.setAgent, { id, agent });
  }

  async injectContext(id: SessionId, input: InjectedContext): Promise<InjectResult> {
    return this.callGated<InjectResult>("injectContext", INJECTED_CONTEXT_METHODS.injectContext, { id, ...input });
  }

  /** Calls `method` once an operation group declares `capability`; rejects `unsupported` with it before that. */
  private callGated<Output>(capability: Capability, method: string, input: unknown): Promise<Output> {
    this.requireCapability(capability);
    return this.connection.call<Output>(method, input);
  }

  private requireCapability(capability: Capability): void {
    if (!this.capabilities.has(capability)) throw unsupported(capability);
  }
}

function unsupported(capability: Capability): EngineError {
  return new EngineError("unsupported", `The Pi engine does not support this: requires capability "${capability}"`, capability);
}

function notBuilt(operation: keyof Engine): EngineError {
  return new EngineError("unavailable", `The Pi engine's ${operation} is not built yet`);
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
