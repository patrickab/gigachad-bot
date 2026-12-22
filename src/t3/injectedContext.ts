// Injecting context for a t3 session's agent (`injectContext`): declares `injectContext`, never `idleContext`.
// - An injection travels as one fork message whose text is its wrapping (`injectedMessageText`): an
//   `<injected_context>` block of one JSON line (source, outcome, summary, react), then `text` verbatim. The fork
//   stores a message's text as sent, so that text alone gives the injection back on every connection, at any later
//   time (`injectedContextOf`): `transcriptItems.ts` maps it to a `context_injected` item instead of a `user` one,
//   `pendingMessages.ts` never lists it, `contextBreakdown.ts` counts it as user text
// - Running session: steered into the run in progress, answering its turn. Idle (or failed) session: `react: true`
//   starts a turn whose first item is the injection; `react: false` rejects `unsupported` / `idleContext` and adds
//   nothing. A session with only queued runs rejects `conflict`, as `send`'s steer does
// - A run that ends between reading the session and the steer reaching the fork: the injection is delivered anew to
//   the session as it is then (usually idle), never rejected `conflict`
// - Dispatched without `titleSeed`: the fork titles an untitled thread only from a seed, so the wrapping never titles it
// - Limit (decided): the fork drops an unread steer on a stop or a harness exit (its item ends `cancelled`), so an
//   injection a turn's interrupt or exit overtakes never reaches the agent; its `context_injected` item stays. No
//   client-side redelivery
// - Trap: a user message whose text is exactly such a block reads as an injection
// Works with `engine.ts` (delegates here), `turnControl.ts` (steering and starting turns), `mapping.ts` (run states).
import {
  EngineError,
  type Capability,
  type HarnessId,
  type InjectedContext,
  type InjectionOutcome,
  type InjectionSource,
  type InjectResult,
  type SessionId,
} from "harness-bridge";

import { unsupported } from "./errors";
import { isRunActive } from "./mapping";
import {
  dispatchMessage,
  projectionOf,
  runInProgressOf,
  startIdleTurn,
  steerRun,
  type Dispatch,
  type HarnessCapabilities,
} from "./turnControl";
import type { Wire } from "./wire";
import type { T3Run } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["injectContext"]);

const OPENING = "<injected_context>\n";
const CLOSING = "\n</injected_context>";
const OUTCOMES: ReadonlySet<string> = new Set<InjectionOutcome>(["info", "success", "warning", "error"]);

/** Every field of an injection but its text: the wrapping's JSON line. */
type InjectionHeader = Omit<InjectedContext, "text">;

export async function injectContext(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
  input: InjectedContext,
): Promise<InjectResult> {
  const { thread, runs } = await projectionOf(wire, id);
  if (!capabilitiesOf(thread.providerInstanceId as HarnessId).has("injectContext")) throw unsupported("injectContext");
  requireValidInjection(input);
  return deliver(wire, id, runs, input);
}

/** Steers the injection into the run in progress, else starts a turn with it; `runs` are the session's as just read. */
async function deliver(wire: Wire, id: SessionId, runs: T3Run[], input: InjectedContext): Promise<InjectResult> {
  const text = injectedMessageText(input);
  const dispatch: Dispatch = (dispatchMode, messageId) =>
    dispatchMessage(wire, { threadId: id, messageId, text, attachments: [], dispatchMode });

  const isIdle = !runs.some(isRunActive);
  if (isIdle) {
    if (!input.react) throw unsupported("idleContext");
    return { into: "started", turn: await startIdleTurn(wire, id, runs, dispatch) };
  }
  const turn = await steerRun(wire, id, runInProgressOf(id, runs), dispatch);
  if (turn !== undefined) return { into: "running", turn };
  const { runs: runsNow } = await projectionOf(wire, id);
  return deliver(wire, id, runsNow, input);
}

function requireValidInjection(input: InjectedContext): void {
  if (typeof input.text !== "string" || input.text === "") {
    throw new EngineError("invalid_input", "An injected context needs a non-empty text");
  }
  if (!isOneLineSummary(input.summary)) {
    throw new EngineError("invalid_input", "An injected context needs a non-empty summary without line breaks");
  }
  if (headerOf(input) === undefined) {
    throw new EngineError(
      "invalid_input",
      "An injected context needs an outcome info, success, warning or error, a boolean react and a source " +
        "{ kind: process | consumer, name } or { kind: toolServer, server }",
    );
  }
}

/** The fork message text an injection travels as; holds `input.text` verbatim. */
export function injectedMessageText(input: InjectedContext): string {
  const { source, outcome, summary, react } = input;
  return `${OPENING}${JSON.stringify({ source, outcome, summary, react })}\n${input.text}${CLOSING}`;
}

/** The injection a fork message text carries; `undefined` for a text `injectedMessageText` did not write. */
export function injectedContextOf(messageText: string): InjectedContext | undefined {
  const isWrapped =
    messageText.length >= OPENING.length + CLOSING.length &&
    messageText.startsWith(OPENING) &&
    messageText.endsWith(CLOSING);
  if (!isWrapped) return undefined;
  const inner = messageText.slice(OPENING.length, messageText.length - CLOSING.length);
  // JSON escapes every line break, so the header line ends at the first one.
  const headerEnd = inner.indexOf("\n");
  if (headerEnd === -1) return undefined;
  const header = headerOf(parsedJson(inner.slice(0, headerEnd)));
  return header === undefined ? undefined : { text: inner.slice(headerEnd + 1), ...header };
}

function headerOf(value: unknown): InjectionHeader | undefined {
  if (!isRecord(value)) return undefined;
  const { summary, outcome, react } = value;
  const source = sourceOf(value.source);
  const isHeader = isOneLineSummary(summary) && isOutcome(outcome) && typeof react === "boolean" && source !== undefined;
  return isHeader ? { source, outcome, summary, react } : undefined;
}

function sourceOf(value: unknown): InjectionSource | undefined {
  if (!isRecord(value)) return undefined;
  const isNamedSource = (value.kind === "process" || value.kind === "consumer") && typeof value.name === "string";
  if (isNamedSource) return { kind: value.kind as "process" | "consumer", name: value.name as string };
  if (value.kind === "toolServer" && typeof value.server === "string") return { kind: "toolServer", server: value.server };
  return undefined;
}

function isOneLineSummary(summary: unknown): summary is string {
  return typeof summary === "string" && summary !== "" && !/[\r\n]/u.test(summary);
}

function isOutcome(outcome: unknown): outcome is InjectionOutcome {
  return typeof outcome === "string" && OUTCOMES.has(outcome);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The JSON value of `text`; `undefined` when it is no JSON, so the text is no injection. */
function parsedJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}
