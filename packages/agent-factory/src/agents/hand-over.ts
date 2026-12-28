/**
 * The hand-over an agent's turn expects and what the agent handed over, kept with its factory session, so that any
 * process can read it: `openHandOver` before a turn, `takeHandOver` for each call, `readHandOver` after it.
 * Every entry names the turn it belongs to, and only those of the turn opened last count.
 */
import { randomUUID } from "node:crypto";
import { appendFile, mkdir } from "node:fs/promises";
import { join } from "node:path";
import { checkWritten, readStored, type AgentContract } from "agent-definitions/contracts";
import type { Awaitable, Json } from "harness-bridge";
import { FactoryError, readJsonl } from "../base/util.ts";
import type { AgentSession } from "./agent-contexts.ts";

/** How many refusals one opened turn may take, whoever refused: the schema, the receiver's check or its effect. */
export const MAX_HAND_OVER_REFUSALS = 3;

export type HandOverId = string;

/** What one turn expects. A turn without one expects none. */
export type TurnHandOver<T> = {
  contract: AgentContract<T>;
  expect: "required" | "optional";
  /** What this turn gave the agent and the check compares with, e.g. the ids of the listed findings. */
  given?: Json;
};

export type HandOverOutcome<T> =
  | { kind: "accepted"; id: HandOverId; value: T }
  /** Nothing was handed over, or the opened turn expects another contract. */
  | { kind: "missing" }
  /** The limit is reached or the last call stayed refused. */
  | { kind: "refused"; reason: string };

/** What only the receiver can check: throws a `FactoryError` with the text the agent reads. Only reads, and may run several times. */
export type HandOverCheck<T> = (value: T, context: { values: Record<string, string>; given: Json | null }) => Awaitable<void>;

/** `check` for any stored value: it gets the value of an older thread as the contract reads it now. */
export function checkOf<T>(contract: AgentContract<T>, check: HandOverCheck<T>): HandOverCheck<unknown> {
  return (value, context) => check(readStored(contract, value), context);
}

type RefusedBy = "schema" | "check" | "effect";

type HandOverEntry =
  | { type: "opened"; turn: string; contract: string | null; given: Json | null }
  | { type: "accepted"; turn: string; id: HandOverId; value: unknown }
  | { type: "refused"; turn: string; by: RefusedBy; reason: string };

type OpenedTurn = {
  id: string;
  contract: string | null;
  given: Json | null;
  accepted: { id: HandOverId; value: unknown } | null;
  refusals: { by: RefusedBy; reason: string }[];
};

// A subfolder: a `.jsonl` beside the session files would be found as a session.
const handOversDir = (session: AgentSession): string => join(session.dir, "hand-overs");
const handOversFile = (session: AgentSession): string => join(handOversDir(session), `${session.id}.jsonl`);

async function append(session: AgentSession, entry: HandOverEntry): Promise<void> {
  await mkdir(handOversDir(session), { recursive: true });
  await appendFile(handOversFile(session), `${JSON.stringify(entry)}\n`);
}

/** The turn opened last with what became of its calls; null when the session never opened one. */
async function openedTurn(session: AgentSession): Promise<OpenedTurn | null> {
  let opened: OpenedTurn | null = null;
  for (const entry of await readJsonl<HandOverEntry>(handOversFile(session))) {
    if (entry.type === "opened") {
      opened = { id: entry.turn, contract: entry.contract, given: entry.given, accepted: null, refusals: [] };
      continue;
    }
    // A late call of an earlier turn.
    if (opened === null || entry.turn !== opened.id) continue;
    if (entry.type === "accepted") {
      opened.accepted = { id: entry.id, value: entry.value };
      continue;
    }
    opened.refusals.push({ by: entry.by, reason: entry.reason });
    if (entry.by === "effect") opened.accepted = null;
  }
  return opened;
}

const isLimitReached = (turn: OpenedTurn): boolean => turn.refusals.length >= MAX_HAND_OVER_REFUSALS;

/** Whether the opened turn may still take a hand-over: its refusals have not reached the limit. */
export async function canHandOverAgain(session: AgentSession): Promise<boolean> {
  const turn = await openedTurn(session);
  return turn !== null && !isLimitReached(turn);
}

/** Before the turn is sent; null: it expects none. Replaces what an earlier turn of the session expected. */
export async function openHandOver(session: AgentSession, turn: TurnHandOver<unknown> | null): Promise<void> {
  await append(session, { type: "opened", turn: randomUUID(), contract: turn?.contract.name ?? null, given: turn?.given ?? null });
}

/** What the opened turn handed over. Repeatable, also by another process after a crash; marks nothing. */
export async function readHandOver<T>(session: AgentSession, contract: AgentContract<T>): Promise<HandOverOutcome<T>> {
  const turn = await openedTurn(session);
  if (turn === null || turn.contract !== contract.name) return { kind: "missing" };
  const { accepted, refusals } = turn;
  if (accepted !== null) return { kind: "accepted", id: accepted.id, value: readStored(contract, accepted.value) };
  const lastRefusal = refusals.at(-1);
  return lastRefusal === undefined ? { kind: "missing" } : { kind: "refused", reason: lastRefusal.reason };
}

/** Whether a turn that ended by itself is asked for its hand-over: a required one that is missing, once. */
export const isHandOverAskDue = (outcome: HandOverOutcome<unknown>, expect: TurnHandOver<unknown>["expect"], wasAsked: boolean): boolean =>
  outcome.kind === "missing" && expect === "required" && !wasAsked;

/** Asks an agent that has the tool `name` for the hand-over its turn ended without. */
export const missingHandOverPrompt = (name: string): string => `Your turn ended without ${name}, which hands over your result: call it now, then end the turn.`;

/** The accepted hand-over `id` could not be applied: counts as a refusal, once per id. False when the limit is reached. */
export async function refuseHandOver(session: AgentSession, id: HandOverId, reason: string): Promise<boolean> {
  const turn = await openedTurn(session);
  if (turn?.accepted?.id === id) await append(session, { type: "refused", turn: turn.id, by: "effect", reason });
  return canHandOverAgain(session);
}

/** The opened turn's answer as a JSON text did not fit its contract: counts as a call the schema refused. */
export async function refuseTextAnswer(session: AgentSession, reason: string): Promise<void> {
  const turn = await openedTurn(session);
  if (turn !== null) await append(session, { type: "refused", turn: turn.id, by: "schema", reason });
}

/** How often the opened turn's calls were refused: `malformed` by the schema, `refused` by the check or the effect. */
export async function handOverRefusals(session: AgentSession): Promise<{ malformed: number; refused: number }> {
  const refusals = (await openedTurn(session))?.refusals ?? [];
  const malformed = refusals.filter(({ by }) => by === "schema").length;
  return { malformed, refused: refusals.length - malformed };
}

/**
 * Takes what the agent hands over: stores it when the opened turn expects `contract`, the value fits its schema and
 * `check` lets it pass. A refusal's text is for the agent; one of a call the turn does not expect counts nothing.
 */
export async function takeHandOver(
  session: AgentSession,
  contract: AgentContract<unknown>,
  value: unknown,
  check: (value: unknown, given: Json | null) => Awaitable<void>,
): Promise<{ isAccepted: boolean; text: string }> {
  const { name } = contract;
  const turn = await openedTurn(session);
  if (turn === null || turn.contract === null) return { isAccepted: false, text: `this turn expects no call of ${name}: end it with the answer its message asks for` };
  if (turn.contract !== name) return { isAccepted: false, text: `this turn expects ${turn.contract}, not ${name}: call that instead` };
  if (isLimitReached(turn)) return { isAccepted: false, text: `${MAX_HAND_OVER_REFUSALS} calls of this turn were refused, no further one is taken: end the turn` };

  const refusal = await refusalOf(contract, value, (written) => check(written, turn.given));
  if (refusal === null) {
    await append(session, { type: "accepted", turn: turn.id, id: randomUUID(), value });
    return { isAccepted: true, text: "The hand-over is stored: you can end the turn." };
  }
  await append(session, { type: "refused", turn: turn.id, ...refusal });
  const callsLeft = MAX_HAND_OVER_REFUSALS - turn.refusals.length - 1;
  const wayOut = callsLeft > 0 ? `Fix it and call ${name} again.` : "No further call is taken: end the turn.";
  return { isAccepted: false, text: `refused: ${refusal.reason}\n${wayOut}` };
}

/** Why `value` is refused, and by what; null when it passes. */
async function refusalOf(contract: AgentContract<unknown>, value: unknown, check: (value: unknown) => Awaitable<void>): Promise<{ by: RefusedBy; reason: string } | null> {
  const written = checkWritten(contract, value);
  if (!written.ok) return { by: "schema", reason: written.fault };
  try {
    await check(written.value);
    return null;
  } catch (error) {
    if (!(error instanceof FactoryError)) throw error;
    return { by: "check", reason: error.message };
  }
}
