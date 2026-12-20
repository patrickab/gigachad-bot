// Status lines on the t3 fork (capability `statusItems`): Pi's extension status lines as `status` transcript items.
// - The fork keeps no history of them, only each provider session's current `extensionStatuses` (empty text removes
//   a key; the fork wipes all when the provider session stops), announced by `provider-session.updated`
// - One item per key, id `status:<key>`, origin harness. Live (`events.ts`): the first time a key is seen it is
//   added, every later change updates it, removal updates it with `text: null`; its `turn` (the run running when first
//   seen, else the no-run turn) and `at` stay those of the first sighting. A cleared key is kept, so setting it again
//   updates the same item
// - Lines already set when they are first read (a stream's snapshot, `transcript`) take the run running at the read
//   and the provider session's `updatedAt`: their first sighting is not recorded by the fork
// - Trap: two provider sessions of one thread setting the same key share its item; the last writer wins
// - `StatusLines` is JSON-safe: `events.ts` carries it in the session cursor so a resume replays exactly
// Works with `events.ts` (live and cursor state), `transcript.ts` (current lines) and `engine.ts`, which assembles
// the engine's and each harness's capabilities from `CAPABILITIES` / `UNPROVEN_CAPABILITIES_BY_HARNESS`.
import type { Capability, TranscriptItem, TurnId } from "harness-bridge";

import { encodeTurnId } from "./mapping";
import type { UnprovenCapabilitiesByHarness } from "./turnControl";
import type { T3Run, T3RunStatus } from "./wireTypes";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["statusItems"]);

/** Only Pi has extension status lines. */
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "claude-bare": ["statusItems"],
  "codex-bare": ["statusItems"],
};

/** The run id `transcriptItems.ts` gives items outside any run. */
const NO_RUN_ID = "";
const RUNNING_RUN_STATUSES: ReadonlySet<T3RunStatus> = new Set(["starting", "running", "waiting"]);

/** The fork's provider session, as far as status lines read it. */
export type T3ProviderSession = { id: string; updatedAt: string; extensionStatuses?: { key: string; text: string }[] };

export type StatusItem = Extract<TranscriptItem, { type: "status" }>;

/** A key's status line item and the provider session that last set it. */
export type StatusLineEntry = { item: StatusItem; providerSession: string };

/** A session's status lines by key, cleared ones included. */
export type StatusLines = Map<string, StatusLineEntry>;

export type StatusItemChange = { item: StatusItem; isFirstSeen: boolean };

/** The lines the thread's provider sessions hold now, as first read at this point. */
export function currentStatusLines(threadId: string, providerSessions: T3ProviderSession[], runs: Iterable<T3Run>): StatusLines {
  const turn = runningTurnOf(threadId, runs);
  const oldestFirst = [...providerSessions].sort((first, second) => first.updatedAt.localeCompare(second.updatedAt));
  const lines: StatusLines = new Map();
  for (const providerSession of oldestFirst) {
    for (const { key, text } of providerSession.extensionStatuses ?? []) {
      const item = statusItem({ key, text, turn, at: providerSession.updatedAt });
      lines.set(key, { item, providerSession: providerSession.id });
    }
  }
  return lines;
}

/** The status items `transcript` appends after the stored items: the lines set now. */
export function currentStatusItems(threadId: string, providerSessions: T3ProviderSession[], runs: Iterable<T3Run>): StatusItem[] {
  return [...currentStatusLines(threadId, providerSessions, runs).values()].map(({ item }) => item);
}

/**
 * Applies a provider session's statuses (`[]` when it is detached) to `lines` and answers the items that changed:
 * set or changed keys in the statuses' order, then the keys it held and no longer does.
 */
export function applyProviderSessionStatuses(
  lines: StatusLines,
  providerSession: Pick<T3ProviderSession, "id" | "extensionStatuses">,
  seen: { threadId: string; runs: Iterable<T3Run>; at: string },
): StatusItemChange[] {
  const statuses = providerSession.extensionStatuses ?? [];
  const setKeys = new Set(statuses.map(({ key }) => key));
  const changes: StatusItemChange[] = [];
  const record = (key: string, text: string | null) => {
    const known = lines.get(key);
    if (known !== undefined && known.item.text === text) return;
    const item = known?.item ?? statusItem({ key, text, turn: runningTurnOf(seen.threadId, seen.runs), at: seen.at });
    const changed = { ...item, text };
    lines.set(key, { item: changed, providerSession: providerSession.id });
    changes.push({ item: changed, isFirstSeen: known === undefined });
  };

  for (const { key, text } of statuses) record(key, text);
  for (const [key, line] of lines) {
    const isRemovedByThisSession = line.providerSession === providerSession.id && !setKeys.has(key);
    if (isRemovedByThisSession) record(key, null);
  }
  return changes;
}

function statusItem({ key, text, turn, at }: { key: string; text: string | null; turn: TurnId; at: string }): StatusItem {
  return { id: `status:${key}`, turn, at, type: "status", origin: { kind: "harness" }, key, text };
}

function runningTurnOf(threadId: string, runs: Iterable<T3Run>): TurnId {
  const running = [...runs].find((run) => RUNNING_RUN_STATUSES.has(run.status));
  return encodeTurnId({ threadId, runId: running?.id ?? NO_RUN_ID });
}
