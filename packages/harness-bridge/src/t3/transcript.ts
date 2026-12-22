// A session's transcript on the t3 fork and the images it references.
// - Reads the thread's whole stored transcript over HTTP (`GET /api/orchestration/threads/:id/transcript`, oldest
//   first) and maps each fork item through `transcriptItems.ts`, then appends the session's current status lines
//   (`statusItems.ts`; the fork keeps no history of them); pages are cut here from the mapped list
// - Items are mapped in order, each with the items and fold records before it (a fold or prune record reads them);
//   `events.ts` maps the items before a live fold or prune record the same way, so both answer the same items
// - A `Cursor` is the decimal offset of the page's first item in that list: the fork only appends, so an offset
//   stays valid while the session grows. Trap: the status lines sit after the stored items, so a cursor into them
//   shifts when stored items are added
// - The fork refuses very large threads (`thread_transcript_too_large`); that surfaces as `invalid_input`
// - `image` reads a message image (a fork attachment) through a signed asset URL
// - Declares the capabilities it supports in `CAPABILITIES` (`subagents`: the item kind `transcriptItems.ts` maps),
//   and per bare harness the unproven ones; `engine.ts` assembles the engine's and each harness's set from them
// Works with `engine.ts` (delegates here), `transcriptItems.ts` (item mapping), `statusItems.ts` and `errors.ts`.
import {
  EngineError,
  type Capability,
  type Cursor,
  type HarnessId,
  type ImageId,
  type Page,
  type SessionId,
  type TranscriptItem,
} from "harness-bridge";

import { translatingWireErrors } from "./errors";
import { currentStatusItems, type T3ProviderSession } from "./statusItems";
import { isFoldRecord, type ContextEditRecord } from "./contextEdits";
import { completedContextEditRecordOf, toTranscriptItems, type T3TurnItem } from "./transcriptItems";
import type { UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";
import type { T3ThreadProjection } from "./wireTypes";

/** Subagent items are proven only on claude-bare: Pi has no harness subagents, Codex's collab agents are untested. */
export const CAPABILITIES: ReadonlySet<Capability> = new Set(["subagents"]);

export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = {
  "pi-bare": ["subagents"],
  "codex-bare": ["subagents"],
};

const ORCHESTRATION_HTTP_HEADERS = { "x-t3-orchestration-protocol": "2" };
const HTTP_NOT_FOUND = 404;
const HTTP_BAD_REQUEST = 400;

/** `GET /api/orchestration/threads/:id/transcript`, as far as the adapter reads it. */
type T3ThreadTranscript = { items: { item: T3TurnItem }[] };
type ThreadWithProviderSessions = T3ThreadProjection & { providerSessions: T3ProviderSession[] };

export async function transcript(
  wire: Wire,
  id: SessionId,
  opts: { cursor?: Cursor; limit?: number } = {},
): Promise<Page<TranscriptItem>> {
  const start = offsetOf(opts.cursor);
  const limit = validLimit(opts.limit);
  const { thread, runs, providerSessions } = await threadProjectionOf(wire, id);
  const harness = thread.providerInstanceId as HarnessId;
  const storedItems = await storedTranscript(wire, id);
  const items = [
    ...mapStoredItems(storedItems, harness),
    ...currentStatusItems(thread.id, providerSessions, runs),
  ];

  const end = limit === undefined ? items.length : start + limit;
  const nextCursor = end < items.length ? (String(end) as Cursor) : null;
  return { items: items.slice(start, end), nextCursor };
}

/** The bytes of a message image: a signed asset URL for attachment `id`, then its file; `not_found` when gone. */
export async function image(wire: Wire, id: ImageId): Promise<Uint8Array> {
  const { relativeUrl } = await translatingWireErrors(
    wire.call<{ relativeUrl: string }>("assets.createUrl", {
      resource: { _tag: "attachment", attachmentId: id, disposition: "inline" },
    }),
  );
  const response = await wire.http(relativeUrl);
  if (response.status === 404) throw new EngineError("not_found", `Image ${id} is not stored on the engine`);
  if (!response.ok) throw new EngineError("unavailable", `Image ${id} answered ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

/** Rejects `not_found` for an unknown session. */
function threadProjectionOf(wire: Wire, id: SessionId): Promise<ThreadWithProviderSessions> {
  const fields = ["runs", "providerSessions"];
  return translatingWireErrors(
    wire.call<ThreadWithProviderSessions>("orchestration.getThreadProjection", { threadId: id, fields }),
  );
}

/** The contract's items of stored fork items, oldest first, each mapped with the items before it. */
export function mapStoredItems(storedItems: readonly T3TurnItem[], harness: HarnessId): TranscriptItem[] {
  return mapStoredHistory(storedItems, harness).items;
}

/** A session's mapped items and its completed fold records, both oldest first: what a fold or prune record reads. */
export type MappedHistory = { items: TranscriptItem[]; foldRecords: ContextEditRecord[] };

export function mapStoredHistory(storedItems: readonly T3TurnItem[], harness: HarnessId): MappedHistory {
  const items: TranscriptItem[] = [];
  const foldRecords: ContextEditRecord[] = [];
  for (const storedItem of storedItems) {
    items.push(...toTranscriptItems(storedItem, harness, items, foldRecords));
    const record = completedContextEditRecordOf(storedItem);
    if (record !== undefined && isFoldRecord(record.toolName)) foldRecords.push(record);
  }
  return { items, foldRecords };
}

/** The thread's stored fork items, oldest first. */
export async function storedTranscript(wire: Wire, id: SessionId): Promise<T3TurnItem[]> {
  const path = `/api/orchestration/threads/${encodeURIComponent(id)}/transcript`;
  const response = await translatingWireErrors(wire.http(path, { headers: ORCHESTRATION_HTTP_HEADERS }));
  if (response.status === HTTP_NOT_FOUND) throw new EngineError("not_found", `Unknown session ${id}`);
  if (response.status === HTTP_BAD_REQUEST) {
    throw new EngineError("invalid_input", `The fork refused the transcript of ${id}: ${await response.text()}`);
  }
  if (!response.ok) throw new EngineError("unavailable", `Reading the transcript of ${id} answered ${response.status}`);
  const body = (await response.json()) as T3ThreadTranscript;
  return body.items.map((row) => row.item);
}

function offsetOf(cursor: Cursor | undefined): number {
  if (cursor === undefined) return 0;
  const isOffset = /^\d+$/.test(cursor);
  if (!isOffset) throw new EngineError("invalid_input", `Not a transcript cursor: ${cursor}`);
  return Number(cursor);
}

function validLimit(limit: number | undefined): number | undefined {
  if (limit === undefined) return undefined;
  const isPositiveInteger = Number.isInteger(limit) && limit > 0;
  if (!isPositiveInteger) throw new EngineError("invalid_input", `The limit must be a positive integer, got ${limit}`);
  return limit;
}
