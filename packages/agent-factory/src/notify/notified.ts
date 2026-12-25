/**
 * The sendings of notices so far (invariant 12: once per event, across restarts of the session or of Pi):
 * `notified.jsonl`, a `Log` with one `sending` item per sending. A key's first line is its delivery, more are reminders.
 * - `claimSendings` adds before the send, so a crash loses at most one look's sendings, never doubles one;
 *   it is one compare-and-append (`Log.appendWith`), so two sessions racing for a sending make it once
 * - A sending that failed is undone by its item's id (`releaseSendings`), never by its key: other sendings of the key stay
 * - A notice that `covers` other keys (blocks of one cause) is claimed with them, all or none: each is delivered once
 */
import { join } from "node:path";
import type { Notice } from "./notify.ts";
import { factoryHome } from "../base/settings.ts";
import { line, Log, record } from "memory-store";

const BY = "factory";

export function notifiedPath(): string {
  return join(factoryHome(), "notified.jsonl");
}

const sending = record("sending", { describe: "one sending of a notice", fields: { key: line({ required: true }) } });

const sendingsLog = () => new Log(sending, notifiedPath(), {});

/** How often a notice was sent and when, first and last (epoch ms). */
export type Sending = { count: number; first: number; last: number };

export async function readDelivered(): Promise<Map<string, Sending>> {
  const sendings = new Map<string, Sending>();
  for (const item of await sendingsLog().state()) {
    const at = Date.parse(item.at);
    const seen = sendings.get(item.key);
    sendings.set(item.key, seen === undefined ? { count: 1, first: at, last: at } : { count: seen.count + 1, first: seen.first, last: at });
  }
  return sendings;
}

type Claimable = Pick<Notice, "key" | "covers"> & { sent?: number };

/** A claimed notice with the ids of its sendings: its key's, then those of the keys it covers. */
export type Claimed<N> = { notice: N; sendings: string[] };

/** The keys one sending of `notice` delivers. */
const deliveredKeys = (notice: Claimable): string[] => [notice.key, ...(notice.covers ?? [])];

/**
 * Records a sending of each of `notices` whose key was sent `sent` times so far (0 when unset: a first delivery) and
 * answers them, in order; one sent meanwhile by another session is left out. A notice's `covers` are first sendings
 * claimed with its key: one of them sent already leaves the notice out.
 */
export async function claimSendings<N extends Claimable>(notices: readonly N[]): Promise<Claimed<N>[]> {
  if (notices.length === 0) return [];
  let claimed: N[] = [];
  const added = await sendingsLog().appendWith(({ items }) => {
    const sentByKey = Map.groupBy(items, (item) => item.key);
    const sendings = (key: string) => sentByKey.get(key)?.length ?? 0;
    const isClaimable = (notice: N) => sendings(notice.key) === (notice.sent ?? 0) && (notice.covers ?? []).every((key) => sendings(key) === 0);
    claimed = notices.filter(isClaimable);
    return claimed.flatMap(deliveredKeys).map((key) => ({ op: "add" as const, data: { key } }));
  }, BY);
  const ids = (added ?? []).map((action) => action.id as string);
  return claimed.map((notice) => ({ notice, sendings: ids.splice(0, deliveredKeys(notice).length) }));
}

/** `claimSendings` for a caller that never undoes its claim: the claimed notices alone. */
export async function claimNotices<N extends Claimable>(notices: readonly N[]): Promise<N[]> {
  return (await claimSendings(notices)).map(({ notice }) => notice);
}

/** Undoes the claims of `sendings` (ids) that reached nobody: their keys are due again. One undone already is skipped. */
export async function releaseSendings(sendings: readonly string[]): Promise<void> {
  const released = new Set(sendings);
  await sendingsLog().appendWith(({ items }) => items.filter((item) => released.has(item.id)).map(({ id }) => ({ op: "remove" as const, id, reason: "not delivered" })), BY);
}
