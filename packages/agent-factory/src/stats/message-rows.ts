/**
 * The messages of `figures.export`: one row per message the factory's pools still store, without what it says.
 * - The pools keep a settled message for 30 days, so an export has to come more often
 * - A row is final only once its message is settled and, for a question, answered: later exports repeat the open ones
 */
import type { MessageTrace } from "../agents/message-host.ts";
import { parsePool, parsePost, type PoolRef } from "../agents/messages.ts";
import type { FiguresMessageRow, MessageRole } from "../answers.ts";

type Party = { role: MessageRole | null; task: string | null };

/**
 * The messages sent, settled or answered at or after `fromMs`, and all that are still undelivered.
 * `taskIds`: by `<wave>/<key>`.
 */
export function messageRows(traces: readonly MessageTrace[], taskIds: ReadonlyMap<string, string>, fromMs: number): FiguresMessageRow[] {
  const answeredAt = new Map(traces.flatMap(({ question, at }) => (question === null ? [] : [[question as string, at] as const])));
  const rows = traces.map((trace) => messageRow(trace, answeredAt.get(trace.id) ?? null, taskIds));
  return rows.filter((row) => row.outcome === null || [row.sentAt, row.settledAt, row.answeredAt].some((at) => at !== null && Date.parse(at) >= fromMs));
}

function messageRow(trace: MessageTrace, answeredAt: string | null, taskIds: ReadonlyMap<string, string>): FiguresMessageRow {
  const { id, kind, at: sentAt, settledAt, outcome } = trace;
  const pool = parsePool(trace.pool);
  const from = partyOf(trace.from, pool, taskIds);
  const to = partyOf(trace.to, pool, taskIds);
  return {
    id,
    kind,
    pool: trace.pool.split("/")[0]!,
    wave: pool !== null && "wave" in pool ? pool.wave : null,
    fromRole: from.role,
    toRole: to.role,
    fromTask: from.task,
    toTask: to.task,
    sentAt,
    settledAt,
    outcome,
    settleMs: msBetween(sentAt, settledAt),
    answeredAt,
    answerMs: msBetween(sentAt, answeredAt),
  };
}

function partyOf(address: string, pool: PoolRef | null, taskIds: ReadonlyMap<string, string>): Party {
  const post = parsePost(address);
  if (post === null) return { role: roleOfSession(pool), task: null };
  if (post.role !== "coder") return { role: post.role, task: null };
  return { role: "coder", task: "task" in post ? post.task : (taskIds.get(`${post.wave}/${post.key}`) ?? post.key) };
}

/** Only reviewers and architects are addressed by their session, each in its own kind of pool. */
function roleOfSession(pool: PoolRef | null): MessageRole | null {
  if (pool?.kind === "wave") return "reviewer";
  return pool?.kind === "architect" ? "architect" : null;
}

function msBetween(start: string, end: string | null): number | null {
  return end === null ? null : Date.parse(end) - Date.parse(start);
}
