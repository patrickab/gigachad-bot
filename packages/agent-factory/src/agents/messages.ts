/**
 * The vocabulary of the factory's message pools (contracts factory-pools and pools-build), pure and without I/O.
 * - The one place that builds and parses pool names (`repository/<repo>`, ...) and post addresses (`post:...`)
 * - `<repo>` and the plan store of an architect are URI-encoded; ids, keys and session ids go in unchanged
 * - `data` of a message is read through `messageData`, which leaves out what is invalid instead of failing
 * Works with `harness-bridge/message-pools` (types) and `base/decision-ask.ts` (the rules of a structured ask).
 */
import { createHash } from "node:crypto";
import type { MessageId, PoolMessage, PoolOwner, PostAddress } from "harness-bridge/message-pools";
import { compile, obj, str, type Validator } from "harness-bridge/schema";
import type { DecisionAsk } from "../answers.ts";
import { type AskParams, DECISION_ASK_PARAMS, decisionAsk } from "../base/decision-ask.ts";
import { isRecord } from "../base/util.ts";

export type PoolKindName = "repository" | "plan" | "orchestrator" | "coder" | "wave" | "architect";
/** Who is in the pools whose names start with `<name>/`. */
export interface PoolKind extends PoolOwner {
  readonly name: PoolKindName;
}
/** What the factory puts into `data` of a pool message. */
export type FactoryMessageData = { ask?: DecisionAsk; author?: "owner" | "supervisor" };

export type PoolRef =
  | { kind: "repository"; repo: string }
  | { kind: "plan"; plan: string }
  | { kind: "orchestrator"; wave: string }
  | { kind: "coder"; wave: string; key: string }
  | { kind: "coder"; task: string }
  | { kind: "wave"; wave: string }
  | { kind: "architect"; store: string };
/** `pool` of a supervisor: the name of the private pool (`orchestrator/...`, `coder/...` or `architect/...`) it supervises. */
export type PostRef =
  | { role: "planner"; repo: string }
  | { role: "orchestrator"; wave: string }
  | { role: "coder"; wave: string; key: string }
  | { role: "coder"; task: string }
  | { role: "supervisor"; session: string }
  | { role: "supervisor"; pool: string };

const POST_PREFIX = "post:";
const SESSION_PREFIX = "session/";

/** The same id for the same `parts`, in the form of a UUID as the pools demand: a repeated post under it is stored once. */
export function derivedMessageId(...parts: string[]): MessageId {
  const hex = createHash("sha256").update(JSON.stringify(parts)).digest("hex");
  const groups = [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20, 32)];
  return groups.join("-") as MessageId;
}

export function poolName(pool: PoolRef): string {
  switch (pool.kind) {
    case "repository":
      return `repository/${encodeURIComponent(pool.repo)}`;
    case "plan":
      return `plan/${pool.plan}`;
    case "orchestrator":
      return `orchestrator/${pool.wave}`;
    case "coder":
      return "task" in pool ? `coder/${pool.task}` : `coder/${pool.wave}/${pool.key}`;
    case "wave":
      return `wave/${pool.wave}`;
    case "architect":
      return `architect/${encodeURIComponent(pool.store)}`;
  }
}

export function postAddress(post: PostRef): PostAddress {
  switch (post.role) {
    case "planner":
      return `${POST_PREFIX}planner/${encodeURIComponent(post.repo)}`;
    case "orchestrator":
      return `${POST_PREFIX}orchestrator/${post.wave}`;
    case "coder":
      return `${POST_PREFIX}coder/${"task" in post ? post.task : `${post.wave}/${post.key}`}`;
    case "supervisor":
      return `${POST_PREFIX}supervisor/${"session" in post ? `${SESSION_PREFIX}${post.session}` : post.pool}`;
  }
}

/** null for a name of no known form. */
export function parsePool(name: string): PoolRef | null {
  const [kind, ...segments] = name.split("/");
  const [first, second] = segments;
  if (!first || segments.includes("")) return null;
  if (kind === "coder" && second && segments.length === 2) return { kind, wave: first, key: second };
  if (segments.length !== 1) return null;

  switch (kind) {
    case "repository": {
      const repo = decoded(first);
      return repo === null ? null : { kind, repo };
    }
    case "plan":
      return { kind, plan: first };
    case "orchestrator":
      return { kind, wave: first };
    case "coder":
      return { kind, task: first };
    case "wave":
      return { kind, wave: first };
    case "architect": {
      const store = decoded(first);
      return store === null ? null : { kind, store };
    }
    default:
      return null;
  }
}

/** null for an address of no known form. */
export function parsePost(address: string): PostRef | null {
  if (!address.startsWith(POST_PREFIX)) return null;
  const [role, ...segments] = address.slice(POST_PREFIX.length).split("/");
  const path = segments.join("/");

  if (role === "supervisor") return parseSupervisor(path);
  if (role === "planner") {
    const pool = parsePool(`repository/${path}`);
    return pool?.kind === "repository" ? { role, repo: pool.repo } : null;
  }
  if (role === "orchestrator") {
    const pool = parsePool(`orchestrator/${path}`);
    return pool?.kind === "orchestrator" ? { role, wave: pool.wave } : null;
  }
  if (role === "coder") {
    const pool = parsePool(`coder/${path}`);
    if (pool?.kind !== "coder") return null;
    return "task" in pool ? { role, task: pool.task } : { role, wave: pool.wave, key: pool.key };
  }
  return null;
}

function parseSupervisor(path: string): PostRef | null {
  if (path.startsWith(SESSION_PREFIX)) {
    const session = path.slice(SESSION_PREFIX.length);
    return session ? { role: "supervisor", session } : null;
  }
  const kind = parsePool(path)?.kind;
  const isPrivatePool = kind === "orchestrator" || kind === "coder" || kind === "architect";
  return isPrivatePool ? { role: "supervisor", pool: path } : null;
}

function decoded(encoded: string): string | null {
  try {
    return decodeURIComponent(encoded);
  } catch (error) {
    if (error instanceof URIError) return null;
    throw error;
  }
}

/** The valid parts of a message's `data`; an invalid `ask` or `author` is left out, never an error. */
export function messageData(message: Pick<PoolMessage, "data">): FactoryMessageData {
  const { data } = message;
  if (!isRecord(data)) return {};
  const ask = validAsk(data.ask);
  const { author } = data;
  const isKnownAuthor = author === "owner" || author === "supervisor";
  return { ...(ask && { ask }), ...(isKnownAuthor && { author }) };
}

const askShape = compile(obj({ question: str(), ...DECISION_ASK_PARAMS })) as Validator<AskParams>;

/** `value` as a structured ask, or null when it is none. */
function validAsk(value: unknown): DecisionAsk | null {
  if (!askShape.check(value)) return null;
  try {
    return decisionAsk(value);
  } catch {
    // the validator throws to name the broken rule; here an invalid ask is only left out
    return null;
  }
}

/** The call of the `factory` tool by which any session answers `question` to a supervisor; undefined where only the message tool can. */
export function answeringCall(question: PoolMessage): string | undefined {
  if (parsePost(question.to)?.role !== "supervisor") return undefined;
  const asker = parsePost(question.from);
  if (asker?.role === "orchestrator") return `factory({action: "waves.message", id: "${asker.wave}", question: "${question.id}", text: "..."})`;
  if (asker?.role !== "coder") return undefined;
  const task = "task" in asker ? `id: "${asker.task}"` : `wave: "${asker.wave}", key: "${asker.key}"`;
  return `factory({action: "tasks.message", ${task}, question: "${question.id}", text: "..."})`;
}
