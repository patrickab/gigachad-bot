/**
 * Topics of the user_memory plugin: the entry's data types, its error, where topics live and the reads (contract
 * user-memory-storage, owner of the paths, the reduction and the reads; `edit.ts` owns every write).
 * - Topic `a/b` is the Log `<root>/user/a/b.jsonl` of the record `fact`; its children are the logs in `<root>/user/a/b/`
 * - A topic exists when its log holds a descriptor event; the tree walk enters a folder only below an existing topic
 * - Everything else under `user/` (`.json` memories, lock files, symlinks, folders or logs that are no topic) is ignored
 * - Reads take no lock; a log line that is no action rejects with `corrupt`
 * - Segments follow `splitPath` of ts/store/paths.ts and may not end in `.lock`: the folder of topic `a.lock` would be
 *   the lock file of topic `a`'s Log
 */
import type { Dirent } from "node:fs";
import { readdir } from "node:fs/promises";
import { join } from "node:path";
import { Log, record, text, type Action } from "../log/records.ts";
import { insideRoot, resolveRoot, splitPath } from "../store/paths.ts";
import { MemoryStoreError, ifMissing } from "../util.ts";

/** The memory-store root; same meaning and default as `StoreOptions`. */
export type UserMemoryOptions = { root?: string };

export type TopicNode = { path: string; descriptor: string; factCount: number; pinned: boolean; children: TopicNode[] };
/** `at`, `by` and `why` of the fact's last change. */
export type TopicFact = { id: string; text: string; at: string; by: string; why: string };
/** `facts` in the order they were added. */
export type Topic = { path: string; descriptor: string; pinned: boolean; facts: TopicFact[] };

export type TopicEdit =
  | { op: "create"; topic: string; descriptor: string; pinned?: boolean }
  | { op: "describe"; topic: string; descriptor?: string; pinned?: boolean }
  | { op: "add"; topic: string; text: string; why: string }
  | { op: "update"; topic: string; id: string; text: string; why: string; expect?: string }
  | { op: "remove"; topic: string; id: string; why: string }
  | { op: "purge"; topic: string; id: string; why: string }
  | { op: "move"; topic: string; id?: string; to: string; why: string };

export type UserMemoryErrorCode = "invalid" | "not_found" | "exists" | "conflict" | "aborted" | "busy" | "corrupt";
export type EditResult = { ok: true; id?: string } | { ok: false; code: UserMemoryErrorCode; message: string };

export class UserMemoryError extends Error {
  readonly code: UserMemoryErrorCode;
  constructor(code: UserMemoryErrorCode, message: string) {
    super(message);
    this.name = "UserMemoryError";
    this.code = code;
  }
}

/** The memory_store that holds the topics. */
export const USER_STORE = "user";
/** The top-level topic `memory_remember` files a fact under when it names none. */
export const INBOX = "inbox";
export const INBOX_DESCRIPTOR = "Facts without a topic yet";

const LOG_SUFFIX = ".jsonl";
const LOCK_SUFFIX = ".lock";

/** A topic's log: the one-field record `fact`, no schemas, no fold. */
export const factRecord = record("fact", { describe: "One fact of a user memory topic.", fields: { text: text({ required: true }) } });
export type TopicLog = Log<typeof factRecord.fields>;

/** A topic's log reduced: what the reads answer, plus what the edits check against. */
export type TopicState = {
  /** Undefined while the topic does not exist. */
  descriptor: string | undefined;
  pinned: boolean;
  /** Live facts in add order. */
  facts: TopicFact[];
  /** Every fact id the log still holds an add line of, live or removed: the ids a purge may name. */
  addedFactIds: Set<string>;
  /** Last seq of the log, 0 when empty or missing. */
  seq: number;
  /** The number of the id the log's next add gets (`fact-<n>`). */
  nextFactNumber: number;
};

/** The segments of topic `path`; rejects a bad path with `invalid`. */
export function topicSegments(path: unknown): string[] {
  let segments: string[];
  try {
    segments = splitPath(path);
  } catch (error) {
    if (error instanceof MemoryStoreError) throw new UserMemoryError("invalid", `bad topic path: ${error.message}; use slash-separated segments of letters, digits, '.', '_' and '-'`);
    throw error;
  }
  const lockLike = segments.find((segment) => segment.endsWith(LOCK_SUFFIX));
  if (lockLike) throw new UserMemoryError("invalid", `bad topic path ${path}: segment ${lockLike} may not end in ${LOCK_SUFFIX}; choose another name`);
  return segments;
}

/** `<root>/user`. */
export function userStoreDir(root: string): string {
  return join(root, USER_STORE);
}

/** The topic's log file; rejects with `invalid` when a symlink takes it out of the root. */
export async function topicFile(root: string, segments: readonly string[]): Promise<string> {
  const parent = segments.slice(0, -1);
  return insideRootOrInvalid(root, segments, join(userStoreDir(root), ...parent, `${segments.at(-1)}${LOG_SUFFIX}`));
}

/** The folder of the topic's children. */
export function topicFolder(root: string, segments: readonly string[]): string {
  return join(userStoreDir(root), ...segments);
}

async function insideRootOrInvalid(root: string, segments: readonly string[], path: string): Promise<string> {
  try {
    return await insideRoot(root, path);
  } catch (error) {
    if (error instanceof MemoryStoreError) throw new UserMemoryError("invalid", `bad topic path ${segments.join("/")}: ${error.message}`);
    throw error;
  }
}

export function topicLog(file: string): TopicLog {
  return new Log(factRecord, file, {});
}

/** The reduced state of the log `file`; a missing file is a topic that does not exist. */
export async function readTopicState(file: string): Promise<TopicState> {
  try {
    return reduceTopic(await topicLog(file).since(0));
  } catch (error) {
    const isCorrupt = error instanceof MemoryStoreError && error.code === "corrupt";
    if (isCorrupt) throw new UserMemoryError("corrupt", error.message);
    throw error;
  }
}

/** The topic's state after `actions`, in seq order (contract user-memory-storage, reduction). */
export function reduceTopic(actions: readonly Action[]): TopicState {
  const state: TopicState = { descriptor: undefined, pinned: false, facts: [], addedFactIds: new Set(), seq: 0, nextFactNumber: 1 };
  const live = new Map<string, TopicFact>();
  for (const action of actions) {
    state.seq = action.seq;
    if (action.id !== undefined) state.nextFactNumber = Math.max(state.nextFactNumber, factNumber(action.id) + 1);
    if (action.op === "event") applyDescriptorEvent(state, action.data ?? {});
    if (action.op === "add") {
      live.set(action.id as string, factOf(action));
      state.addedFactIds.add(action.id as string);
    }
    if (action.op === "edit" && live.has(action.id as string)) live.set(action.id as string, factOf(action));
    if (action.op === "remove" || action.op === "purge") live.delete(action.id as string);
  }
  // A Map keeps insertion order and `set` on an existing key keeps its place: add order.
  state.facts = [...live.values()];
  return state;
}

const DESCRIPTOR_KEYS: ReadonlySet<string> = new Set(["descriptor", "pinned"]);

/** Sets descriptor and pinned from a descriptor event; an event with any other data key is ignored. */
function applyDescriptorEvent(state: TopicState, data: Record<string, unknown>): void {
  const isDescriptorEvent = Object.keys(data).every((key) => DESCRIPTOR_KEYS.has(key));
  if (!isDescriptorEvent) return;
  if (typeof data.descriptor === "string") state.descriptor = data.descriptor;
  if (typeof data.pinned === "boolean") state.pinned = data.pinned;
}

function factOf(action: Action): TopicFact {
  const factText = action.data?.text;
  if (typeof factText !== "string") throw new UserMemoryError("corrupt", `topic log line seq ${action.seq} (${action.op} ${action.id}) has no text`);
  return { id: action.id as string, text: factText, at: action.at, by: action.by, why: action.reason ?? "" };
}

function factNumber(id: string): number {
  return Number(id.slice(id.lastIndexOf("-") + 1)) || 0;
}

export function isExistingTopic(state: TopicState): boolean {
  return state.descriptor !== undefined;
}

/** The state of an existing topic; rejects with `not_found` when it does not exist. */
async function existingTopicState(root: string, segments: readonly string[]): Promise<TopicState> {
  const state = await readTopicState(await topicFile(root, segments));
  if (!isExistingTopic(state)) throw new UserMemoryError("not_found", `no topic ${segments.join("/")}; list the topics with the tree`);
  return state;
}

/** The children of `path` (the top level without it), all levels below. */
export async function topicTree(path: string | undefined, options: UserMemoryOptions): Promise<TopicNode[]> {
  const root = resolveRoot(options.root);
  if (path === undefined) return childNodes(root, []);
  const segments = topicSegments(path);
  await existingTopicState(root, segments);
  await insideRootOrInvalid(root, segments, topicFolder(root, segments));
  return childNodes(root, segments);
}

export async function readTopic(path: string, options: UserMemoryOptions): Promise<Topic> {
  const root = resolveRoot(options.root);
  const segments = topicSegments(path);
  const state = await existingTopicState(root, segments);
  return { path: segments.join("/"), descriptor: state.descriptor as string, pinned: state.pinned, facts: state.facts };
}

/** The topics whose logs lie in the folder of `parent`, sorted by their last segment in code-unit order. */
async function childNodes(root: string, parent: readonly string[]): Promise<TopicNode[]> {
  const folder = topicFolder(root, parent);
  const entries: Dirent[] = await ifMissing(readdir(folder, { withFileTypes: true }), []);
  const names = entries.filter(isLogEntry).map((entry) => entry.name.slice(0, -LOG_SUFFIX.length)).filter(isTopicSegment).sort();
  const folderNames = new Set(entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name));
  const nodes = await Promise.all(names.map((name) => topicNode(root, [...parent, name], folderNames.has(name))));
  return nodes.filter((node) => node !== undefined);
}

/** Symlinks are neither files nor folders to `Dirent`, so the walk never follows one. */
function isLogEntry(entry: Dirent): boolean {
  return entry.isFile() && entry.name.endsWith(LOG_SUFFIX);
}

function isTopicSegment(name: string): boolean {
  try {
    topicSegments(name);
    return true;
  } catch (error) {
    if (error instanceof UserMemoryError) return false;
    throw error;
  }
}

async function topicNode(root: string, segments: string[], hasFolder: boolean): Promise<TopicNode | undefined> {
  const state = await readTopicState(join(topicFolder(root, segments.slice(0, -1)), `${segments.at(-1)}${LOG_SUFFIX}`));
  if (!isExistingTopic(state)) return undefined;
  const children = hasFolder ? await childNodes(root, segments) : [];
  return { path: segments.join("/"), descriptor: state.descriptor as string, factCount: state.facts.length, pinned: state.pinned, children };
}
