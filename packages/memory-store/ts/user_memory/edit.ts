/** Edits of the user memory: creates, describes and moves topics, and adds, changes, moves and erases their facts. */
import { lstat, mkdir, readFile, rename, rm } from "node:fs/promises";
import { dirname, join } from "node:path";
import {
  LOCKS_DIR,
  createMemoryStore,
  ifMissing,
  isBusy,
  isMemoryStore,
  itemId,
  resolveRoot,
  shown,
  withLock,
  writeAtomic,
  type Change,
} from "../plugin-kit.ts";
import {
  INBOX,
  INBOX_DESCRIPTOR,
  UserMemoryError,
  factRecord,
  isExistingTopic,
  readTopicState,
  reduceTopic,
  topicFile,
  topicFolder,
  topicLog,
  topicSegments,
  userStoreDir,
  type EditResult,
  type TopicEdit,
  type TopicFact,
  type TopicState,
  type UserMemoryOptions,
} from "./topics.ts";

const WRITER_LOCK_NAME = "user_memory.lock";
const WRITER_LOCK_WAIT_MS = 10_000;
const DIRECTORY_MODE = 0o700;
/** The leading dot keeps it out of every topic path and listing. */
const PENDING_MOVE_FILE = ".pending_topic_move";
const PENDING_MOVE_MODE = 0o600;

type FactChange = Change<typeof factRecord.fields>;
type EditFields = Record<string, unknown>;

/** A topic as the call's earlier applied edits leave it. */
type PlannedTopic = {
  /** The topic's path now, after the call's earlier topic moves. */
  path: string;
  segments: string[];
  /** The number of the call's topic moves renamed on disk before this topic's batch is written. */
  phase: number;
  /** The log and child folder as they lie when the batch is written. */
  file: string;
  folder: string;
  /** The log's last seq when the batch is written, as this call read it. */
  readSeq: number;
  state: TopicState;
  /** Topics whose batch must land before this one's: the targets of its fact moves. */
  writtenAfter: Set<PlannedTopic>;
};
type PlannedWrite = { topic: PlannedTopic; change: FactChange };
type TopicMove = { from: string; to: string; why: string };
/** `seq`: the last seq of the topic's log before the move. */
type PendingMove = TopicMove & { actor: string; seq: number };
/** Checks one edit against `plan` and records its changes there; answers the fact id it creates. */
type OpHandler = (edit: EditFields, plan: Plan) => Promise<string | undefined>;

/**
 * Applies `edits` in order and answers one result per edit; when an edit fails, no edit naming the same `topic` applies.
 * Rejects with `invalid` (no actor or no list), `busy` (another writer holds the memory) or `corrupt` (a damaged file).
 */
export async function editTopics(edits: TopicEdit[], options: UserMemoryOptions & { actor: string }): Promise<EditResult[]> {
  if (typeof options.actor !== "string" || options.actor === "") throw new UserMemoryError("invalid", `actor must be a non-empty string, got ${shown(options.actor)}`);
  if (!Array.isArray(edits)) throw new UserMemoryError("invalid", `edits must be a list, got ${shown(edits)}`);
  const root = resolveRoot(options.root);
  try {
    return await withWriterLock(root, async () => {
      await finishPendingMove(root);
      return editLocked(root, edits, options.actor);
    });
  } catch (error) {
    if (isBusy(error)) throw new UserMemoryError("busy", `${(error as Error).message}; try again shortly`);
    throw error;
  }
}

async function withWriterLock<T>(root: string, act: () => Promise<T>): Promise<T> {
  const locksDir = join(root, LOCKS_DIR);
  await mkdir(locksDir, { recursive: true, mode: DIRECTORY_MODE });
  const lockPath = join(locksDir, WRITER_LOCK_NAME);
  const busy = `the user memory in ${root} is locked by another writer`;
  return withLock(lockPath, busy, WRITER_LOCK_WAIT_MS, act);
}

type GroupFailure = { index: number; error: UserMemoryError };

async function editLocked(root: string, edits: unknown[], actor: string): Promise<EditResult[]> {
  const groups = edits.map(groupKey);
  const diskStates = new Map<string, Promise<TopicState>>();
  const failures = new Map<string, GroupFailure>();
  for (;;) {
    const plan = new Plan(root, diskStates);
    const outcome = await checkEdits(edits, groups, failures, plan);
    if ("failure" in outcome) {
      failures.set(groups[outcome.failure.index]!, outcome.failure);
      continue;
    }
    await writePlan(root, plan, actor);
    return edits.map((_, index) => resultOf(index, groups[index]!, failures, outcome.factIds[index]));
  }
}

/** The key of the edits that apply together or not at all; an edit without a string topic stands alone. */
function groupKey(edit: unknown, index: number): string {
  const topic = isEditObject(edit) ? edit.topic : undefined;
  return typeof topic === "string" ? topic : `\0edit ${index}`;
}

/** Checks the edits of the groups that have not failed, in call order; stops at the first edit that fails. */
async function checkEdits(
  edits: unknown[],
  groups: string[],
  failures: ReadonlyMap<string, GroupFailure>,
  plan: Plan,
): Promise<{ factIds: (string | undefined)[] } | { failure: GroupFailure }> {
  const factIds: (string | undefined)[] = [];
  for (const [index, edit] of edits.entries()) {
    if (failures.has(groups[index]!)) continue;
    try {
      factIds[index] = await checkEdit(edit, plan);
    } catch (error) {
      const isEditFailure = error instanceof UserMemoryError && error.code !== "busy" && error.code !== "corrupt";
      if (!isEditFailure) throw error;
      return { failure: { index, error } };
    }
  }
  return { factIds };
}

function resultOf(index: number, group: string, failures: ReadonlyMap<string, GroupFailure>, factId: string | undefined): EditResult {
  const failure = failures.get(group);
  if (failure?.index === index) return { ok: false, code: failure.error.code, message: failure.error.message };
  if (failure) {
    const topic = group.startsWith("\0") ? "" : ` on topic ${group}`;
    return { ok: false, code: "aborted", message: `not applied: edit ${failure.index + 1} of the call failed${topic}; fix it and send the topic's edits again` };
  }
  return factId === undefined ? { ok: true } : { ok: true, id: factId };
}

function isEditObject(edit: unknown): edit is EditFields {
  return typeof edit === "object" && edit !== null && !Array.isArray(edit);
}

async function checkEdit(edit: unknown, plan: Plan): Promise<string | undefined> {
  if (!isEditObject(edit)) throw new UserMemoryError("invalid", `an edit must be an object with op and topic, got ${shown(edit)}`);
  const handler = Object.hasOwn(OPS, String(edit.op)) ? OPS[String(edit.op)] : undefined;
  if (!handler) throw new UserMemoryError("invalid", `unknown op ${shown(edit.op)}; use one of the documented edit ops`);
  return handler(edit, plan);
}

function isAtOrBelow(path: string, ancestor: string): boolean {
  return path === ancestor || path.startsWith(`${ancestor}/`);
}

/** `path` with its leading `from` replaced by `to`; `path` lies at or below `from`. */
function rebased(path: string, from: string, to: string): string {
  return to + path.slice(from.length);
}

async function existsOnDisk(path: string): Promise<boolean> {
  return ifMissing(lstat(path).then(() => true), false);
}

/** The call's view of the topics while checking, and the changes and topic moves it will write. */
class Plan {
  readonly writes: PlannedWrite[] = [];
  readonly moves: TopicMove[] = [];
  private readonly topics = new Map<string, PlannedTopic>();

  constructor(
    private readonly root: string,
    private readonly diskStates: Map<string, Promise<TopicState>>,
  ) {}

  /** The topic at `path`, existing or not; a bad path is `invalid`, one moved away earlier in the call `not_found`. */
  async topic(path: unknown): Promise<PlannedTopic> {
    const segments = topicSegments(path);
    const key = segments.join("/");
    const movedAway = this.moves.find((move) => isAtOrBelow(key, move.from));
    if (movedAway) throw new UserMemoryError("not_found", `no topic ${key}: topic ${movedAway.from} was moved to ${movedAway.to} earlier in this call; use the new path`);
    return this.topics.get(key) ?? (await this.load(key));
  }

  write(topic: PlannedTopic, change: FactChange): void {
    this.writes.push({ topic, change });
  }

  /** Makes `target`'s batch land before `source`'s; refuses when the call already needs the opposite order. */
  writeBefore(target: PlannedTopic, source: PlannedTopic): void {
    const isOrderPossible = target.phase <= source.phase && !mustPrecede(source, target);
    if (!isOrderPossible) {
      throw new UserMemoryError("invalid", `moving a fact from ${source.path} to ${target.path} needs ${target.path} written before ${source.path}, which earlier edits of this call rule out; send it in a separate call`);
    }
    source.writtenAfter.add(target);
  }

  /** Whether files that are no topic lie where `target` (no topic) would be renamed to. */
  async isOccupied(target: PlannedTopic): Promise<boolean> {
    // A path emptied by an earlier move of the call holds nothing: its files moved along.
    if (target.phase > 0) return false;
    return (await existsOnDisk(target.file)) || (await existsOnDisk(target.folder));
  }

  /** Moves `topic` and the planned topics below it to the path `to`. */
  moveTopic(topic: PlannedTopic, to: string, why: string): void {
    const from = topic.path;
    // Planned topics at the target are missing ones looked up while checking; the moved subtree takes their place.
    for (const key of [...this.topics.keys()]) if (isAtOrBelow(key, to)) this.topics.delete(key);
    const subtree = [...this.topics.values()].filter((planned) => isAtOrBelow(planned.path, from));
    for (const planned of subtree) {
      this.topics.delete(planned.path);
      planned.path = rebased(planned.path, from, to);
      planned.segments = planned.path.split("/");
      this.topics.set(planned.path, planned);
    }
    this.moves.push({ from, to, why });
  }

  /** The state of `file` on disk when this call first read it. */
  diskState(file: string): Promise<TopicState> {
    let state = this.diskStates.get(file);
    if (!state) {
      state = readTopicState(file);
      this.diskStates.set(file, state);
    }
    return state;
  }

  private async load(key: string): Promise<PlannedTopic> {
    const origin = this.originOf(key);
    const segments = origin.path.split("/");
    const file = await topicFile(this.root, segments);
    const diskState = origin.phase === 0 ? await this.diskState(file) : reduceTopic([]);
    const topic: PlannedTopic = {
      path: key,
      segments: key.split("/"),
      phase: origin.phase,
      file,
      folder: topicFolder(this.root, segments),
      readSeq: diskState.seq,
      state: structuredClone(diskState),
      writtenAfter: new Set(),
    };
    this.topics.set(key, topic);
    return topic;
  }

  /**
   * Where the topic now at `path` lies on disk: before every move (phase 0), or, when a move emptied its path, right
   * after that move (phase = the move's number), at the path it had then.
   */
  private originOf(path: string): { phase: number; path: string } {
    let pathThen = path;
    for (let index = this.moves.length - 1; index >= 0; index--) {
      const move = this.moves[index]!;
      if (isAtOrBelow(pathThen, move.to)) pathThen = rebased(pathThen, move.to, move.from);
      else if (isAtOrBelow(pathThen, move.from)) return { phase: index + 1, path: pathThen };
    }
    return { phase: 0, path: pathThen };
  }
}

/** Whether `earlier` must be written before `later`, directly or through other topics. */
function mustPrecede(earlier: PlannedTopic, later: PlannedTopic): boolean {
  const pending = [...later.writtenAfter];
  const seen = new Set<PlannedTopic>();
  while (pending.length > 0) {
    const topic = pending.pop()!;
    if (topic === earlier) return true;
    if (seen.has(topic)) continue;
    seen.add(topic);
    pending.push(...topic.writtenAfter);
  }
  return false;
}

async function writePlan(root: string, plan: Plan, actor: string): Promise<void> {
  if (plan.writes.length === 0 && plan.moves.length === 0) return;
  if (!(await isMemoryStore(userStoreDir(root)))) await createMemoryStore("user", [], { root });
  const batches = Map.groupBy(plan.writes, (write) => write.topic);
  for (let phase = 0; phase <= plan.moves.length; phase++) {
    if (phase > 0) await moveTopicOnDisk(root, plan.moves[phase - 1]!, actor);
    const topics = inWriteOrder([...batches.keys()].filter((topic) => topic.phase === phase));
    for (const topic of topics) await writeBatch(topic, batches.get(topic)!.map((write) => write.change), actor);
  }
}

/** `topics` in the order the call first changed them, each moved behind the topics it must follow. */
function inWriteOrder(topics: PlannedTopic[]): PlannedTopic[] {
  const pending = [...topics];
  const ordered: PlannedTopic[] = [];
  while (pending.length > 0) {
    const nextIndex = pending.findIndex((topic) => [...topic.writtenAfter].every((earlier) => !pending.includes(earlier)));
    ordered.push(...pending.splice(nextIndex, 1));
  }
  return ordered;
}

async function writeBatch(topic: PlannedTopic, changes: FactChange[], actor: string): Promise<void> {
  await mkdir(dirname(topic.file), { recursive: true, mode: DIRECTORY_MODE });
  await topicLog(topic.file).appendWith((view) => {
    if (view.seq !== topic.readSeq) throw new UserMemoryError("busy", `topic ${topic.path} changed outside the writer lock; try again`);
    return changes;
  }, actor);
}

async function moveTopicOnDisk(root: string, move: TopicMove, actor: string): Promise<void> {
  const { seq } = await readTopicState(await topicFile(root, move.from.split("/")));
  const pendingMove: PendingMove = { ...move, actor, seq };
  await writeAtomic(pendingMoveFile(root), JSON.stringify(pendingMove), PENDING_MOVE_MODE);
  await finishPendingMove(root);
}

function pendingMoveFile(root: string): string {
  return join(userStoreDir(root), PENDING_MOVE_FILE);
}

async function readPendingMove(root: string): Promise<PendingMove | undefined> {
  const file = pendingMoveFile(root);
  const text = await ifMissing(readFile(file, "utf8"), undefined);
  if (text === undefined) return undefined;
  try {
    const move = JSON.parse(text) as PendingMove;
    topicSegments(move.from);
    topicSegments(move.to);
    return move;
  } catch (error) {
    throw new UserMemoryError("corrupt", `${file} holds no topic move: ${(error as Error).message}`);
  }
}

/** Completes the topic move that is under way, from whichever step it reached; does nothing without one. */
async function finishPendingMove(root: string): Promise<void> {
  const move = await readPendingMove(root);
  if (!move) return;
  await moveLog(root, move);
  await moveChildren(root, move);
  await rm(pendingMoveFile(root));
}

/** Leaves the topic where it is when `to` was taken or lost its parent since the move began. */
async function moveLog(root: string, move: PendingMove): Promise<void> {
  const to = move.to.split("/");
  const parent = to.slice(0, -1);
  const fromFile = await topicFile(root, move.from.split("/"));
  const toFile = await topicFile(root, to);
  const hasParent = parent.length === 0 || (await existsOnDisk(await topicFile(root, parent)));
  const isTargetOpen = hasParent && !(await existsOnDisk(toFile));
  if (!isTargetOpen || !(await existsOnDisk(fromFile))) return;

  const isMoveLogged = (await readTopicState(fromFile)).seq > move.seq;
  if (!isMoveLogged) {
    await topicLog(fromFile).event({ moved_from: move.from, moved_to: move.to, why: move.why }, move.actor);
  }
  await mkdir(dirname(toFile), { recursive: true, mode: DIRECTORY_MODE });
  await rename(fromFile, toFile);
}

/** Brings the child topics after their moved parent; where they cannot follow, a new topic at `from` keeps them readable. */
async function moveChildren(root: string, move: PendingMove): Promise<void> {
  const from = move.from.split("/");
  const to = move.to.split("/");
  const fromFile = await topicFile(root, from);
  const fromFolder = topicFolder(root, from);
  const toFolder = topicFolder(root, to);
  // A crash while the topic below is written leaves a log at `from` that holds no topic yet.
  const areChildrenLeftBehind = (await existsOnDisk(fromFolder)) && !isExistingTopic(await readTopicState(fromFile));
  if (!areChildrenLeftBehind) return;

  const canFollow = (await existsOnDisk(await topicFile(root, to))) && !(await existsOnDisk(toFolder));
  if (canFollow) await rename(fromFolder, toFolder);
  else await topicLog(fromFile).event({ descriptor: `Subtopics left behind when the topic moved to ${move.to}` }, move.actor);
}

/** Fails with `invalid` when `edit` holds a key `allowed` does not name; a key set to undefined counts as absent. */
function checkKeys(edit: EditFields, allowed: readonly string[]): void {
  const unknown = Object.keys(edit).find((key) => edit[key] !== undefined && key !== "op" && !allowed.includes(key));
  if (unknown) throw new UserMemoryError("invalid", `this edit takes no ${unknown}; it takes ${allowed.join(", ")}`);
}

function isOneLine(value: unknown): value is string {
  return typeof value === "string" && value.trim() !== "" && !/[\r\n]/.test(value);
}

function descriptorOf(value: unknown): string {
  if (!isOneLine(value)) throw new UserMemoryError("invalid", `descriptor must be one non-empty line saying what belongs in the topic, got ${shown(value)}`);
  return value;
}

function whyOf(value: unknown): string {
  if (!isOneLine(value)) throw new UserMemoryError("invalid", `why must be one non-empty line saying why the change is made, got ${shown(value)}`);
  return value;
}

function textOf(value: unknown): string {
  const isText = typeof value === "string" && value.trim() !== "";
  if (!isText) throw new UserMemoryError("invalid", `text must be a non-empty string holding the fact, got ${shown(value)}`);
  return value;
}

function pinnedOf(value: unknown): boolean | undefined {
  if (value !== undefined && typeof value !== "boolean") throw new UserMemoryError("invalid", `pinned must be true or false, got ${shown(value)}`);
  return value;
}

function expectOf(value: unknown): string | undefined {
  if (value !== undefined && typeof value !== "string") throw new UserMemoryError("invalid", `expect must be the fact's text as you last read it, got ${shown(value)}`);
  return value;
}

function factIdOf(value: unknown): string {
  if (typeof value !== "string" || value === "") throw new UserMemoryError("invalid", `id must be a fact id like fact-1, got ${shown(value)}`);
  return value;
}

function requireTopic(topic: PlannedTopic): void {
  if (!isExistingTopic(topic.state)) throw new UserMemoryError("not_found", `no topic ${topic.path}; create the topic first`);
}

async function requireParent(plan: Plan, segments: readonly string[]): Promise<void> {
  if (segments.length === 1) return;
  const parent = await plan.topic(segments.slice(0, -1).join("/"));
  if (!isExistingTopic(parent.state)) throw new UserMemoryError("not_found", `no parent topic ${parent.path}; create it first`);
}

function liveFact(topic: PlannedTopic, id: string): TopicFact {
  const fact = topic.state.facts.find((candidate) => candidate.id === id);
  if (!fact) throw new UserMemoryError("not_found", `no fact ${id} in topic ${topic.path}; read the topic for its fact ids`);
  return fact;
}

function dropFact(topic: PlannedTopic, id: string): void {
  topic.state.facts = topic.state.facts.filter((fact) => fact.id !== id);
}

function setDescriptor(plan: Plan, topic: PlannedTopic, descriptor: string | undefined, pinned: boolean | undefined): void {
  if (descriptor !== undefined) topic.state.descriptor = descriptor;
  if (pinned !== undefined) topic.state.pinned = pinned;
  const data = { ...(descriptor === undefined ? {} : { descriptor }), ...(pinned === undefined ? {} : { pinned }) };
  plan.write(topic, { op: "event", data });
}

/** Records a new fact in `topic`; answers the id it will have once written. */
function appendFact(plan: Plan, topic: PlannedTopic, text: string, why: string): string {
  const id = itemId(factRecord.name, topic.state.nextFactNumber++);
  topic.state.facts.push({ id, text, at: "", by: "", why });
  topic.state.addedFactIds.add(id);
  plan.write(topic, { op: "add", data: { text }, reason: why });
  return id;
}

async function createTopic(edit: EditFields, plan: Plan): Promise<undefined> {
  checkKeys(edit, ["topic", "descriptor", "pinned"]);
  const topic = await plan.topic(edit.topic);
  const descriptor = descriptorOf(edit.descriptor);
  const pinned = pinnedOf(edit.pinned);
  if (isExistingTopic(topic.state)) throw new UserMemoryError("exists", `topic ${topic.path} exists already; add to it or describe it instead`);
  await requireParent(plan, topic.segments);
  setDescriptor(plan, topic, descriptor, pinned);
  return undefined;
}

async function describeTopic(edit: EditFields, plan: Plan): Promise<undefined> {
  checkKeys(edit, ["topic", "descriptor", "pinned"]);
  const topic = await plan.topic(edit.topic);
  const descriptor = edit.descriptor === undefined ? undefined : descriptorOf(edit.descriptor);
  const pinned = pinnedOf(edit.pinned);
  if (descriptor === undefined && pinned === undefined) throw new UserMemoryError("invalid", `describe needs a descriptor, pinned or both`);
  requireTopic(topic);
  setDescriptor(plan, topic, descriptor, pinned);
  return undefined;
}

async function addFact(edit: EditFields, plan: Plan): Promise<string> {
  checkKeys(edit, ["topic", "text", "why"]);
  const topic = await plan.topic(edit.topic);
  const text = textOf(edit.text);
  const why = whyOf(edit.why);
  const isMissingInbox = topic.path === INBOX && !isExistingTopic(topic.state);
  if (isMissingInbox) setDescriptor(plan, topic, INBOX_DESCRIPTOR, undefined);
  if (!isExistingTopic(topic.state)) throw new UserMemoryError("not_found", `no topic ${topic.path}; create the topic first, or add to ${INBOX}`);
  return appendFact(plan, topic, text, why);
}

async function updateFact(edit: EditFields, plan: Plan): Promise<undefined> {
  checkKeys(edit, ["topic", "id", "text", "why", "expect"]);
  const topic = await plan.topic(edit.topic);
  const id = factIdOf(edit.id);
  const text = textOf(edit.text);
  const why = whyOf(edit.why);
  const expected = expectOf(edit.expect);
  requireTopic(topic);
  const fact = liveFact(topic, id);
  const isChangedSinceRead = expected !== undefined && expected !== fact.text;
  if (isChangedSinceRead) throw new UserMemoryError("conflict", `fact ${id} in topic ${topic.path} changed since you read it; read the topic again and update its current text`);
  Object.assign(fact, { text, why });
  plan.write(topic, { op: "edit", id, data: { text }, reason: why });
  return undefined;
}

async function removeFact(edit: EditFields, plan: Plan): Promise<undefined> {
  checkKeys(edit, ["topic", "id", "why"]);
  const topic = await plan.topic(edit.topic);
  const id = factIdOf(edit.id);
  const why = whyOf(edit.why);
  requireTopic(topic);
  liveFact(topic, id);
  dropFact(topic, id);
  plan.write(topic, { op: "remove", id, reason: why });
  return undefined;
}

async function purgeFact(edit: EditFields, plan: Plan): Promise<undefined> {
  checkKeys(edit, ["topic", "id", "why"]);
  const topic = await plan.topic(edit.topic);
  const id = factIdOf(edit.id);
  const why = whyOf(edit.why);
  requireTopic(topic);
  if (!topic.state.addedFactIds.has(id)) throw new UserMemoryError("not_found", `topic ${topic.path} holds no fact ${id} to purge; read the topic for its fact ids`);
  dropFact(topic, id);
  topic.state.addedFactIds.delete(id);
  plan.write(topic, { op: "purge", id, reason: why });
  return undefined;
}

async function move(edit: EditFields, plan: Plan): Promise<string | undefined> {
  checkKeys(edit, ["topic", "id", "to", "why"]);
  return edit.id === undefined ? moveTopic(edit, plan) : moveFact(edit, plan);
}

async function moveFact(edit: EditFields, plan: Plan): Promise<string> {
  const source = await plan.topic(edit.topic);
  const id = factIdOf(edit.id);
  const why = whyOf(edit.why);
  requireTopic(source);
  const fact = liveFact(source, id);
  const target = await plan.topic(edit.to);
  if (target === source) throw new UserMemoryError("invalid", `fact ${id} is in topic ${source.path} already; move it to another topic`);
  requireTopic(target);
  // A crash between the two logs then leaves the fact in both, never in neither.
  plan.writeBefore(target, source);
  const newId = appendFact(plan, target, fact.text, why);
  dropFact(source, id);
  plan.write(source, { op: "remove", id, reason: why });
  return newId;
}

async function moveTopic(edit: EditFields, plan: Plan): Promise<undefined> {
  const topic = await plan.topic(edit.topic);
  const to = topicSegments(edit.to);
  const why = whyOf(edit.why);
  requireTopic(topic);
  const toPath = to.join("/");
  if (isAtOrBelow(toPath, topic.path)) throw new UserMemoryError("invalid", `cannot move topic ${topic.path} to ${toPath}, inside itself; choose a path outside it`);
  const target = await plan.topic(toPath);
  if (isExistingTopic(target.state)) throw new UserMemoryError("exists", `topic ${toPath} exists already; move the facts into it one by one, or choose another path`);
  await requireParent(plan, to);
  if (await plan.isOccupied(target)) throw new UserMemoryError("exists", `path ${toPath} holds files that are no topic; choose another path`);
  plan.moveTopic(topic, toPath, why);
  return undefined;
}

const OPS: Record<string, OpHandler> = {
  create: createTopic,
  describe: describeTopic,
  add: addFact,
  update: updateFact,
  remove: removeFact,
  purge: purgeFact,
  move,
};
