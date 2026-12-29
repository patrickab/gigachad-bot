/**
 * Tests of the log primitive (`records.ts`) through its public surface: Log writes, reads and folds, schemas, and the
 * Role's generated tool with its answers per op. Each test owns a temp dir; nothing reaches real state.
 */
import { afterEach, beforeEach, expect, test } from "bun:test";
import { mkdtemp, readFile, rm, writeFile, appendFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createMemoryStore, listMemories } from "../store/index.ts";
import { MemoryStoreError, type ErrorCode } from "../util.ts";
import { Log, Role, StaleEdit, boolean, choice, itemId, json, line, lines as linesField, nextIdNumber, number, priority, record, schema, text, type Action, type Change, type Fold, type Item, type LogView, type RecordWrite } from "./index.ts";

const idea = record("idea", {
  describe: "An idea to build.",
  fields: { title: line({ describe: "short name" }), body: text(), rank: priority(), owner: line({ editable: false }), note: line(), size: number() },
});

let dir: string;
let file: string;
beforeEach(async () => {
  dir = await mkdtemp(join(tmpdir(), "records-"));
  file = join(dir, "ideas.jsonl");
});
afterEach(() => rm(dir, { recursive: true, force: true }));

const newLog = (): Log<typeof idea.fields> => new Log(idea, file, { user: schema({ fields: [idea.fields.title, idea.fields.owner, idea.fields.body, idea.fields.size], ops: ["add", "edit", "remove", "purge", "list"] }) });
const lines = async (): Promise<Action[]> => (await readFile(file, "utf8")).trim().split("\n").map((entry) => JSON.parse(entry) as Action);

test("a fresh Log replays add, edit and remove from the .jsonl", async () => {
  const log = newLog();
  const first = await log.add({ title: "a", size: 1 }, "user");
  const second = await log.add({ title: "b", size: 1 }, "user");
  const edited = await log.edit(first.id, { body: "new" }, "planner", first.seq);
  await log.remove(second.id, "user");
  const state = await newLog().state();
  expect(state.map((item) => [item.id, item.body, item.seq, item.by])).toEqual([[first.id, "new", edited.seq, "planner"]]);
});

test("an edit line holds only the changed field", async () => {
  const log = newLog();
  const item = await log.add({ title: "a", body: "b", rank: 3, size: 1 }, "user");
  await log.edit(item.id, { body: "c" }, "user", item.seq);
  expect((await lines()).at(-1)).toMatchObject({ op: "edit", based_on_seq: item.seq, data: { body: "c" } });
  expect(Object.keys((await lines()).at(-1)?.data ?? {})).toEqual(["body"]);
  expect(await log.get(item.id)).toMatchObject({ title: "a", body: "c", rank: 3 });
});

test("an edit based on an older seq is refused with the changes since", async () => {
  const log = newLog();
  const item = await log.add({ title: "a", size: 1 }, "user");
  await newLog().edit(item.id, { body: "other" }, "planner", item.seq);
  const before = await lines();
  const refusal = await log.edit(item.id, { body: "mine" }, "user", item.seq).catch((error: unknown) => error);
  expect(refusal).toBeInstanceOf(StaleEdit);
  expect((refusal as StaleEdit).code).toBe("refused");
  expect((refusal as StaleEdit).actions).toEqual(before.filter((action) => action.id === item.id && action.seq > item.seq));
  expect(await lines()).toEqual(before);
});

test("remove keeps the item's lines, purge leaves no data of the item", async () => {
  const log = newLog();
  const removed = await log.add({ title: "kept-history", size: 1 }, "user");
  const purged = await log.add({ title: "secret-title", size: 1 }, "user");
  await log.edit(purged.id, { body: "secret-body" }, "user", purged.seq);
  await log.remove(removed.id, "user");
  await log.purge(purged.id, "user");
  const fileText = await readFile(file, "utf8");
  expect(fileText).toContain("kept-history");
  expect(fileText).not.toMatch(/secret/);
  expect((await lines()).filter((action) => action.id === purged.id)).toEqual([{ seq: expect.any(Number), at: expect.any(String), by: "user", op: "purge", id: purged.id }]);
  const before = await lines();
  const next = await log.add({ title: "c", size: 1 }, "user");
  expect(next.seq).toBeGreaterThan(Math.max(...before.map((action) => action.seq)));
  expect(Number(next.id.split("-")[1])).toBeGreaterThan(Number(purged.id.split("-")[1]));
});

const validAction = { seq: 1, at: "t", by: "u", op: "add", id: "idea-1", data: { title: "a", size: 1 } };
const withoutKey = (key: keyof typeof validAction): string => JSON.stringify(Object.fromEntries(Object.entries(validAction).filter(([name]) => name !== key)));
const withValue = (key: string, value: unknown): string => JSON.stringify({ ...validAction, [key]: value });

const linesThatAreNoAction: [string, string][] = [
  ["broken JSON", "{broken"],
  ["a JSON array", "[1,2]"],
  ["a JSON scalar", "42"],
  ["an object without seq", withoutKey("seq")],
  ["an object without at", withoutKey("at")],
  ["an object without by", withoutKey("by")],
  ["an unknown op", withValue("op", "rename")],
  ["an id that is no string", withValue("id", 1)],
  ["a based_on_seq that is no number", withValue("based_on_seq", "1")],
  ["data that is no object", withValue("data", ["a"])],
  ["a reason that is no string", withValue("reason", 3)],
];

const everyRead = (log: Log<typeof idea.fields>): [string, () => Promise<unknown>][] => [
  ["state", () => log.state()],
  ["get", () => log.get("idea-1")],
  ["query", () => log.query(() => true)],
  ["since", () => log.since(0)],
  ["lastSeq", () => log.lastSeq()],
  ["appendWith", () => log.appendWith(() => null, "user")],
  ["add", () => log.add({ title: "c", size: 1 }, "user")],
];

test.each(linesThatAreNoAction)("%s on a committed line fails every read with the file and its line number", async (_, noAction) => {
  const endingInNoAction = `${JSON.stringify(validAction)}\n\n${noAction}\n`;
  const continuedAfterIt = `${endingInNoAction}${withValue("seq", 2)}\n`;
  const corrupt = { code: "corrupt", message: expect.stringContaining(`${file} line 3`) };
  for (const fileText of [endingInNoAction, continuedAfterIt]) {
    await writeFile(file, fileText);
    for (const [, read] of everyRead(newLog())) await expect(read()).rejects.toMatchObject(corrupt);
    expect(await readFile(file, "utf8")).toBe(fileText);
  }
});

test("every action shape reads and blank committed lines are skipped", async () => {
  const actions = [
    { seq: 1, at: "t", by: "u", op: "add", id: "idea-1", data: { title: "a", body: "", rank: 0, owner: "", note: "", size: 1 } },
    { seq: 2, at: "t", by: "u", op: "edit", id: "idea-1", based_on_seq: 1, data: { body: "b" }, reason: "why" },
    { seq: 3, at: "t", by: "u", op: "add", id: "idea-2", data: { title: "c", body: "", rank: 0, owner: "", note: "", size: 1 } },
    { seq: 4, at: "t", by: "u", op: "remove", id: "idea-2" },
    { seq: 5, at: "t", by: "u", op: "purge", id: "idea-3" },
    { seq: 6, at: "t", by: "u", op: "event", data: { kind: "tick" } },
  ];
  await writeFile(file, `\n${actions.map((action) => JSON.stringify(action)).join("\n\n")}\n\n`);
  const log = newLog();
  expect(await log.since(0)).toEqual(actions as Action[]);
  expect(await log.lastSeq()).toBe(6);
  expect((await log.state()).map((item) => [item.id, item.body])).toEqual([["idea-1", "b"]]);
});

test("an unterminated malformed last line is ignored by every read", async () => {
  await writeFile(file, `${JSON.stringify(validAction)}\n["torn`);
  const log = newLog();
  expect(await log.lastSeq()).toBe(1);
  expect((await log.state()).map((item) => item.id)).toEqual(["idea-1"]);
});

test("a missing file reads as no actions", async () => {
  const log = newLog();
  expect(await log.since(0)).toEqual([]);
  expect(await log.state()).toEqual([]);
  expect(await log.lastSeq()).toBe(0);
  expect(await Bun.file(file).exists()).toBe(false);
});

test("a torn last line is truncated by the next add, not kept inside the log", async () => {
  const log = newLog();
  await log.add({ title: "a", size: 1 }, "user");
  await appendFile(file, "{broken");
  expect((await log.query(() => true)).map((item) => item.title)).toEqual(["a"]);
  await log.add({ title: "b", size: 1 }, "user");
  expect((await lines()).map((action) => action.id)).toEqual(["idea-1", "idea-2"]);
  expect((await log.state()).map((item) => item.title)).toEqual(["a", "b"]);
});

test("concurrent adds get distinct seqs and ids", async () => {
  const log = newLog();
  await Promise.all(Array.from({ length: 50 }, (_, index) => log.add({ title: `t${index}`, size: 1 }, "user")));
  const written = await lines();
  expect(written.map((action) => action.seq).toSorted((a, b) => a - b)).toEqual(Array.from({ length: 50 }, (_, index) => index + 1));
  expect(new Set(written.map((action) => action.id)).size).toBe(50);
}, 30_000);

const tagged = record("tagged", {
  describe: "An item with a list and nullable fields.",
  fields: { tags: linesField(), owner: line({ nullable: true }), size: number({ nullable: true }), kind: choice(["a", "b"], { nullable: true }) },
});
const newTaggedLog = (): Log<typeof tagged.fields> =>
  new Log(tagged, file, { user: schema({ fields: [tagged.fields.tags, tagged.fields.size], ops: ["add"] }) });

test("lines() and nullable fields take their defaults, store valid values and refuse invalid ones", async () => {
  const cases: [Record<string, unknown>, Record<string, unknown> | "invalid"][] = [
    [{}, { tags: [], owner: null, size: null, kind: null }],
    [{ owner: null, size: null, kind: null }, { tags: [], owner: null, size: null, kind: null }],
    [{ tags: ["x", "y"], owner: "me", size: 2, kind: "b" }, { tags: ["x", "y"], owner: "me", size: 2, kind: "b" }],
    [{ tags: ["x\ny"] }, "invalid"],
    [{ tags: [1] }, "invalid"],
    [{ tags: null }, "invalid"],
    [{ kind: "c" }, "invalid"],
  ];
  const log = newTaggedLog();
  for (const [data, expected] of cases) {
    if (expected === "invalid") {
      await expect(log.add(data as never, "user")).rejects.toMatchObject({ code: "invalid" });
      continue;
    }
    const added = await log.add(data as never, "user");
    expect(await newTaggedLog().get(added.id)).toMatchObject(expected);
  }
  const edited = await log.add({ size: 1 }, "user");
  await log.edit(edited.id, { size: null, tags: ["z"] }, "user", edited.seq);
  expect(await newTaggedLog().get(edited.id)).toMatchObject({ size: null, tags: ["z"] });
});

test("perform answers items for offered ops and refuses the rest without writing", async () => {
  const log = new Log(idea, file, { user: schema({ fields: [idea.fields.title, idea.fields.size], ops: ["add", "edit"] }) });
  const refusal = async (promise: Promise<unknown>): Promise<{ code?: string; message: string }> => promise.then(() => ({ message: "" }), (error) => error);

  const added = await log.perform("user", "add", { title: "a", size: 1 }, "user");
  expect(added).toMatchObject({ title: "a", size: 1, by: "user" });
  const edited = await log.perform("user", "edit", { id: added?.id, based_on_seq: added?.seq, size: 2 }, "planner");
  expect(edited).toMatchObject({ size: 2, by: "planner" });
  const linesBefore = (await lines()).length;

  expect((await refusal(log.perform("user", "remove", { id: added?.id }, "user"))).code).toBe("invalid");
  expect((await refusal(log.perform("user", "add", { title: "b", rank: 1 }, "user"))).code).toBe("invalid");
  const stale = await refusal(log.perform("user", "edit", { id: added?.id, based_on_seq: added?.seq, size: 3 }, "user"));
  expect(stale.code).toBe("refused");
  expect(stale.message).toContain(added?.id as string);
  expect(stale.message).toContain(log.schema("user").diff(await log.since(added?.seq as number)));
  expect(await lines()).toHaveLength(linesBefore);
});

test("Role.tool bundles the role's records into one tool that checks each call", async () => {
  const note = record("note", { describe: "A note.", fields: { title: line({ describe: "note name" }) } });
  const ideas = newLog();
  const notes = new Log(note, join(dir, "notes.jsonl"), { reader: schema({ fields: [note.fields.title], ops: ["list"] }) });
  await notes.add({ title: "seen" }, "user");
  const brainstorm = new Role("supervisor", [[ideas, "user"], [notes, "reader"]]).tool("brainstorm");
  expect(brainstorm.parameters.required).toEqual(["record", "op"]);
  expect(brainstorm.parameters.properties.record).toMatchObject({ enum: ["idea", "note"] });
  expect(brainstorm.parameters.properties.op).toMatchObject({ enum: ["add", "edit", "remove", "purge", "list"] });
  for (const named of ["idea", "note", "title", "body", "size"]) expect(brainstorm.description).toContain(named);

  const call = (params: Record<string, unknown>) => brainstorm.execute("call", params);
  const added = await call({ record: "idea", op: "add", data: { title: "a", size: 1 } });
  const [item] = await ideas.state();
  expect(added.isError).toBeUndefined();
  expect(added.content[0].text).toContain(item.id);
  expect(item.by).toBe("supervisor");
  const edited = await call({ record: "idea", op: "edit", id: item.id, based_on_seq: item.seq, data: { body: "new" } });
  expect(edited.content[0].text).toBe(`edit ${item.id} seq ${item.seq + 1}`);
  expect((await ideas.get(item.id))).toMatchObject({ body: "new", by: "supervisor" });
  expect((await call({ record: "note", op: "list" })).content[0].text).toContain("seen");

  const before = await readFile(file, "utf8");
  const refusals: [Record<string, unknown>, string][] = [
    [{ record: "note", op: "add", data: { title: "x" } }, "add"],
    [{ record: "idea", op: "edit", id: item.id, data: { body: "x" } }, "based_on_seq"],
    [{ record: "idea", op: "remove" }, "id"],
    [{ record: "thought", op: "list" }, "thought"],
  ];
  for (const [params, named] of refusals) {
    const refused = await call(params);
    expect(refused.isError).toBe(true);
    expect(refused.content[0].text).toContain(named);
  }
  expect(await readFile(file, "utf8")).toBe(before);
  expect((await notes.state()).length).toBe(1);
});

test("the ids answered ahead equal the ids the next batch writes, also after a remove and a purge", async () => {
  const log = newLog();
  const removed = await log.add({ title: "a", size: 1 }, "user");
  const purged = await log.add({ title: "b", size: 1 }, "user");
  await log.remove(removed.id, "user");
  await log.purge(purged.id, "user");
  const first = nextIdNumber(await log.since(0));
  const ahead = [itemId(idea.name, first), itemId(idea.name, first + 1)];
  const written = await log.appendWith(() => [{ op: "add", data: { title: "c", size: 1 } }, { op: "add", data: { title: "d", size: 1 } }], "user");
  expect(written?.map((action) => action.id)).toEqual(ahead);
  expect(ahead).toEqual(["idea-3", "idea-4"]);
});

test("an extra index piece stands on its item's line, and an item without one gets nothing", async () => {
  const log = new Log(idea, file, {
    user: schema({ fields: [idea.fields.title, idea.fields.size], ops: ["add", "list"], indexExtra: (item) => (item.title === "a" ? "extra: x" : "") }),
  });
  await log.add({ title: "a", size: 1 }, "user");
  await log.add({ title: "b", size: 2 }, "user");
  const listed = await log.answer("user", "list", {}, "user");
  expect(listed.content[0].text).toBe("idea-1 seq 1 | title: a | size: 1 | extra: x\nidea-2 seq 2 | title: b | size: 2");
});

test("every write op stores its reason on its line; a non-string reason writes nothing", async () => {
  const log = newLog();
  const tool = new Role("user", [[log, "user"]]).tool("brainstorm");
  const call = (params: Record<string, unknown>) => tool.execute("call", { record: "idea", ...params });
  await call({ op: "add", data: { title: "a", size: 1 }, reason: "why add" });
  await call({ op: "add", data: { title: "b", size: 1 } });
  await call({ op: "edit", id: "idea-1", based_on_seq: 1, data: { body: "x" }, reason: "why edit" });
  await call({ op: "remove", id: "idea-1", reason: "why remove" });
  await call({ op: "purge", id: "idea-2", reason: "why purge" });
  const written = await log.since(0);
  expect(written.map((action) => [action.op, action.reason])).toEqual([["add", "why add"], ["edit", "why edit"], ["remove", "why remove"], ["purge", "why purge"]]);
  const unreasoned = await log.add({ title: "c", size: 1 }, "user");
  expect("reason" in (await log.since(unreasoned.seq - 1))[0]).toBe(false);
  expect(log.schema("user").diff(written)).toContain("why edit");
  const before = await log.since(0);
  const refused = await call({ op: "edit", id: unreasoned.id, based_on_seq: unreasoned.seq, data: { body: "y" }, reason: 7 });
  expect(refused.isError).toBe(true);
  expect(await log.since(0)).toEqual(before);
});

type IdeaSummary = { counts: Partial<Record<Action["op"], number>>; titles: Record<string, string> };
const summaryStep = (summary: IdeaSummary, action: Action): IdeaSummary => {
  const counts = { ...summary.counts, [action.op]: (summary.counts[action.op] ?? 0) + 1 };
  const titles = { ...summary.titles };
  const id = action.id as string;
  const title = action.data?.title as string | undefined;
  if ((action.op === "add" || action.op === "edit") && title !== undefined) titles[id] = title;
  if (action.op === "remove" || action.op === "purge") delete titles[id];
  return { counts, titles };
};
const summaryFold: Fold<IdeaSummary> = { version: "summary-1", initial: { counts: {}, titles: {} }, step: summaryStep };
const throwingFold: Fold<IdeaSummary> = { ...summaryFold, step: () => { throw new Error("step failed"); } };
const schemas = () => ({ user: schema({ fields: [idea.fields.title, idea.fields.owner, idea.fields.body, idea.fields.size], ops: ["add", "edit", "remove", "purge", "list"] }) });
const newFoldedLog = (fold: Fold<IdeaSummary> = summaryFold, path = file): Log<typeof idea.fields, IdeaSummary> => new Log(idea, path, schemas(), { fold });
const foldPath = (): string => join(dir, "ideas.fold");
/** The fold of every line of the log file, at the log's last seq. */
const fullFold = async (): Promise<{ seq: number; state: IdeaSummary }> => {
  const written = await lines();
  return { seq: written.at(-1)?.seq ?? 0, state: written.reduce(summaryStep, summaryFold.initial) };
};

test("folded() equals the fold over every line after each write op and holds no trace of a purged item", async () => {
  const log = newFoldedLog();
  expect(await log.folded()).toEqual({ seq: 0, state: summaryFold.initial });
  const kept = await log.add({ title: "kept", size: 1 }, "user");
  const purged = await log.add({ title: "secret", size: 1 }, "user");
  await log.edit(kept.id, { title: "renamed" }, "user", kept.seq);
  await log.event({ note: "x" }, "user");
  const removed = await log.add({ title: "gone", size: 1 }, "user");
  await log.remove(removed.id, "user");
  expect(await log.folded()).toEqual(await fullFold());
  await log.purge(purged.id, "user");
  const afterPurge = await log.folded();
  expect(afterPurge).toEqual(await fullFold());
  expect(afterPurge.state.titles).toEqual({ [kept.id]: "renamed" });
  expect(JSON.stringify(afterPurge)).not.toContain("secret");
  expect(await readFile(foldPath(), "utf8")).not.toContain("secret");
});

test("a current kept state is returned without replay; a deleted, corrupt, foreign or behind one is rebuilt", async () => {
  const log = newFoldedLog();
  await log.add({ title: "a", size: 1 }, "user");
  await log.add({ title: "b", size: 1 }, "user");
  const full = await fullFold();
  expect(await newFoldedLog(throwingFold).folded()).toEqual(full);

  const breakKeptState = [
    () => rm(foldPath()),
    () => writeFile(foldPath(), "{not json"),
    () => writeFile(foldPath(), JSON.stringify({ version: "summary-0", seq: full.seq, state: { counts: {}, titles: {} } })),
  ];
  for (const breakIt of breakKeptState) {
    await breakIt();
    expect(await newFoldedLog().folded()).toEqual(full);
    expect(await newFoldedLog(throwingFold).folded()).toEqual(full);
  }

  await newLog().add({ title: "unfolded", size: 1 }, "user");
  const behind = await fullFold();
  expect(behind.seq).toBe(full.seq + 1);
  expect(await log.folded()).toEqual(behind);
  await newLog().add({ title: "unfolded-2", size: 1 }, "user");
  await log.add({ title: "c", size: 1 }, "user");
  expect(await newFoldedLog(throwingFold).folded()).toEqual(await fullFold());
});

test("a throwing step fails every write op and leaves the log unchanged; a Log without fold has no folded() and no .fold", async () => {
  const plain = newLog();
  const item = await plain.add({ title: "a", size: 1 }, "user");
  expect(await Bun.file(foldPath()).exists()).toBe(false);
  expect(await plain.folded().catch((error: MemoryStoreError) => error.code)).toBe("invalid");
  await plain.state();
  expect(await Bun.file(foldPath()).exists()).toBe(false);

  const failing = newFoldedLog(throwingFold);
  const before = await readFile(file, "utf8");
  const writes = [
    () => failing.add({ title: "b", size: 1 }, "user"),
    () => failing.edit(item.id, { title: "c" }, "user", item.seq),
    () => failing.remove(item.id, "user"),
    () => failing.event({ note: "x" }, "user"),
    () => failing.purge(item.id, "user"),
  ];
  for (const write of writes) {
    await expect(write()).rejects.toThrow("step failed");
    expect(await readFile(file, "utf8")).toBe(before);
  }
});

test("concurrent adds with a fold end at the full fold; a folded log in a memory_store directory lists nothing", async () => {
  const log = newFoldedLog();
  await Promise.all(Array.from({ length: 30 }, (_, index) => log.add({ title: `t${index}`, size: 1 }, "user")));
  const full = await fullFold();
  expect(full.seq).toBe(30);
  expect(await newFoldedLog(throwingFold).folded()).toEqual(full);

  const root = join(dir, "root");
  await createMemoryStore("proj", ["run"], { root });
  const storeLog = newFoldedLog(summaryFold, join(root, "proj", "run", "plan.jsonl"));
  await storeLog.add({ title: "a", size: 1 }, "user");
  expect((await storeLog.folded()).seq).toBe(1);
  expect(await Bun.file(join(root, "proj", "run", "plan.fold")).exists()).toBe(true);
  const listing = await listMemories("proj", "run", { root });
  expect([listing.memories, listing.documents]).toEqual([[], []]);
}, 30_000);

type Plan = { steps: { name: string; done: boolean }[]; owner: string | null };
const decided = record("decided", {
  describe: "An item with boolean and json fields.",
  fields: { done: boolean(), plan: json<Plan>(), draft: json<Plan>({ nullable: true }), meta: json({ initial: { tags: [] } }) },
});
const decidedLog = (): Log<typeof decided.fields> =>
  new Log(decided, file, { user: schema({ fields: [decided.fields.done, decided.fields.plan, decided.fields.draft], ops: ["add", "edit", "list"] }) });
const plan: Plan = { steps: [{ name: "a", done: false }], owner: null };

type IsExact<A, B> = [A] extends [B] ? ([B] extends [A] ? true : false) : false;
const assertType = <Condition extends true>(): Condition | undefined => undefined;
assertType<IsExact<Item<typeof decided.fields>["plan"], Plan>>();
assertType<IsExact<Item<typeof decided.fields>["draft"], Plan | null>>();
assertType<IsExact<Item<typeof decided.fields>["done"], boolean>>();

test("boolean accepts only true and false and defaults to false on add", async () => {
  const log = decidedLog();
  expect(await log.add({ plan }, "user")).toMatchObject({ done: false });
  expect(await log.add({ plan, done: true }, "user")).toMatchObject({ done: true });
  for (const done of ["yes", 0, 1, null]) await expect(log.add({ plan, done } as never, "user")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("done") });
});

test("json accepts JSON values and refuses values a JSON round trip changes", async () => {
  const log = decidedLog();
  for (const value of [plan, [1, "two", [null, { deep: { deeper: [true] } }]], null, "text", 0, false]) {
    const added = await log.add({ plan: value as Plan }, "user");
    expect((await decidedLog().get(added.id))?.plan).toEqual(value as Plan);
  }
  for (const value of [undefined, Number.NaN, () => 1, new Date(), { nested: undefined }, [Number.POSITIVE_INFINITY]]) {
    await expect(log.add({ plan: value as never }, "user")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("plan") });
  }
  const item = await log.add({ plan }, "user");
  await expect(log.edit(item.id, { plan: new Date() as never }, "user", item.seq)).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("plan") });
});

test("a missing json field is refused on add unless it has an initial or is nullable", async () => {
  const log = decidedLog();
  await expect(log.add({}, "user")).rejects.toMatchObject({ code: "invalid", message: expect.stringContaining("plan") });
  expect(await log.add({ plan }, "user")).toMatchObject({ draft: null, meta: { tags: [] } });
});

test("the .jsonl line holds the json value itself, not a string", async () => {
  await decidedLog().add({ plan, done: true }, "user");
  expect((await lines()).at(-1)?.data).toEqual({ plan, done: true, draft: null, meta: { tags: [] } });
});

test("a schema renders and diffs boolean as true/false and json as one-line JSON", async () => {
  const log = decidedLog();
  const item = await log.add({ done: true, plan }, "user");
  await log.edit(item.id, { done: false, draft: plan }, "user", item.seq);
  const planText = JSON.stringify(plan);
  const shown = log.schema("user");
  expect(shown.render(await log.state())).toBe(`## ${item.id} (seq 2)\n- done: false\n- plan: ${planText}\n- draft: ${planText}`);
  expect(shown.diff(await log.since(0))).toBe(`seq 1 add ${item.id} by user: done: true; plan: ${planText}; draft: null\nseq 2 edit ${item.id} by user: done: false; draft: ${planText}`);
});

test("appendWith hands decide the live items, last seq and fold state, once per call", async () => {
  const views: LogView<typeof idea.fields, IdeaSummary>[] = [];
  const captureView = (view: LogView<typeof idea.fields, IdeaSummary>) => {
    views.push(view);
    return null;
  };
  await newFoldedLog().appendWith(captureView, "user");
  expect(views).toEqual([{ items: [], seq: 0, fold: summaryFold.initial }]);

  const log = newFoldedLog();
  const first = await log.add({ title: "a", size: 1 }, "user");
  await log.add({ title: "b", size: 1 }, "user");
  await log.remove(first.id, "user");
  await log.appendWith(captureView, "user");
  expect(views).toHaveLength(2);
  expect(views[1]).toEqual({ items: await log.state(), seq: 3, fold: (await fullFold()).state });

  let plainViews = 0;
  await newLog().appendWith((view) => {
    plainViews += 1;
    expect(view.fold).toBeUndefined();
    return null;
  }, "user");
  expect(plainViews).toBe(1);
});

test("appendWith writes nothing for null and [] and resolves them", async () => {
  const log = newFoldedLog();
  await log.add({ title: "a", size: 1 }, "user");
  const before = await readFile(file, "utf8");
  expect(await log.appendWith(() => null, "user")).toBeNull();
  expect(await log.appendWith(async () => [], "user")).toEqual([]);
  expect(await readFile(file, "utf8")).toBe(before);
});

test("appendWith writes a list of add, remove and event with consecutive seqs and ids continuing the log's", async () => {
  const log = newFoldedLog();
  const first = await log.add({ title: "a", size: 1 }, "user");
  await log.add({ title: "b", size: 1 }, "user");
  const changes: Change<typeof idea.fields>[] = [
    { op: "add", data: { title: "c", size: 2 }, reason: "why" },
    { op: "remove", id: first.id },
    { op: "event", data: { note: "x" } },
    { op: "add", data: { title: "d", size: 3 } },
    { op: "remove", id: "idea-3" },
  ];
  const written = await log.appendWith(() => changes, "planner");
  expect(written?.map((action) => [action.seq, action.op, action.id, action.by])).toEqual([
    [3, "add", "idea-3", "planner"],
    [4, "remove", first.id, "planner"],
    [5, "event", undefined, "planner"],
    [6, "add", "idea-4", "planner"],
    [7, "remove", "idea-3", "planner"],
  ]);
  expect((await lines()).slice(2)).toEqual(JSON.parse(JSON.stringify(written)));
  expect((await log.state()).map((item) => [item.id, item.title])).toEqual([["idea-2", "b"], ["idea-4", "d"]]);
  expect(await newFoldedLog(throwingFold).folded()).toEqual(await fullFold());
});

test("appendWith writes nothing when a change is invalid or decide throws", async () => {
  const log = newFoldedLog();
  await log.add({ title: "a", size: 1 }, "user");
  const before = { log: await readFile(file, "utf8"), fold: await readFile(foldPath(), "utf8") };
  const valid: Change<typeof idea.fields> = { op: "add", data: { title: "ok", size: 1 } };
  const refusals: [Change<typeof idea.fields>[], ErrorCode][] = [
    [[valid, { op: "add", data: { title: "no size" } }], "invalid"],
    [[valid, { op: "add", data: { title: "bad", size: "1" as unknown as number } }], "invalid"],
    [[valid, { op: "remove", id: "idea-99" }], "not_found"],
    [[valid, { op: "remove", id: "idea-1" }, { op: "remove", id: "idea-1" }], "not_found"],
  ];
  for (const [changes, code] of refusals) {
    expect(await log.appendWith(() => changes, "user").catch((error: MemoryStoreError) => error.code)).toBe(code);
  }
  const thrown = new Error("decide failed");
  expect(await log.appendWith(() => { throw thrown; }, "user").catch((error: unknown) => error)).toBe(thrown);
  expect({ log: await readFile(file, "utf8"), fold: await readFile(foldPath(), "utf8") }).toEqual(before);
});

test("appendWith edits an item and a later change of the same batch sees the edit", async () => {
  const log = newFoldedLog();
  const item = await log.add({ title: "a", size: 1 }, "user");
  const edits: Change<typeof idea.fields>[] = [
    { op: "edit", id: item.id, data: { title: "b" }, reason: "rename" },
    { op: "edit", id: item.id, data: { size: 2 } },
  ];
  const written = await log.appendWith(() => edits, "planner");
  expect(written).toMatchObject([{ seq: 2, op: "edit", id: item.id, data: { title: "b" }, reason: "rename" }, { seq: 3, op: "edit", data: { size: 2 } }]);
  expect((await lines()).slice(1)).toEqual(JSON.parse(JSON.stringify(written)));
  expect((await lines()).every((action) => action.based_on_seq === undefined)).toBe(true);
  expect(await log.get(item.id)).toMatchObject({ title: "b", size: 2, seq: 3 });
  expect(await newFoldedLog(throwingFold).folded()).toEqual(await fullFold());

  const editAfterRemove: Change<typeof idea.fields>[] = [{ op: "remove", id: item.id }, { op: "edit", id: item.id, data: { size: 3 } }];
  expect(await log.appendWith(() => editAfterRemove, "planner").catch((error: MemoryStoreError) => error.code)).toBe("not_found");
});

test("appendWith with a purge leaves no line of the item but its purge line and keeps the batch's other changes", async () => {
  const log = newFoldedLog();
  const purged = await log.add({ title: "secret", size: 1 }, "user");
  const kept = await log.add({ title: "kept", size: 1 }, "user");
  await log.edit(purged.id, { body: "more secret" }, "user", purged.seq);
  const changes: Change<typeof idea.fields>[] = [
    { op: "edit", id: purged.id, data: { title: "secret too" } },
    { op: "add", data: { title: "new", size: 2 } },
    { op: "purge", id: purged.id, reason: "asked" },
    { op: "edit", id: kept.id, data: { title: "renamed" } },
    { op: "event", data: { note: "x" } },
  ];
  const written = await log.appendWith(() => changes, "planner");
  expect(written?.map((action) => [action.seq, action.op, action.id])).toEqual([
    [5, "add", "idea-3"],
    [6, "purge", purged.id],
    [7, "edit", kept.id],
    [8, "event", undefined],
  ]);
  const fileLines = await lines();
  expect(fileLines.map((action) => action.seq)).toEqual([2, 5, 6, 7, 8]);
  expect(fileLines.slice(1)).toEqual(JSON.parse(JSON.stringify(written)));
  expect(Object.keys(fileLines[2])).toEqual(["seq", "at", "by", "op", "id", "reason"]);
  expect(await readFile(file, "utf8")).not.toContain("secret");
  expect((await log.state()).map((item) => [item.id, item.title])).toEqual([[kept.id, "renamed"], ["idea-3", "new"]]);
  expect(await newFoldedLog(throwingFold).folded()).toEqual(await fullFold());
  expect(await readFile(foldPath(), "utf8")).not.toContain("secret");
});

test("appendWith purges a removed item and an item the batch itself added", async () => {
  const log = newFoldedLog();
  const removed = await log.add({ title: "gone", size: 1 }, "user");
  await log.remove(removed.id, "user");
  const changes: Change<typeof idea.fields>[] = [
    { op: "purge", id: removed.id },
    { op: "add", data: { title: "brief", size: 1 } },
    { op: "purge", id: "idea-2" },
  ];
  const written = await log.appendWith(() => changes, "user");
  expect(written?.map((action) => [action.seq, action.op, action.id])).toEqual([[3, "purge", removed.id], [5, "purge", "idea-2"]]);
  expect((await lines()).map((action) => [action.seq, action.op, action.id])).toEqual([[3, "purge", removed.id], [5, "purge", "idea-2"]]);
  expect((await log.add({ title: "next", size: 1 }, "user")).id).toBe("idea-3");
  expect(await newFoldedLog(throwingFold).folded()).toEqual(await fullFold());
});

test("appendWith leaves the file and the kept fold unchanged when an edit or purge is refused", async () => {
  const log = newFoldedLog();
  const item = await log.add({ title: "a", size: 1 }, "user");
  const before = { log: await readFile(file, "utf8"), fold: await readFile(foldPath(), "utf8") };
  const purge: Change<typeof idea.fields> = { op: "purge", id: item.id };
  const refusals: [Change<typeof idea.fields>[], ErrorCode][] = [
    [[purge, { op: "edit", id: "idea-99", data: { title: "b" } }], "not_found"],
    [[purge, { op: "edit", id: item.id, data: { title: "b" } }], "not_found"],
    [[{ op: "edit", id: item.id, data: { colour: "red" } as never }, purge], "invalid"],
    [[{ op: "edit", id: item.id, data: {} }, purge], "invalid"],
    [[{ op: "edit", id: item.id, data: { size: "2" as unknown as number } }, purge], "invalid"],
    [[purge, { op: "purge", id: item.id }], "not_found"],
    [[{ op: "purge", id: "idea-99" }], "not_found"],
  ];
  for (const [changes, code] of refusals) {
    expect(await log.appendWith(() => changes, "user").catch((error: MemoryStoreError) => error.code)).toBe(code);
  }
  await expect(newFoldedLog(throwingFold).appendWith(() => [purge], "user")).rejects.toThrow("step failed");
  expect({ log: await readFile(file, "utf8"), fold: await readFile(foldPath(), "utf8") }).toEqual(before);
});

test("concurrent appendWith calls through separate Logs that add a key only when missing end with one item", async () => {
  const addKeyIfMissing = (view: LogView<typeof idea.fields>): Change<typeof idea.fields>[] =>
    view.items.some((item) => item.title === "key") ? [] : [{ op: "add", data: { title: "key", size: 1 } }];
  await Promise.all(Array.from({ length: 30 }, () => newLog().appendWith(addKeyIfMissing, "user")));
  expect((await newLog().state()).map((item) => item.title)).toEqual(["key"]);
}, 30_000);

const task = record("task", {
  describe: "A task with a field of every kind.",
  fields: {
    title: line(),
    owner: line({ nullable: true }),
    body: text(),
    state: choice(["open", "done"], { nullable: true }),
    size: number({ nullable: true }),
    tags: linesField(),
    urgent: boolean(),
    meta: json({ initial: {} }),
    rank: priority(),
  },
});
const taskLog = (): Log<typeof task.fields> => new Log(task, file, { user: schema({ fields: Object.values(task.fields), ops: ["add", "edit", "remove", "purge", "list"] }) });
const taskTool = () => {
  const tool = new Role("user", [[taskLog(), "user"]]).tool("tasks");
  return async (params: Record<string, unknown>) => (await tool.execute("call", { record: "task", ...params })) as { content: { text: string }[]; isError?: true };
};

test("list without id answers one index line per live item with its one-line fields, ordered by priority", async () => {
  const call = taskTool();
  expect((await call({ op: "list" })).content[0].text).toBe("no items");
  const log = taskLog();
  await log.add({ title: "a", owner: "me", body: "long text", state: "open", size: 3, tags: ["x"], urgent: true, meta: { k: 1 }, rank: 1 }, "user");
  await log.add({ title: "b", owner: null, state: "done", rank: 5 }, "user");
  const removed = await log.add({ title: "c", owner: "" }, "user");
  await log.add({ title: "", owner: "" }, "user");
  await log.remove(removed.id, "user");
  const index = [
    "task-2 seq 2 | title: b | state: done | urgent: false",
    "task-1 seq 1 | title: a | owner: me | state: open | size: 3 | urgent: true",
    "task-4 seq 4 | urgent: false",
  ];
  expect((await call({ op: "list" })).content[0].text).toBe(index.join("\n"));
});

test("list with id answers that item as Schema.render gives it; a missing or removed id is not_found and writes nothing", async () => {
  const log = taskLog();
  const item = await log.add({ title: "a", body: "long\ntext", tags: ["x", "y"] }, "user");
  const removed = await log.add({ title: "b" }, "user");
  await log.remove(removed.id, "user");
  const call = taskTool();
  expect((await call({ op: "list", id: item.id })).content[0].text).toBe(log.schema("user").render([item]));
  const before = await readFile(file, "utf8");
  for (const id of ["task-9", removed.id]) {
    const answer = await call({ op: "list", id });
    expect(answer.isError).toBe(true);
    expect(answer.content[0].text).toBe(`no item ${id} in ${file}`);
  }
  expect(await readFile(file, "utf8")).toBe(before);
});

test("list filters the index by the field values in data and refuses what cannot filter it", async () => {
  const log = taskLog();
  await log.add({ title: "a", state: "open", size: 1 }, "user");
  await log.add({ title: "b", state: "open", size: 2, urgent: true }, "user");
  await log.add({ title: "c", state: "done", size: 2 }, "user");
  const call = taskTool();
  const cases: [Record<string, unknown>, string[] | "error"][] = [
    [{ state: "open" }, ["task-1", "task-2"]],
    [{ state: "open", size: 2 }, ["task-2"]],
    [{ urgent: true }, ["task-2"]],
    [{ state: "done", urgent: true }, []],
    [{ colour: "red" }, "error"],
    [{ body: "" }, "error"],
    [{ rank: 0 }, "error"],
    [{ tags: [] }, "error"],
    [{ state: "closed" }, "error"],
    [{ size: "2" }, "error"],
  ];
  for (const [data, expected] of cases) {
    const answer = await call({ op: "list", data });
    if (expected === "error") {
      expect(answer.isError).toBe(true);
      expect(answer.content[0].text).toContain(Object.keys(data)[0]);
      continue;
    }
    expect(answer.isError).toBeUndefined();
    const listed = answer.content[0].text === "no items" ? [] : answer.content[0].text.split("\n").map((entry) => entry.split(" ")[0]);
    expect(listed).toEqual(expected);
  }
  const both = await call({ op: "list", id: "task-1", data: { state: "open" } });
  expect(both.isError).toBe(true);
});

test("add and edit through the tool answer one line with the seq after the write; remove, purge and perform answer as before", async () => {
  const call = taskTool();
  expect((await call({ op: "add", data: { title: "a" } })).content[0].text).toBe("add task-1 seq 1");
  expect((await call({ op: "add", data: { title: "b" } })).content[0].text).toBe("add task-2 seq 2");
  expect((await call({ op: "edit", id: "task-1", based_on_seq: 1, data: { body: "x" } })).content[0].text).toBe("edit task-1 seq 3");
  expect((await call({ op: "remove", id: "task-1" })).content[0].text).toBe("removed task-1");
  expect((await call({ op: "purge", id: "task-2" })).content[0].text).toBe("purged task-2");
  const log = taskLog();
  expect(await log.perform("user", "add", { title: "c" }, "user")).toMatchObject({ id: "task-3", title: "c", seq: 6 });
  expect(await log.perform("user", "edit", { id: "task-3", based_on_seq: 6, body: "y" }, "user")).toMatchObject({ id: "task-3", body: "y", seq: 7 });
});

const verdictFields = { title: line(), status: choice(["open", "closed"], { initial: "open" }), why: text() };
type VerdictWrite = RecordWrite<typeof verdictFields>;
/** A log whose rule refuses a closed verdict without a why; `writes` collects what the rule was handed. */
const newVerdictLog = () => {
  const writes: VerdictWrite[] = [];
  const verdict = record("verdict", {
    describe: "A verdict.",
    fields: verdictFields,
    validate(write) {
      writes.push(write);
      if (write.values.status === "closed" && write.values.why === "") throw new MemoryStoreError("refused", "why is missing");
    },
  });
  const log = new Log(verdict, file, { user: schema({ fields: Object.values(verdict.fields), ops: ["add", "edit", "list"] }) });
  return { log, writes };
};

test("validate refuses an add, an edit, a tool call and a whole batch with nothing written", async () => {
  const { log } = newVerdictLog();
  const item = await log.add({ title: "a" }, "user");
  const before = await readFile(file, "utf8");
  const refused = { code: "refused", message: "why is missing" };
  const edit = { id: item.id, based_on_seq: item.seq, status: "closed" };
  const valid: Change<typeof verdictFields> = { op: "add", data: { title: "ok" } };
  const writes: (() => Promise<unknown>)[] = [
    () => log.add({ title: "b", status: "closed" }, "user"),
    () => log.edit(item.id, { status: "closed" }, "user", item.seq),
    () => log.perform("user", "add", { title: "b", status: "closed" }, "user"),
    () => log.perform("user", "edit", edit, "user"),
    () => log.appendWith(() => [valid, { op: "add", data: { title: "b", status: "closed" } }], "user"),
    () => log.appendWith(() => [valid, { op: "edit", id: item.id, data: { status: "closed" } }], "user"),
  ];
  for (const write of writes) await expect(write()).rejects.toMatchObject(refused);

  const tool = new Role("user", [[log, "user"]]).tool("verdicts");
  const calls = [
    { op: "add", data: { title: "b", status: "closed" } },
    { op: "edit", id: item.id, based_on_seq: item.seq, data: { status: "closed" } },
  ];
  for (const call of calls) {
    expect(await tool.execute("call", { record: "verdict", ...call })).toMatchObject({ isError: true, content: [{ text: refused.message }] });
  }
  expect(await readFile(file, "utf8")).toBe(before);
});

test("validate sees the write's id, the values as it would leave them, its changes and the items before it", async () => {
  const { log, writes } = newVerdictLog();
  const added = await log.add({ title: "a" }, "user");
  await log.edit(added.id, { status: "closed", why: "done" }, "user", added.seq);
  const defaults = { title: "a", status: "open" as const, why: "" };
  expect(writes).toEqual([
    { id: added.id, values: defaults, changes: defaults, items: [] },
    { id: added.id, values: { title: "a", status: "closed", why: "done" }, changes: { status: "closed", why: "done" }, items: [added] },
  ]);
});

test("validate sees in a batch the items as the earlier changes leave them", async () => {
  const { log, writes } = newVerdictLog();
  const first = await log.add({ title: "a" }, "user");
  writes.length = 0;
  await log.appendWith(() => [
    { op: "add", data: { title: "b" } },
    { op: "edit", id: "verdict-2", data: { why: "because" } },
    { op: "edit", id: "verdict-2", data: { status: "closed" } },
    { op: "remove", id: first.id },
    { op: "add", data: { title: "c" } },
  ], "user");
  expect(writes.map((write) => [write.id, write.values.why, write.items.map((item) => [item.id, item.seq, item.why, item.status])])).toEqual([
    ["verdict-2", "", [[first.id, 1, "", "open"]]],
    ["verdict-2", "because", [[first.id, 1, "", "open"], ["verdict-2", 2, "", "open"]]],
    ["verdict-2", "because", [[first.id, 1, "", "open"], ["verdict-2", 3, "because", "open"]]],
    ["verdict-3", "", [["verdict-2", 4, "because", "closed"]]],
  ]);
});

type TitleResult = { changes: readonly { id: string; data: object }[]; items: Item[] };
/** A log whose whole-write rule refuses two items with one title; `results` collects what the rule was handed. */
const newUniqueTitleLog = () => {
  const results: TitleResult[] = [];
  const entry = record("entry", {
    describe: "An entry.",
    fields: { title: line() },
    validateResult(result) {
      results.push(result);
      const titles = result.items.map((item) => item.title);
      if (new Set(titles).size < titles.length) throw new MemoryStoreError("refused", "titles must be unique");
    },
  });
  return { log: new Log(entry, file, {}), results };
};

test("validateResult judges a batch by the state it ends in and a refused write writes nothing", async () => {
  const { log } = newUniqueTitleLog();
  const first = await log.add({ title: "a" }, "user");
  const second = await log.add({ title: "b" }, "user");
  await log.appendWith(() => [
    { op: "edit", id: first.id, data: { title: "b" } },
    { op: "edit", id: second.id, data: { title: "a" } },
  ], "user");
  expect((await log.state()).map((item) => item.title)).toEqual(["b", "a"]);

  const before = await readFile(file, "utf8");
  const writes: (() => Promise<unknown>)[] = [
    () => log.add({ title: "a" }, "user"),
    async () => log.edit(first.id, { title: "a" }, "user", (await log.lastSeq())),
    () => log.appendWith(() => [{ op: "add", data: { title: "c" } }, { op: "add", data: { title: "c" } }], "user"),
  ];
  for (const write of writes) await expect(write()).rejects.toMatchObject({ code: "refused" });
  expect(await readFile(file, "utf8")).toBe(before);
});

test("validateResult sees the adds and edits of a write and the items after it, and is not called without either", async () => {
  const { log, results } = newUniqueTitleLog();
  const added = await log.add({ title: "a" }, "user");
  const edited = await log.edit(added.id, { title: "b" }, "user", added.seq);
  await log.appendWith(() => [{ op: "add", data: { title: "c" } }, { op: "remove", id: added.id }], "user");
  await log.appendWith(() => [{ op: "event", data: {} }], "user");
  await log.remove("entry-2", "user");
  expect(results).toMatchObject([
    { changes: [{ id: added.id, data: { title: "a" } }], items: [{ id: added.id, title: "a" }] },
    { changes: [{ id: added.id, data: { title: "b" } }], items: [{ id: added.id, title: edited.title }] },
    { changes: [{ id: "entry-2", data: { title: "c" } }], items: [{ id: "entry-2", title: "c" }] },
  ]);
  expect(results).toHaveLength(3);
});

test("a log written before its rule existed stays readable", async () => {
  await writeFile(file, `${JSON.stringify({ ...validAction, id: "verdict-1", data: { title: "old", status: "closed", why: "" } })}\n`);
  const { log, writes } = newVerdictLog();
  expect(await log.state()).toMatchObject([{ id: "verdict-1", status: "closed", why: "" }]);
  expect(writes).toEqual([]);
});

const ticket = record("ticket", {
  describe: "A ticket.",
  fields: { title: line({ required: true, editable: false }), status: choice(["open", "closed"], { initial: "open" }), note: line() },
});
const { title: ticketTitle, status: ticketStatus, note: ticketNote } = ticket.fields;
const ticketFields = [ticketTitle, ticketStatus, ticketNote];
const ticketLog = (): Log<typeof ticket.fields> =>
  new Log(ticket, file, {
    finder: schema({ fields: ticketFields, ops: ["add", "list"], writable: { add: [ticketTitle] } }),
    judge: schema({ fields: ticketFields, ops: ["add", "edit", "list"], writable: { add: [ticketTitle, ticketNote], edit: [ticketStatus, ticketNote] } }),
    addOnly: schema({ fields: ticketFields, ops: ["add", "edit"], writable: { add: [ticketTitle] } }),
  });
const ticketTool = (schemaName: string) => new Role(schemaName, [[ticketLog(), schemaName]]).tool("tickets");

test("writable lets a tool write exactly the named fields per op, an op it does not name the editable ones", async () => {
  await ticketLog().add({ title: "a" }, "user");
  const before = await readFile(file, "utf8");
  const edit = { op: "edit", id: "ticket-1", based_on_seq: 1 };
  const refusals: [string, { op: string; data: Record<string, unknown> }, string][] = [
    ["finder", { op: "add", data: { title: "b", status: "open" } }, "status"],
    ["judge", { op: "add", data: { title: "b", status: "open" } }, "status"],
    ["judge", { ...edit, data: { title: "b" } }, "title"],
    ["addOnly", { ...edit, data: { title: "b" } }, "title"],
  ];
  for (const [schemaName, call, fieldName] of refusals) {
    const { op, data, ...target } = call;
    const refusal = await ticketLog().perform(schemaName, op as "add" | "edit", { ...target, ...data }, "user").catch((error: unknown) => error);
    expect(refusal).toMatchObject({ code: "invalid", message: expect.stringMatching(new RegExp(`${fieldName}.*${op}`)) });
    expect((await ticketTool(schemaName).execute("call", { record: "ticket", ...call })).isError).toBe(true);
  }
  expect(await readFile(file, "utf8")).toBe(before);

  await ticketTool("finder").execute("call", { record: "ticket", op: "add", data: { title: "b" } });
  await ticketTool("judge").execute("call", { record: "ticket", ...edit, data: { status: "closed" } });
  await ticketTool("addOnly").execute("call", { record: "ticket", ...edit, id: "ticket-2", based_on_seq: 2, data: { note: "n" } });
  expect(await ticketLog().state()).toMatchObject([{ title: "a", status: "closed" }, { title: "b", status: "open", note: "n" }]);
});

test("a shown field that is not writable still filters the list", async () => {
  await ticketLog().add({ title: "a" }, "user");
  await ticketLog().add({ title: "b", status: "closed" }, "user");
  const listed = await ticketTool("finder").execute("call", { record: "ticket", op: "list", data: { status: "closed" } });
  expect(listed.content[0].text).toBe("ticket-2 seq 2 | title: b | status: closed");
});

test("a schema is refused when a writable field is not shown or its add cannot fill a required field", () => {
  const invalid = expect.objectContaining({ code: "invalid" });
  expect(() => schema({ fields: [ticketTitle], writable: { add: undefined, edit: [ticketStatus] } })).toThrow(invalid);
  expect(() => new Log(ticket, file, { user: schema({ fields: ticketFields, ops: ["add"], writable: { add: [ticketNote] } }) })).toThrow(invalid);
});

test("the generated tool marks each field with the offered ops that write it, without writable as editable", () => {
  const fieldLines = (description: string): string[] => description.split("\n").filter((entry) => entry.startsWith("  - "));
  expect(fieldLines(ticketTool("judge").description)).toEqual(["  - title (add)", "  - status (edit)", "  - note (add, edit)"]);
  expect(fieldLines(ticketTool("finder").description)).toEqual(["  - title (add)", "  - status", "  - note"]);
  const plain = new Role("user", [[newLog(), "user"]]).tool("ideas");
  expect(fieldLines(plain.description)).toEqual(["  - title (editable): short name", "  - owner", "  - body (editable)", "  - size (editable)"]);
});
