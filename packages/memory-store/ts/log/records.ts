/**
 * Records: the owner's log primitive. A Log is an append-only `.jsonl` file of actions on items of one record; the
 * state is replayed from it and every view and tool is rendered from that state through a Schema. A Role holds the logs
 * one actor sees and generates its one tool over all of them (`tool(name)`, e.g. the supervisor's and the planner's
 * `brainstorm`); its list answers a compact index (id, seq and one-line fields), one item in full by id, or the index
 * narrowed by field values, and add and edit answer one line `<op> <id> seq <n>`. A Log given a `Fold` keeps the
 * folded state of its actions in `<base>.fold`, written under the append's lock; it is only a cache of the log, and
 * `folded()` rebuilds it whenever it is missing, stale or of another version.
 * `appendWith` lands a batch of add, edit, remove, purge and event changes all or nothing, each checked against the
 * items as the earlier ones leave them. A purge, alone or in a batch, erases the item: the file is replaced in one
 * atomic write without any line of it but one id-only purge line, which keeps seqs and ids unique.
 * A record's `validate` holds rules across fields and items: every add and edit passes it under the lock, a batch's
 * change by change, and its throw writes nothing. A record's `validateResult` judges instead the state a whole write
 * ends in, once per add, edit or `appendWith`, so a batch may break it between two changes. Reading calls neither, so
 * lines older than a rule stay readable.
 * Reading is strict: every non-blank line ending in a newline must be an action (a JSON object with seq number, at and
 * by strings and a known op; id, based_on_seq, data and reason typed when present), else the read throws `corrupt`
 * naming the file and its 1-based line number; blank committed lines are skipped. Only the unterminated last line is
 * ignored: an append writes its lines, each ending in "\n", in one `appendFile` under the lock, so a crash or full disk
 * can tear only that tail, and a lock-free reader may see an append in progress there. The next append, holding the
 * lock, truncates a torn tail before writing.
 * Consumes `ts/lock.ts` (`withLock`) and `ts/util.ts` (`jsonLines`, `ifMissing`, `writeAtomic`, `MemoryStoreError`).
 */
import { appendFile, readFile, truncate } from "node:fs";
import { promisify } from "node:util";
import { withLock } from "../lock.ts";
import { MemoryStoreError, ifMissing, jsonLines, writeAtomic } from "../util.ts";

const readText = promisify(readFile);
const appendText = promisify(appendFile);
const truncateFile = promisify(truncate);
const LOCK_WAIT_MS = 30_000;

type FieldKind = "line" | "text" | "number" | "priority" | "choice" | "lines" | "boolean" | "json";
type FieldOptions = { describe?: string; editable?: boolean; required?: boolean; nullable?: boolean; initial?: unknown };
/** The value type of a field, widened by null when its options say `nullable: true`. */
type Typed<Value, Options extends FieldOptions> = Options extends { nullable: true } ? Value | null : Value;

export type Field<Value = unknown> = {
  kind: FieldKind;
  name: string;
  describe: string;
  editable: boolean;
  required: boolean;
  nullable: boolean;
  options?: readonly string[];
  /** The value a missing field takes on add; undefined: no default, a missing value is refused. */
  initial: Value | undefined;
  check(value: unknown): Value;
};

function field<Value>(kind: FieldKind, initial: Value | undefined, isValid: (value: unknown) => boolean, options: FieldOptions, choices?: readonly string[]): Field<Value> {
  const nullable = options.nullable ?? false;
  return {
    kind,
    name: "",
    describe: options.describe ?? "",
    editable: options.editable ?? true,
    required: options.required ?? false,
    nullable,
    options: choices,
    initial: nullable ? (null as Value) : ((options.initial as Value | undefined) ?? initial),
    check(value) {
      if (nullable && value === null) return value as Value;
      if (!isValid(value)) throw new MemoryStoreError("invalid", `field ${this.name}: ${JSON.stringify(value)} is not a valid ${kind}`);
      return value as Value;
    },
  };
}

const isString = (value: unknown): boolean => typeof value === "string";
const isNumber = (value: unknown): boolean => typeof value === "number" && Number.isFinite(value);
const isLine = (value: unknown): boolean => isString(value) && !String(value).includes("\n");

export const line = <O extends FieldOptions>(options = {} as O): Field<Typed<string, O>> => field("line", "", isLine, options);
export const text = <O extends FieldOptions>(options = {} as O): Field<Typed<string, O>> => field("text", "", isString, options);
export const number = <O extends FieldOptions>(options = {} as O): Field<Typed<number, O>> => field<Typed<number, O>>("number", undefined, isNumber, options);
/** A list of one-line strings. */
export const lines = <O extends FieldOptions>(options = {} as O): Field<Typed<string[], O>> =>
  field<Typed<string[], O>>("lines", [], (value) => Array.isArray(value) && value.every(isLine), options);
/** A number used only for ordering (higher first), never shown; 0 is the lowest. */
export const priority = <O extends FieldOptions>(options = {} as O): Field<Typed<number, O>> => field("priority", 0, isNumber, options);
export function choice<const Options extends readonly string[], O extends FieldOptions = {}>(options: Options, fieldOptions = {} as O): Field<Typed<Options[number], O>> {
  if (options.length === 0) throw new MemoryStoreError("invalid", "choice needs at least one option");
  return field<Typed<Options[number], O>>("choice", undefined, (value) => options.includes(value as string), fieldOptions, options);
}
export const boolean = <O extends FieldOptions>(options = {} as O): Field<Typed<boolean, O>> => field("boolean", false, (value) => typeof value === "boolean", options);
/** Any JSON value, stored as itself; `T` is the caller's claim and is not checked. No default: a missing value is refused. */
export function json<T = unknown>(options: FieldOptions & { nullable: true }): Field<T | null>;
export function json<T = unknown>(options?: FieldOptions): Field<T>;
export function json<T = unknown>(options: FieldOptions = {}): Field<T> {
  return field<T>("json", undefined, isJsonValue, options);
}

/** True when `value` survives `JSON.parse(JSON.stringify(value))` unchanged. */
function isJsonValue(value: unknown): boolean {
  if (value === null || typeof value === "boolean" || typeof value === "string") return true;
  if (typeof value === "number") return Number.isFinite(value);
  // `every` skips holes, which a round trip turns into null.
  if (Array.isArray(value)) return Object.keys(value).length === value.length && value.every(isJsonValue);
  if (typeof value !== "object") return false;
  const prototype = Object.getPrototypeOf(value);
  const isPlainObject = prototype === Object.prototype || prototype === null;
  return isPlainObject && Object.values(value).every(isJsonValue);
}

type Fields = Record<string, Field>;
type Values<F extends Fields> = { [K in keyof F]: F[K] extends Field<infer Value> ? Value : never };
export type Item<F extends Fields = Fields> = { id: string; seq: number; at: string; by: string } & Values<F>;

export type RecordType<F extends Fields = Fields> = {
  name: string;
  describe: string;
  fields: F;
  /** Throws `invalid` on a missing, unknown or wrong value. */
  check(data: Record<string, unknown>): Values<F>;
  /** Throws MemoryStoreError to refuse a write; runs under the log's lock, after the per-field checks. */
  validate?(write: RecordWrite<F>): void;
  /** Throws to refuse a write; called once per add, edit or `appendWith`, under the log's lock, with the state the whole write ends in. */
  validateResult?(result: { changes: readonly { id: string; data: Partial<Values<F>> }[]; items: Item<F>[] }): void;
};
type AnyRecord = RecordType<Fields>;

/** An add or edit as a record's `validate` sees it; it is an edit when `items` holds `id`. */
export type RecordWrite<F extends Fields = Fields> = {
  /** The item's id; on add the id it will get. */
  id: string;
  /** All field values as the write would leave them. */
  values: Values<F>;
  /** On add the data with defaults filled in, on edit only the fields the edit sets. */
  changes: Partial<Values<F>>;
  /** Live items before this write; in a batch as the earlier changes leave them. */
  items: Item<F>[];
};

type RecordDefinition<F extends Fields> = Pick<RecordType<F>, "describe" | "fields" | "validate" | "validateResult">;

export function record<F extends Fields>(name: string, definition: RecordDefinition<F>): RecordType<F> {
  const fields = Object.fromEntries(Object.entries(definition.fields).map(([fieldName, value]) => [fieldName, { ...value, name: fieldName }])) as F;
  return {
    name,
    describe: definition.describe,
    fields,
    check(data) {
      checkKnown(fields, data);
      for (const fieldName of Object.keys(fields)) {
        if (!(fieldName in data)) throw new MemoryStoreError("invalid", `${name}: field ${fieldName} is missing`);
        fields[fieldName].check(data[fieldName]);
      }
      return data as Values<F>;
    },
    validate: definition.validate,
    validateResult: definition.validateResult,
  };
}

function checkKnown(fields: Fields, data: Record<string, unknown>): void {
  for (const [fieldName, value] of Object.entries(data)) {
    if (!(fieldName in fields)) throw new MemoryStoreError("invalid", `unknown field ${fieldName}`);
    fields[fieldName].check(value);
  }
}

export type Op = "add" | "edit" | "remove" | "purge" | "event";
export type Action = { seq: number; at: string; by: string; op: Op; id?: string; based_on_seq?: number; data?: Record<string, unknown>; reason?: string };

/** A consumer's reduction of a log's actions into one state, kept in `<base>.fold` beside the log. */
export type Fold<S> = {
  /** Changes whenever `step` or the shape of S changes; a kept state of another version is never returned. */
  version: string;
  initial: S;
  /** Pure: the state after one action. Called for every action kind (add, edit, remove, purge, event) in seq order. */
  step(state: S, action: Action): S;
};
export type Folded<S> = { seq: number; state: S };
export type SchemaOp = "add" | "edit" | "remove" | "purge" | "list";

/** The fields each op may write; an op not named writes the `editable` fields. */
type Writable = { add?: Field[]; edit?: Field[] };

export type Schema = {
  fields: Field[];
  ops: SchemaOp[];
  writable?: Writable;
  render(items: Item[]): string;
  diff(actions: Action[]): string;
};

type SchemaOptions = {
  /** What is shown and, for one-line kinds, filters a list. */
  fields: Field[];
  ops?: SchemaOp[];
  writable?: Writable;
};

function writableFields(shown: Schema, op: SchemaOp): Field[] {
  const named = op === "add" || op === "edit" ? shown.writable?.[op] : undefined;
  return named ?? shown.fields.filter((visible) => visible.editable);
}

/** A schema as a Log holds it: bound to its record, and answering the compact index a tool's list gives. */
type BoundSchema = Schema & {
  bind(owner: AnyRecord): void;
  /** One line per item matching every filter (field name to value), ordered as `render` orders; `no items` for none. */
  index(items: Item[], filters: Record<string, unknown>): string;
};

/** Kinds whose value is one short line, shown in the index and usable as a list filter. */
const INDEX_KINDS: readonly FieldKind[] = ["line", "number", "choice", "boolean"];

/** What one audience sees and may edit. The owning record is known once a Log binds the schema. */
export function schema(options: SchemaOptions): BoundSchema {
  let owner: AnyRecord | undefined;
  const visible = options.fields;
  const writable = [...(options.writable?.add ?? []), ...(options.writable?.edit ?? [])];
  const hidden = writable.find((named) => !visible.includes(named));
  if (hidden) throw new MemoryStoreError("invalid", `writable field ${hidden.name} is not one of the schema's fields`);
  const indexFields = visible.filter((shown) => INDEX_KINDS.includes(shown.kind));
  const show = (shown: Field, value: unknown): string => {
    if (shown.kind === "json") return JSON.stringify(value);
    return Array.isArray(value) ? value.join(", ") : String(value);
  };
  const renderItem = (item: Item): string => {
    const hasTitle = owner !== undefined && "title" in owner.fields;
    const heading = hasTitle ? `## ${item.title as string} (${item.id}, seq ${item.seq})` : `## ${item.id} (seq ${item.seq})`;
    const body = visible.filter((shown) => shown.kind !== "priority" && shown.name !== "title").map((shown) => `- ${shown.name}: ${show(shown, item[shown.name])}`);
    return [heading, ...body].join("\n");
  };
  const orderedForRender = (items: Item[]): Item[] => {
    const priorityField = visible.find((shown) => shown.kind === "priority");
    // Array sort is stable, so equal priorities keep add order.
    return priorityField ? items.toSorted((a, b) => (b[priorityField.name] as number) - (a[priorityField.name] as number)) : items;
  };
  const indexLine = (item: Item): string => {
    const hasValue = (shown: Field): boolean => item[shown.name] !== null && item[shown.name] !== undefined && item[shown.name] !== "";
    const values = indexFields.filter(hasValue).map((shown) => `${shown.name}: ${show(shown, item[shown.name])}`);
    return [`${item.id} seq ${item.seq}`, ...values].join(" | ");
  };
  const filterField = (fieldName: string): Field => {
    const found = indexFields.find((shown) => shown.name === fieldName);
    if (found) return found;
    const filterable = indexFields.map((shown) => shown.name).join(", ") || "none";
    throw new MemoryStoreError("invalid", `field ${fieldName} cannot filter list; filterable: ${filterable}`);
  };
  const describeAction = (action: Action): string | undefined => {
    const shownField = (fieldName: string): Field | undefined => visible.find((shown) => shown.name === fieldName && shown.kind !== "priority");
    const visibleData = Object.entries(action.data ?? {}).filter(([fieldName]) => shownField(fieldName) !== undefined);
    const changes = visibleData.map(([fieldName, value]) => `${fieldName}: ${show(shownField(fieldName) as Field, value)}`).join("; ");
    const because = action.reason === undefined ? "" : ` (reason: ${action.reason})`;
    switch (action.op) {
      case "add": return `seq ${action.seq} add ${action.id} by ${action.by}: ${changes}${because}`;
      case "edit": return visibleData.length > 0 || because ? `seq ${action.seq} edit ${action.id} by ${action.by}: ${changes}${because}` : undefined;
      case "remove": return `seq ${action.seq} remove ${action.id} by ${action.by}${because}`;
      case "purge": return `seq ${action.seq} purge ${action.id} by ${action.by}${because}`;
      case "event": return `seq ${action.seq} event by ${action.by}: ${JSON.stringify(action.data)}`;
    }
  };
  return {
    fields: visible,
    ops: options.ops ?? ["add", "edit", "remove", "list"],
    writable: options.writable,
    bind(record) {
      owner = record;
    },
    render(items) {
      return orderedForRender(items).map(renderItem).join("\n\n");
    },
    index(items, filters) {
      const checked = Object.entries(filters).map(([fieldName, value]) => [fieldName, filterField(fieldName).check(value)] as const);
      const matching = items.filter((item) => checked.every(([fieldName, value]) => item[fieldName] === value));
      if (matching.length === 0) return "no items";
      return orderedForRender(matching).map(indexLine).join("\n");
    },
    diff(actions) {
      return actions.map(describeAction).filter((entry) => entry !== undefined).join("\n");
    },
  };
}

/** An edit refused because the item changed after its `based_on_seq`; `actions` are the item's lines since. */
export class StaleEdit extends MemoryStoreError {
  readonly actions: Action[];
  constructor(id: string, actions: Action[]) {
    super("refused", `${id} changed after the edit's based_on_seq`);
    this.actions = actions;
  }
}

export type RecordTool = {
  name: string;
  label: string;
  description: string;
  parameters: { type: "object"; properties: Record<string, unknown>; required: string[] };
  execute(toolCallId: string, params: Record<string, unknown>): Promise<ToolAnswer>;
};
type ToolAnswer = { content: { type: "text"; text: string }[]; details: undefined; isError?: true };
const textAnswer = (text: string): ToolAnswer => ({ content: [{ type: "text", text }], details: undefined });
const errorAnswer = (text: string): ToolAnswer => ({ ...textAnswer(text), isError: true });

const OP_NEEDS: Record<SchemaOp, string> = {
  add: "add: data with the required fields",
  edit: "edit: id, based_on_seq (the item's seq you last saw) and data with the fields to change",
  remove: "remove: id",
  purge: "purge: id",
  list: "list: nothing for the index of all items (id, seq and short fields); id for that item in full; data with field values (line, number, choice or boolean fields) to narrow the index to the items matching all of them",
};

const isRefusedWhenMissing = (defined: Field): boolean => !defined.nullable && (defined.required || defined.initial === undefined);

const idNumber = (id: string | undefined): number => Number(id?.slice(id.lastIndexOf("-") + 1) ?? 0) || 0;

export class Log<F extends Fields = Fields, S = unknown> {
  readonly record: RecordType<F>;
  readonly file: string;
  private readonly schemas: Record<string, BoundSchema>;
  private readonly lockPath: string;
  private readonly fold: Fold<S> | undefined;
  private readonly foldPath: string;

  constructor(owner: RecordType<F>, file: string, schemas: Record<string, ReturnType<typeof schema>>, options: { fold?: Fold<S> } = {}) {
    if (!file.endsWith(".jsonl")) throw new MemoryStoreError("invalid", `log file ${file} must end in .jsonl`);
    for (const [schemaName, bound] of Object.entries(schemas)) {
      const isOwnField = (shown: Field): boolean => owner.fields[shown.name] === shown;
      if (!bound.fields.every(isOwnField)) throw new MemoryStoreError("invalid", `schema ${schemaName} names a field that is not of ${owner.name}`);
      const unaddable = bound.ops.includes("add") ? Object.values(owner.fields).find((defined) => isRefusedWhenMissing(defined) && !writableFields(bound, "add").includes(defined)) : undefined;
      if (unaddable) throw new MemoryStoreError("invalid", `schema ${schemaName} offers add but cannot expose required field ${unaddable.name}`);
      bound.bind(owner);
    }
    const base = file.slice(0, -".jsonl".length);
    this.record = owner;
    this.file = file;
    this.schemas = schemas;
    this.lockPath = `${base}.lock`;
    this.fold = options.fold;
    this.foldPath = `${base}.fold`;
  }

  async add(data: Partial<Values<F>>, by: string, reason?: string): Promise<Item<F>> {
    const filled = this.withDefaults(data as Record<string, unknown>);
    this.record.check(filled);
    const action = await this.append((seq, actions) => {
      const id = `${this.record.name}-${nextIdNumber(actions)}`;
      const live = liveItems(actions);
      this.validateWrite(live, id, filled);
      const draft = { op: "add" as const, id, data: filled, seq, by, reason };
      applyAction(live, { ...draft, at: new Date().toISOString() });
      this.validateWrittenResult(live, [draft]);
      return draft;
    });
    return (await this.get(action.id as string)) as Item<F>;
  }

  async edit(id: string, changes: Partial<Values<F>>, by: string, based_on_seq: number, reason?: string): Promise<Item<F>> {
    if (Object.keys(changes).length === 0) throw new MemoryStoreError("invalid", `edit of ${id} changes no field`);
    checkKnown(this.record.fields, changes as Record<string, unknown>);
    await this.locked(async () => {
      const actions = await this.readActions();
      const live = liveItems(actions);
      const item = live.get(id);
      if (!item) throw new MemoryStoreError("not_found", `no item ${id} in ${this.file}`);
      if (item.seq > based_on_seq) throw new StaleEdit(id, actions.filter((action) => action.id === id && action.seq > based_on_seq));
      this.validateWrite(live, id, changes as Record<string, unknown>);
      const draft = { op: "edit" as const, id, based_on_seq, data: changes as Record<string, unknown>, seq: lastSeq(actions) + 1, by, reason };
      applyAction(live, { ...draft, at: new Date().toISOString() });
      this.validateWrittenResult(live, [draft]);
      await this.appendLocked(actions, [draft]);
    });
    return (await this.get(id)) as Item<F>;
  }

  async remove(id: string, by: string, reason?: string): Promise<void> {
    await this.locked(async () => {
      const actions = await this.readActions();
      if (!replay(actions).some((live) => live.id === id)) throw new MemoryStoreError("not_found", `no item ${id} in ${this.file}`);
      await this.appendLocked(actions, [{ op: "remove", id, seq: lastSeq(actions) + 1, by, reason }]);
    });
  }

  /** Deletes the item entirely: the file is rewritten without its lines, one id-only purge line keeps seq and ids unique. */
  async purge(id: string, by: string, reason?: string): Promise<void> {
    await this.locked(async () => {
      const actions = await this.readActions();
      await this.writeLocked(actions, this.draftChanges(actions, [{ op: "purge", id, reason }], by));
    });
  }

  /** Something that happened and forms no state, e.g. a notice. */
  async event(data: Record<string, unknown>, by: string): Promise<Action> {
    return this.append((seq) => ({ op: "event", data, seq, by }));
  }

  /**
   * Compare-and-append: `decide` sees the log under its lock and returns the changes to append, or null for none.
   * - All changes are checked before any is written, then written in one append, or with a purge in one atomic rewrite
   * - Resolves the batch's lines as they stand in the file (none of a purged item but its purge line), or null for null
   * - An edit carries no based_on_seq: `decide` sees the items under the lock and checks conflicts itself
   * - `decide` must not call a write method of this Log: it runs inside the lock they wait for
   */
  async appendWith(decide: (view: LogView<F, S>) => Change<F>[] | null | Promise<Change<F>[] | null>, by: string): Promise<Action[] | null> {
    return this.locked(async () => {
      const actions = await this.readActions();
      const fold = this.fold;
      const view: LogView<F, S> = { items: replay(actions) as Item<F>[], seq: lastSeq(actions), fold: fold ? await this.foldOf(fold, actions) : undefined };
      const changes = await decide(view);
      if (changes === null) return null;
      if (changes.length === 0) return [];
      return this.writeLocked(actions, this.draftChanges(actions, changes, by));
    });
  }

  async state(): Promise<Item<F>[]> {
    return replay(await this.readActions()) as Item<F>[];
  }

  /** The fold over every action of the log; a current kept state is returned without lock or replay. */
  async folded(): Promise<Folded<S>> {
    const fold = this.fold;
    if (!fold) throw new MemoryStoreError("invalid", `log ${this.file} has no fold`);
    const [kept, fileText] = await Promise.all([this.readKeptFold(fold), ifMissing(readText(this.file, "utf8"), "")]);
    if (kept?.seq === lastLineSeq(this.file, fileText)) return kept;
    return this.locked(async () => {
      const actions = await this.readActions();
      const seq = lastSeq(actions);
      if (actions.length === 0) return { seq, state: fold.initial };
      const keptByNow = await this.readKeptFold(fold);
      if (keptByNow?.seq === seq) return keptByNow;
      const rebuilt = { seq, state: foldActions(fold, actions) };
      await this.writeKeptFold(fold, rebuilt);
      return rebuilt;
    });
  }

  async get(id: string): Promise<Item<F> | undefined> {
    return (await this.state()).find((item) => item.id === id);
  }

  async query(filter: (item: Item<F>) => boolean): Promise<Item<F>[]> {
    return (await this.state()).filter(filter);
  }

  async since(seq: number): Promise<Action[]> {
    return (await this.readActions()).filter((action) => action.seq > seq);
  }

  async lastSeq(): Promise<number> {
    return lastSeq(await this.readActions());
  }

  async render(schemaName: string): Promise<string> {
    return this.schema(schemaName).render(await this.state());
  }

  async diff(schemaName: string, seq: number): Promise<string> {
    return this.schema(schemaName).diff(await this.since(seq));
  }

  /** Runs one write op as a generated tool takes it; answers the item after add and edit, null after remove and purge. */
  async perform(schemaName: string, op: Exclude<SchemaOp, "list">, params: Record<string, unknown>, by: string): Promise<Item<F> | null> {
    const shown = this.schema(schemaName);
    if (!shown.ops.includes(op)) throw new MemoryStoreError("invalid", `schema ${schemaName} does not offer ${op}`);
    const { id, based_on_seq, reason, ...fields } = params as { id: string; based_on_seq: number; reason: unknown } & Record<string, unknown>;
    if (reason !== undefined && typeof reason !== "string") throw new MemoryStoreError("invalid", `reason must be a string, got ${typeof reason}`);
    const allowed = writableFields(shown, op).map((writable) => writable.name);
    const refused = Object.keys(fields).find((name) => !allowed.includes(name));
    if (refused) throw new MemoryStoreError("invalid", `field ${refused} is not ${shown.writable ? `writable by ${op}` : "editable"} in schema ${schemaName}`);
    switch (op) {
      case "add": return this.add(fields as Partial<Values<F>>, by, reason);
      case "edit":
        try {
          return await this.edit(id, fields as Partial<Values<F>>, by, based_on_seq, reason);
        } catch (error) {
          if (!(error instanceof StaleEdit)) throw error;
          throw new MemoryStoreError("refused", `${id} changed meanwhile, nothing changed:\n${shown.diff(error.actions)}`);
        }
      case "remove": await this.remove(id, by, reason); return null;
      case "purge": await this.purge(id, by, reason); return null;
    }
  }

  /**
   * Runs one op as a tool call. Answers list as `list` does; add and edit as `<op> <id> seq <n>`, the seq after the
   * write; remove and purge as `removed <id>` / `purged <id>`; an error as its message.
   */
  async answer(schemaName: string, op: SchemaOp, params: Record<string, unknown>, by: string): Promise<ToolAnswer> {
    try {
      if (op === "list") return textAnswer(await this.list(schemaName, params));
      const item = await this.perform(schemaName, op, params, by);
      return textAnswer(item ? `${op} ${item.id} seq ${item.seq}` : `${op === "remove" ? "removed" : "purged"} ${params.id}`);
    } catch (error) {
      return errorAnswer((error as Error).message);
    }
  }

  /**
   * The list a tool call answers: the index of the live items, narrowed by the field values in `params`, or with `id`
   * that item rendered in full. `id` together with field values is refused: an item is not filtered.
   */
  private async list(schemaName: string, params: Record<string, unknown>): Promise<string> {
    const shown = this.boundSchema(schemaName);
    const { id, based_on_seq, reason, ...fieldValues } = params;
    const filters = Object.fromEntries(Object.entries(fieldValues).filter(([, value]) => value !== undefined));
    const items = await this.state();
    if (id === undefined) return this.listIndex(schemaName, items, filters);
    if (Object.keys(filters).length > 0) throw new MemoryStoreError("invalid", `list takes either id or field values to filter by, not both`);
    const item = items.find((live) => live.id === id);
    if (!item) throw new MemoryStoreError("not_found", `no item ${id} in ${this.file}`);
    return shown.render([item]);
  }

  /** What a tool's list without an id answers; a log may override it to leave items out by default. */
  protected listIndex(schemaName: string, items: Item<F>[], filters: Record<string, unknown>): string {
    return this.boundSchema(schemaName).index(items, filters);
  }

  /** Runs `act` under the log's lock file, queued behind this process's other holders by `withLock`. */
  private locked<T>(act: () => Promise<T>): Promise<T> {
    return withLock(this.lockPath, `log ${this.file} is busy`, LOCK_WAIT_MS, act);
  }

  schema(schemaName: string): Schema {
    return this.boundSchema(schemaName);
  }

  private boundSchema(schemaName: string): BoundSchema {
    const found = this.schemas[schemaName];
    if (!found) throw new MemoryStoreError("invalid", `log ${this.file} has no schema ${schemaName}`);
    return found;
  }

  private withDefaults(data: Record<string, unknown>): Record<string, unknown> {
    const filled = { ...data };
    for (const [fieldName, defined] of Object.entries(this.record.fields)) {
      if (fieldName in filled) continue;
      if (isRefusedWhenMissing(defined)) throw new MemoryStoreError("invalid", `${this.record.name}: field ${fieldName} is required`);
      filled[fieldName] = defined.initial;
    }
    return filled;
  }

  /** Runs the record's `validate` on a write that sets `changes` on item `id`, before it is applied to `live`. */
  private validateWrite(live: Map<string, Item>, id: string, changes: Record<string, unknown>): void {
    if (!this.record.validate) return;
    const written: Record<string, unknown> = { ...live.get(id), ...changes };
    const values = Object.fromEntries(Object.keys(this.record.fields).map((fieldName) => [fieldName, written[fieldName]]));
    this.record.validate({ id, values: values as Values<F>, changes: { ...changes } as Partial<Values<F>>, items: [...live.values()] as Item<F>[] });
  }

  /** Runs the record's `validateResult` on a whole write of `drafts`, `live` being the items all of them leave. */
  private validateWrittenResult(live: Map<string, Item>, drafts: Omit<Action, "at">[]): void {
    if (!this.record.validateResult) return;
    const written = drafts.filter((draft) => draft.op === "add" || draft.op === "edit");
    if (written.length === 0) return;
    const changes = written.map((draft) => ({ id: draft.id as string, data: { ...draft.data } as Partial<Values<F>> }));
    this.record.validateResult({ changes, items: [...live.values()] as Item<F>[] });
  }

  private async readActions(): Promise<Action[]> {
    return parseActions(this.file, await ifMissing(readText(this.file, "utf8"), ""));
  }

  private async append(build: (seq: number, actions: Action[]) => Omit<Action, "at">): Promise<Action> {
    return this.locked(async () => {
      const actions = await this.readActions();
      const [action] = await this.appendLocked(actions, [build(lastSeq(actions) + 1, actions)]);
      return action as Action;
    });
  }

  /**
   * The append path of add, edit, remove, event and of a batch without purge. Holding the lock, `drafts` follow `actions` (the
   * lines read under it) in one append, after the kept fold is stepped over them, so a throwing step writes nothing.
   */
  private async appendLocked(actions: Action[], drafts: Omit<Action, "at">[]): Promise<Action[]> {
    const appended = stamped(drafts);
    const fold = this.fold;
    const foldedAfterAppend = fold ? await this.foldAfter(fold, actions, appended) : undefined;
    const fileText = await ifMissing(readText(this.file, "utf8"), "");
    const committedText = fileText.slice(0, fileText.lastIndexOf("\n") + 1);
    const hasTornTail = committedText.length < fileText.length;
    if (hasTornTail) await truncateFile(this.file, Buffer.byteLength(committedText));
    const appendedLines = appended.map((action) => `${JSON.stringify(action)}\n`).join("");
    await appendText(this.file, appendedLines);
    if (fold && foldedAfterAppend) await this.writeKeptFold(fold, foldedAfterAppend);
    return appended;
  }

  /**
   * The write path of purge and appendWith: `drafts` follow `actions` in one append or, when they purge items, the file
   * is replaced in one atomic write holding no line of a purged item but its purge line. Resolves the drafts' lines as
   * written.
   */
  private async writeLocked(actions: Action[], drafts: Omit<Action, "at">[]): Promise<Action[]> {
    const purgedIds = new Set(drafts.filter((draft) => draft.op === "purge").map((draft) => draft.id));
    if (purgedIds.size === 0) return this.appendLocked(actions, drafts);
    const isKept = (action: Action): boolean => action.op === "purge" || !purgedIds.has(action.id);
    const written = stamped(drafts).filter(isKept);
    const remaining = [...actions.filter(isKept), ...written];
    const fold = this.fold;
    // Folded before the rewrite, so a throwing step leaves the log as it was.
    const foldedAfterRewrite = fold ? { seq: lastSeq(remaining), state: foldActions(fold, remaining) } : undefined;
    await writeAtomic(this.file, remaining.map((action) => `${JSON.stringify(action)}\n`).join(""));
    if (fold && foldedAfterRewrite) await this.writeKeptFold(fold, foldedAfterRewrite);
    return written;
  }

  /** The fold once `appended` follow `actions`. */
  private async foldAfter(fold: Fold<S>, actions: Action[], appended: Action[]): Promise<Folded<S>> {
    const base = await this.foldOf(fold, actions);
    return { seq: lastSeq([...actions, ...appended]), state: foldActions({ ...fold, initial: base }, appended) };
  }

  /** The fold's state after `actions`: the kept state when it is current for them, else a replay. */
  private async foldOf(fold: Fold<S>, actions: Action[]): Promise<S> {
    const kept = await this.readKeptFold(fold);
    return kept?.seq === lastSeq(actions) ? kept.state : foldActions(fold, actions);
  }

  /** The actions `changes` stand for after `actions`, checked in order against the items as the earlier changes leave them. */
  private draftChanges(actions: Action[], changes: Change<F>[], by: string): Omit<Action, "at">[] {
    const live = liveItems(actions);
    const at = new Date().toISOString();
    const addedIds = new Set(actions.filter((action) => action.op === "add").map((action) => action.id as string));
    const notFound = (id: string): MemoryStoreError => new MemoryStoreError("not_found", `no item ${id} in ${this.file}`);
    let seq = lastSeq(actions);
    let nextId = nextIdNumber(actions);
    const draftChange = (change: Change<F>): Omit<Action, "at"> => {
      switch (change.op) {
        case "add": {
          const filled = this.withDefaults(change.data as Record<string, unknown>);
          this.record.check(filled);
          const id = `${this.record.name}-${nextId++}`;
          this.validateWrite(live, id, filled);
          addedIds.add(id);
          return { op: "add", id, data: filled, seq, by, reason: change.reason };
        }
        case "edit": {
          if (!live.has(change.id)) throw notFound(change.id);
          const data = change.data as Record<string, unknown>;
          if (Object.keys(data).length === 0) throw new MemoryStoreError("invalid", `edit of ${change.id} changes no field`);
          checkKnown(this.record.fields, data);
          this.validateWrite(live, change.id, data);
          return { op: "edit", id: change.id, data, seq, by, reason: change.reason };
        }
        case "remove":
          if (!live.has(change.id)) throw notFound(change.id);
          return { op: "remove", id: change.id, seq, by, reason: change.reason };
        case "purge":
          if (!addedIds.delete(change.id)) throw notFound(change.id);
          return { op: "purge", id: change.id, seq, by, reason: change.reason };
        case "event":
          return { op: "event", data: change.data, seq, by };
      }
    };
    const drafts = changes.map((change) => {
      seq += 1;
      const draft = draftChange(change);
      applyAction(live, { ...draft, at });
      return draft;
    });
    this.validateWrittenResult(live, drafts);
    return drafts;
  }

  /** The kept fold of `fold`'s version; undefined when the file is missing, malformed or of another version. */
  private async readKeptFold(fold: Fold<S>): Promise<Folded<S> | undefined> {
    const [kept] = jsonLines<Partial<KeptFold<S>>>(await ifMissing(readText(this.foldPath, "utf8"), ""));
    const isOfThisFold = kept?.version === fold.version && typeof kept.seq === "number" && "state" in kept;
    return isOfThisFold ? { seq: kept.seq as number, state: kept.state as S } : undefined;
  }

  private async writeKeptFold(fold: Fold<S>, folded: Folded<S>): Promise<void> {
    const kept: KeptFold<S> = { version: fold.version, ...folded };
    await writeAtomic(this.foldPath, JSON.stringify(kept));
  }
}

/** One change `appendWith`'s decide asks for. */
export type Change<F extends Fields = Fields> =
  | { op: "add"; data: Partial<Values<F>>; reason?: string }
  | { op: "edit"; id: string; data: Partial<Values<F>>; reason?: string }
  | { op: "remove"; id: string; reason?: string }
  | { op: "purge"; id: string; reason?: string }
  | { op: "event"; data: Record<string, unknown> };

/** The log as `appendWith`'s decide sees it under the lock. */
export type LogView<F extends Fields = Fields, S = unknown> = {
  /** Live items, as state() answers at this moment. */
  items: Item<F>[];
  /** Last seq of the log, 0 when empty or missing. */
  seq: number;
  /** The fold's state at `seq`; undefined when the Log has no fold. */
  fold: S | undefined;
};

/** The content of `<base>.fold`. */
type KeptFold<S> = { version: string } & Folded<S>;

/** `drafts` as written lines, all stamped with this moment and with the keys in file order. */
const stamped = (drafts: Omit<Action, "at">[]): Action[] => {
  const at = new Date().toISOString();
  return drafts.map((draft) => ({ seq: draft.seq, at, by: draft.by, op: draft.op, id: draft.id, based_on_seq: draft.based_on_seq, data: draft.data, reason: draft.reason }));
};

const nextIdNumber = (actions: Action[]): number => Math.max(0, ...actions.map((action) => idNumber(action.id))) + 1;

const foldActions = <S>(fold: Pick<Fold<S>, "initial" | "step">, actions: Action[]): S => actions.reduce((state, action) => fold.step(state, action), fold.initial);

const lastSeq = (actions: Action[]): number => actions.at(-1)?.seq ?? 0;

/** The seq of the last non-blank committed line, parsing only that line; throws `corrupt` when it is no action. */
function lastLineSeq(file: string, fileText: string): number {
  const fileLines = committedLines(fileText);
  const lastIndex = fileLines.findLastIndex((fileLine) => !isBlank(fileLine));
  return lastIndex === -1 ? 0 : parseAction(file, fileLines[lastIndex], lastIndex + 1).seq;
}

/** The lines of `fileText` that end in a newline; the unterminated tail is an append in progress or torn. */
function committedLines(fileText: string): string[] {
  return fileText.split("\n").slice(0, -1);
}

const isBlank = (fileLine: string): boolean => fileLine === "";

/** The actions of a log's text; blank committed lines are skipped, any other that is no action throws `corrupt`. */
function parseActions(file: string, fileText: string): Action[] {
  return committedLines(fileText).flatMap((fileLine, index) => (isBlank(fileLine) ? [] : [parseAction(file, fileLine, index + 1)]));
}

/** `lineNumber` is the line's 1-based number in the file, blank lines counted. */
function parseAction(file: string, fileLine: string, lineNumber: number): Action {
  const [value] = jsonLines<Record<string, unknown>>(fileLine);
  if (!value || !isAction(value)) {
    throw new MemoryStoreError("corrupt", `log ${file} line ${lineNumber} is no action; expected a JSON object with seq, at, by and op`);
  }
  return value;
}

const OPS: ReadonlySet<string> = new Set<Op>(["add", "edit", "remove", "purge", "event"]);

const isJsonObject = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null && !Array.isArray(value);

/** True for the shape of `Action`: seq, at, by and a known op always; id, based_on_seq, data and reason typed when present. */
function isAction(value: Record<string, unknown>): value is Action {
  const hasRequiredFields = typeof value.seq === "number" && typeof value.at === "string" && typeof value.by === "string" && OPS.has(value.op as string);
  const hasValidOptionalFields =
    (value.id === undefined || typeof value.id === "string") &&
    (value.based_on_seq === undefined || typeof value.based_on_seq === "number") &&
    (value.data === undefined || isJsonObject(value.data)) &&
    (value.reason === undefined || typeof value.reason === "string");
  return hasRequiredFields && hasValidOptionalFields;
}

/** The live items after applying `actions` in order. */
function replay(actions: Action[]): Item[] {
  return [...liveItems(actions).values()];
}

/** The live items after applying `actions` in order, by id. */
function liveItems(actions: Action[]): Map<string, Item> {
  const items = new Map<string, Item>();
  for (const action of actions) applyAction(items, action);
  return items;
}

/** Changes `items` by one action. */
function applyAction(items: Map<string, Item>, action: Action): void {
  const stamp = { seq: action.seq, at: action.at, by: action.by };
  const id = action.id as string;
  const existing = items.get(id);
  if (action.op === "add") items.set(id, { ...action.data, id, ...stamp } as Item);
  if (action.op === "edit" && existing) items.set(id, { ...existing, ...action.data, ...stamp });
  if (action.op === "remove" || action.op === "purge") items.delete(id);
}

export class Role {
  readonly name: string;
  readonly table: ReadonlyArray<[Log, string]>;

  constructor(name: string, table: ReadonlyArray<[Log, string]>) {
    this.name = name;
    this.table = table;
  }

  /** One tool over every log of the table: `record` and `op` pick the log and op, `id`, `based_on_seq`, `reason` and `data` feed it. */
  tool(name: string): RecordTool {
    const byRecord = new Map(this.table.map(([log, schemaName]) => [log.record.name, { log, shown: log.schema(schemaName), schemaName }]));
    const ops = [...new Set([...byRecord.values()].flatMap(({ shown }) => shown.ops))];
    const writeMark = (shown: Field, by: Schema): string => {
      if (!by.writable) return shown.editable ? " (editable)" : "";
      const writingOps = (["add", "edit"] as const).filter((op) => by.ops.includes(op) && writableFields(by, op).includes(shown));
      return writingOps.length > 0 ? ` (${writingOps.join(", ")})` : "";
    };
    const describeField = (shown: Field, by: Schema): string => {
      const mark = writeMark(shown, by);
      return `  - ${shown.name}${mark}${shown.describe ? `: ${shown.describe}` : ""}`;
    };
    const recordLines = [...byRecord.entries()].flatMap(([recordName, { log, shown }]) => [
      `- ${recordName}: ${log.record.describe} Ops: ${shown.ops.join(", ")}.`,
      ...shown.fields.map((visible) => describeField(visible, shown)),
    ]);
    const description = [
      `Act on a record: pass record and op; id, based_on_seq and data as the op needs.`,
      "Records:",
      ...recordLines,
      "Per op:",
      ...ops.map((op) => `- ${OP_NEEDS[op]}`),
      "Every write op may carry reason: why the change is made, stored with it.",
    ].join("\n");
    const role = this;
    return {
      name,
      label: name,
      description,
      parameters: {
        type: "object",
        properties: {
          record: { type: "string", enum: [...byRecord.keys()] },
          op: { type: "string", enum: ops },
          id: { type: "string", description: "the item edit, remove and purge act on; with list, the one item to show in full" },
          based_on_seq: { type: "number" },
          reason: { type: "string" },
          data: { type: "object", description: "field values: add and edit write them; list narrows its index to the items matching all of them" },
        },
        required: ["record", "op"],
      },
      async execute(_toolCallId, params) {
        const target = byRecord.get(params.record as string);
        if (!target) return errorAnswer(`unknown record ${params.record}; records: ${[...byRecord.keys()].join(", ")}`);
        const op = params.op as SchemaOp;
        if (!target.shown.ops.includes(op)) return errorAnswer(`record ${params.record} does not offer op ${op}; offered: ${target.shown.ops.join(", ")}`);
        const needsId = op === "edit" || op === "remove" || op === "purge";
        if (needsId && typeof params.id !== "string") return errorAnswer(`${op} of ${params.record} needs id`);
        if (op === "edit" && typeof params.based_on_seq !== "number") return errorAnswer(`edit of ${params.record} needs based_on_seq`);
        const data = params.data ?? {};
        const isObject = typeof data === "object" && data !== null && !Array.isArray(data);
        if (!isObject) return errorAnswer(`data of ${params.record} ${op} must be an object of field values`);
        return target.log.answer(target.schemaName, op, { ...data, id: params.id, based_on_seq: params.based_on_seq, reason: params.reason }, role.name);
      },
    };
  }
}
