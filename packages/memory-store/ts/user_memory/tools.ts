/**
 * The user_memory plugin's four agent tools: definitions for MCP and one call entry (contracts user-memory-plugin
 * and user-memory-text).
 * - A tool validates its arguments against its own `inputSchema`, translates them to `topicTree`, `readTopic` and
 *   `editTopics` (topics.ts, edit.ts) and formats the answer through lines.ts; it holds no memory logic
 * - memory_edit passes every op to `editTopics` as it is, `create_topic` renamed `create`: the ops and fields an edit
 *   takes are checked there
 * - A call never rejects for a bad call, unknown topic, conflict or busy store: it answers a `failed` line; only a
 *   corrupt topic log (and an error that is no `UserMemoryError`) rejects
 * - `isError` is derived from the text: true exactly when it holds a `failed` line
 */
import { editTopics } from "./edit.ts";
import { failedLine, flattenTopics, hasFailedLine, topicText, treeText, writeResultLine } from "./lines.ts";
import { INBOX, UserMemoryError, readTopic, topicTree, type TopicEdit, type UserMemoryOptions } from "./topics.ts";

export type UserMemoryToolName = "memory_tree" | "memory_read" | "memory_remember" | "memory_edit";
export type UserMemoryToolContext = UserMemoryOptions & { actor: string };

/** The subset of JSON Schema the tools' inputs use; `validate` checks exactly these keywords. */
type JsonSchema = {
  type: "object" | "array" | "string" | "boolean";
  description?: string;
  properties?: Record<string, JsonSchema>;
  required?: string[];
  additionalProperties?: false;
  items?: JsonSchema;
  minItems?: number;
  minLength?: number;
  enum?: string[];
};

type ToolDefinition = { name: UserMemoryToolName; description: string; inputSchema: JsonSchema };

const EDIT_OPS = ["add", "update", "remove", "purge", "move", "describe", "create_topic"] as const;
type ToolOp = {
  op: (typeof EDIT_OPS)[number];
  topic: string;
  id?: string;
  text?: string;
  why?: string;
  expect?: string;
  to?: string;
  descriptor?: string;
  pinned?: boolean;
};

const string: JsonSchema = { type: "string" };
const nonEmptyString: JsonSchema = { type: "string", minLength: 1 };

function objectSchema(properties: Record<string, JsonSchema>, required: string[] = []): JsonSchema {
  return { type: "object", properties, ...(required.length > 0 ? { required } : {}), additionalProperties: false };
}

const opSchema = objectSchema(
  {
    op: { type: "string", enum: [...EDIT_OPS] },
    topic: string,
    id: { type: "string", description: "Fact id" },
    text: string,
    why: string,
    expect: { type: "string", description: "Text you last read; a different current text is a conflict" },
    to: { type: "string", description: "Target topic path" },
    descriptor: string,
    pinned: { type: "boolean", description: "Shown in full in every prompt" },
  },
  ["op", "topic"],
);

export const USER_MEMORY_TOOLS: readonly ToolDefinition[] = [
  {
    name: "memory_tree",
    description: "List the topics under a path, each with its description and fact count.",
    inputSchema: objectSchema({ path: { type: "string", description: "Omit for the whole tree" } }),
  },
  {
    name: "memory_read",
    description: "Read the facts of one or more topics.",
    inputSchema: objectSchema({ topics: { type: "array", items: string, minItems: 1 } }, ["topics"]),
  },
  {
    name: "memory_remember",
    description: "Save one fact to a topic, or to the inbox without one. Returns the topic's facts.",
    inputSchema: objectSchema(
      { fact: nonEmptyString, why: nonEmptyString, topic: { type: "string", description: "Omit for the inbox" } },
      ["fact", "why"],
    ),
  },
  {
    name: "memory_edit",
    description: "Update, remove, move or describe facts and topics, all in one batch.",
    inputSchema: objectSchema({ ops: { type: "array", items: opSchema, minItems: 1 } }, ["ops"]),
  },
];

type ToolHandler = (args: never, context: UserMemoryToolContext) => Promise<string>;

const HANDLERS: Record<UserMemoryToolName, ToolHandler> = {
  memory_tree: treeAnswer,
  memory_read: readAnswer,
  memory_remember: rememberAnswer,
  memory_edit: editAnswer,
};

/** Runs tool `name` with the model's `args`; edits record `context.actor` as who made them. */
export async function callUserMemoryTool(
  name: UserMemoryToolName,
  args: unknown,
  context: UserMemoryToolContext,
): Promise<{ text: string; isError: boolean }> {
  const text = await answerOf(name, args, context);
  return { text, isError: hasFailedLine(text) };
}

async function answerOf(name: UserMemoryToolName, args: unknown, context: UserMemoryToolContext): Promise<string> {
  const tool = USER_MEMORY_TOOLS.find((definition) => definition.name === name);
  if (!tool) {
    const toolNames = USER_MEMORY_TOOLS.map((definition) => definition.name).join(", ");
    return failedLine(String(name), "invalid", `unknown tool; use one of ${toolNames}`);
  }
  const violation = validate(args, tool.inputSchema, "arguments");
  if (violation) return failedLine(name, "invalid", `${violation}; call it again with arguments its schema allows`);
  try {
    return await HANDLERS[name](args as never, context);
  } catch (error) {
    if (isAnswerableError(error)) return failedLine(name, error.code, error.message);
    throw error;
  }
}

/** Every `UserMemoryError` but `corrupt` is answered as a failed line; the rest rejects the call. */
function isAnswerableError(error: unknown): error is UserMemoryError {
  return error instanceof UserMemoryError && error.code !== "corrupt";
}

/** The first way `value` breaks `schema`, said in words; undefined when it fits. */
function validate(value: unknown, schema: JsonSchema, where: string): string | undefined {
  if (!hasType(value, schema.type)) return `${where} must be ${schema.type === "array" ? "an array" : `a ${schema.type}`}`;
  if (schema.enum && !schema.enum.includes(value as string)) return `${where} must be one of ${schema.enum.join(", ")}`;
  if (schema.minLength !== undefined && (value as string).length < schema.minLength) return `${where} must not be empty`;
  if (schema.type === "array") return validateArray(value as unknown[], schema, where);
  if (schema.type === "object") return validateObject(value as Record<string, unknown>, schema, where);
  return undefined;
}

function hasType(value: unknown, type: JsonSchema["type"]): boolean {
  if (type === "array") return Array.isArray(value);
  if (type === "object") return typeof value === "object" && value !== null && !Array.isArray(value);
  return typeof value === type;
}

function validateArray(items: unknown[], schema: JsonSchema, where: string): string | undefined {
  if (schema.minItems !== undefined && items.length < schema.minItems) return `${where} must hold at least ${schema.minItems}`;
  const itemSchema = schema.items;
  if (!itemSchema) return undefined;
  for (const [index, item] of items.entries()) {
    const violation = validate(item, itemSchema, `${where}[${index}]`);
    if (violation) return violation;
  }
  return undefined;
}

function validateObject(object: Record<string, unknown>, schema: JsonSchema, where: string): string | undefined {
  const properties = schema.properties ?? {};
  const missing = (schema.required ?? []).find((key) => object[key] === undefined);
  if (missing) return `${where}: ${missing} is missing`;
  const unknownKey = Object.keys(object).find((key) => !Object.hasOwn(properties, key));
  if (unknownKey && schema.additionalProperties === false) return `${where}: ${unknownKey} is unknown`;
  for (const [key, propertySchema] of Object.entries(properties)) {
    if (object[key] === undefined) continue;
    const violation = validate(object[key], propertySchema, `${where === "arguments" ? "" : `${where}.`}${key}`);
    if (violation) return violation;
  }
  return undefined;
}

async function treeAnswer({ path }: { path?: string }, context: UserMemoryToolContext): Promise<string> {
  const topics = await topicTree(undefined, context);
  const isKnownPath = path === undefined || flattenTopics(topics).some((node) => node.path === path);
  // topicTree of the path rejects an unknown or bad path with the plugin's own cause.
  if (!isKnownPath) await topicTree(path, context);
  return treeText(topics, path);
}

async function readAnswer({ topics }: { topics: string[] }, context: UserMemoryToolContext): Promise<string> {
  const texts = await Promise.all(topics.map((path) => topicAnswer(path, context)));
  return texts.join("\n");
}

/** The topic in full, or its failed line. */
async function topicAnswer(path: string, context: UserMemoryToolContext): Promise<string> {
  try {
    return topicText(await readTopic(path, context));
  } catch (error) {
    if (isAnswerableError(error)) return failedLine(`memory_read ${path}`, error.code, error.message);
    throw error;
  }
}

async function rememberAnswer(
  { fact, why, topic }: { fact: string; why: string; topic?: string },
  context: UserMemoryToolContext,
): Promise<string> {
  const target = topic ?? INBOX;
  const [result] = await editTopics([{ op: "add", topic: target, text: fact, why }], context);
  const resultLine = writeResultLine({ op: "add", topic: target, result: result! });
  const isTopicShown = result!.ok && topic !== undefined;
  if (!isTopicShown) return resultLine;
  return `${resultLine}\n${topicText(await readTopic(target, context))}`;
}

async function editAnswer({ ops }: { ops: ToolOp[] }, context: UserMemoryToolContext): Promise<string> {
  const edits = ops.map(({ op, ...fields }) => ({ ...fields, op: op === "create_topic" ? "create" : op }) as TopicEdit);
  const results = await editTopics(edits, context);
  const lines = ops.map(({ op, topic, id, to }, index) => writeResultLine({ op, topic, id, to, result: results[index]! }));
  return lines.join("\n");
}
