/** The four memory tools of an agent: their definitions for an MCP server and the function that runs a call. */
import { editTopics } from "./edit.ts";
import { failedLine, topicText, treeText, writeResultLine } from "./lines.ts";
import { INBOX, UserMemoryError, checkTopicExists, readTopic, topicTree, type TopicEdit, type UserMemoryOptions } from "./topics.ts";

export type UserMemoryToolName = "memory_tree" | "memory_read" | "memory_remember" | "memory_edit";
export type UserMemoryToolContext = UserMemoryOptions & { actor: string };

/** The JSON Schema keywords `validate` checks; a tool's input uses no others. */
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

/** `isError`: the call or a part of it failed. */
type ToolAnswer = { text: string; isError: boolean };
type ToolHandler = (args: never, context: UserMemoryToolContext) => Promise<ToolAnswer>;

const HANDLERS: Record<UserMemoryToolName, ToolHandler> = {
  memory_tree: treeAnswer,
  memory_read: readAnswer,
  memory_remember: rememberAnswer,
  memory_edit: editAnswer,
};

/**
 * Runs tool `name` with the model's `args`; edits record `context.actor` as who made them.
 * A bad call, an unknown topic, a conflict or a busy memory is an answer with `isError`; a corrupt memory rejects.
 */
export async function callUserMemoryTool(name: UserMemoryToolName, args: unknown, context: UserMemoryToolContext): Promise<ToolAnswer> {
  const tool = USER_MEMORY_TOOLS.find((definition) => definition.name === name);
  if (!tool) {
    const toolNames = USER_MEMORY_TOOLS.map((definition) => definition.name).join(", ");
    return failedAnswer(String(name), new UserMemoryError("invalid", `unknown tool; use one of ${toolNames}`));
  }
  const violation = validate(args, tool.inputSchema, "arguments");
  if (violation) return failedAnswer(name, new UserMemoryError("invalid", `${violation}; call it again with arguments its schema allows`));
  try {
    return await HANDLERS[name](args as never, context);
  } catch (error) {
    if (isAnswerableError(error)) return failedAnswer(name, error);
    throw error;
  }
}

function failedAnswer(subject: string, error: UserMemoryError): ToolAnswer {
  return { text: failedLine(subject, error.code, error.message), isError: true };
}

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

async function treeAnswer({ path }: { path?: string }, context: UserMemoryToolContext): Promise<ToolAnswer> {
  const topics = await topicTree(undefined, context);
  if (path !== undefined) await checkTopicExists(path, context);
  return { text: treeText(topics, path), isError: false };
}

async function readAnswer({ topics }: { topics: string[] }, context: UserMemoryToolContext): Promise<ToolAnswer> {
  const answers = await Promise.all(topics.map((path) => topicAnswer(path, context)));
  return { text: answers.map((answer) => answer.text).join("\n"), isError: answers.some((answer) => answer.isError) };
}

async function topicAnswer(path: string, context: UserMemoryToolContext): Promise<ToolAnswer> {
  try {
    return { text: topicText(await readTopic(path, context)), isError: false };
  } catch (error) {
    if (isAnswerableError(error)) return failedAnswer(`memory_read ${path}`, error);
    throw error;
  }
}

async function rememberAnswer(
  { fact, why, topic }: { fact: string; why: string; topic?: string },
  context: UserMemoryToolContext,
): Promise<ToolAnswer> {
  const target = topic ?? INBOX;
  const [result] = await editTopics([{ op: "add", topic: target, text: fact, why }], context);
  const resultLine = writeResultLine({ op: "add", topic: target, result: result! });
  const isTopicShown = result!.ok && topic !== undefined;
  if (!isTopicShown) return { text: resultLine, isError: !result!.ok };
  return { text: `${resultLine}\n${topicText(await readTopic(target, context))}`, isError: false };
}

async function editAnswer({ ops }: { ops: ToolOp[] }, context: UserMemoryToolContext): Promise<ToolAnswer> {
  const edits = ops.map(({ op, ...fields }) => ({ ...fields, op: op === "create_topic" ? "create" : op }) as TopicEdit);
  const results = await editTopics(edits, context);
  const lines = ops.map(({ op, topic, id, to }, index) => writeResultLine({ op, topic, id, to, result: results[index]! }));
  return { text: lines.join("\n"), isError: results.some((result) => !result.ok) };
}
