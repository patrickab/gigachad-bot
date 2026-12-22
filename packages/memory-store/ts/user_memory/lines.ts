/**
 * The one line format of every text the user_memory plugin answers agents (contract user-memory-text).
 * - Item line: `<indent>- <head> — <rest>`, the line of `renderTree` (ts/render/tree.ts), two spaces per level
 * - A text is lines joined by `\n`, without trailing newline and without blank line
 * - Pure, no I/O: `tools.ts` and `prompt.ts` format through it and nowhere else
 */
import { renderTree, type TreeNode } from "../render/tree.ts";
import type { EditResult, Topic, TopicNode, UserMemoryErrorCode } from "./topics.ts";

export const NO_TOPICS = "no topics";

const INDENT_UNIT = "  ";
const SEPARATOR = " — ";
const CONTINUATION_INDENT = "    ";
const LINE_BREAK = /\r?\n/;

/** One write as its result line names it: `op` is the tool's op name. */
export type WriteOutcome = { op: string; topic: string; id?: string; to?: string; result: EditResult };

/** Every topic of `nodes` and below, in tree order: each topic before its children. */
export function flattenTopics(nodes: readonly TopicNode[]): TopicNode[] {
  return nodes.flatMap((node) => [node, ...flattenTopics(node.children)]);
}

/** The rest of a topic's line: `<descriptor> (<factCount>)`, `, pinned` added inside the brackets. */
function topicRest(descriptor: string, factCount: number, pinned: boolean): string {
  return pinned ? `${descriptor} (${factCount}, pinned)` : `${descriptor} (${factCount})`;
}

function itemLine(level: number, head: string, rest: string): string {
  const indentation = INDENT_UNIT.repeat(level);
  return rest === "" ? `${indentation}- ${head}` : `${indentation}- ${head}${SEPARATOR}${rest}`;
}

/** The tree of the top-level `nodes`; with `under` narrowed to that topic, its ancestors and everything below it. */
export function treeText(nodes: readonly TopicNode[], under?: string): string {
  const treeNodes: TreeNode[] = flattenTopics(nodes).map((node) => ({
    path: node.path,
    descriptor: topicRest(node.descriptor, node.factCount, node.pinned),
  }));
  const rendered = renderTree(treeNodes, { under }).trimEnd();
  return rendered === "" ? NO_TOPICS : rendered;
}

/** The topic's line with its full path, then one line per fact: its id and text, further text lines indented. */
export function topicText(topic: Topic): string {
  const topicLine = itemLine(0, topic.path, topicRest(topic.descriptor, topic.facts.length, topic.pinned));
  const factLines = topic.facts.map((fact) => {
    const [firstLine = "", ...furtherLines] = fact.text.split(LINE_BREAK);
    return [itemLine(1, fact.id, firstLine), ...furtherLines.map((line) => `${CONTINUATION_INDENT}${line}`)];
  });
  return [topicLine, ...factLines.flat()].join("\n");
}

/** `ok <op> <topic>[ <id>][ to <to>][ <new id>]`, or `failed <op> <topic>[ <id>]: <code>: <message>`. */
export function writeResultLine({ op, topic, id, to, result }: WriteOutcome): string {
  const subject = [op, topic, id].filter(isPresent).join(" ");
  if (!result.ok) return `failed ${subject}: ${result.code}: ${oneLine(result.message)}`;
  const target = to === undefined ? undefined : `to ${to}`;
  return ["ok", subject, target, result.id].filter(isPresent).join(" ");
}

/** A failure of a whole call, or of one part of it: `failed <subject>: <code>: <message>`. */
export function failedLine(subject: string, code: UserMemoryErrorCode, message: string): string {
  return `failed ${subject}: ${code}: ${oneLine(message)}`;
}

/** Whether `text` holds a failure line. */
export function hasFailedLine(text: string): boolean {
  return text.split("\n").some((line) => line.startsWith("failed "));
}

function isPresent(part: string | undefined): part is string {
  return part !== undefined && part !== "";
}

/** A failure stays one line even when a message breaks. */
function oneLine(message: string): string {
  return message.split(LINE_BREAK).map((line) => line.trim()).filter(isPresent).join(" ");
}
