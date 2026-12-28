/** The texts the user memory answers agents: topic trees, topics with their facts, and one result line per write. */
import { renderTree, type TreeNode } from "../plugin-kit.ts";
import type { EditResult, Topic, TopicNode, UserMemoryErrorCode } from "./topics.ts";

export const NO_TOPICS = "no topics";

const INDENT_UNIT = "  ";
const SEPARATOR = " — ";
const CONTINUATION_INDENT = "    ";
const LINE_BREAK = /\r?\n/;

/** `op`: the tool's name of the op. */
export type WriteOutcome = { op: string; topic: string; id?: string; to?: string; result: EditResult };

/** The topics of `nodes` and all below, each before its children. */
export function flattenTopics(nodes: readonly TopicNode[]): TopicNode[] {
  return nodes.flatMap((node) => [node, ...flattenTopics(node.children)]);
}

function topicRest(descriptor: string, factCount: number, pinned: boolean): string {
  return pinned ? `${descriptor} (${factCount}, pinned)` : `${descriptor} (${factCount})`;
}

function itemLine(level: number, head: string, rest: string): string {
  const indentation = INDENT_UNIT.repeat(level);
  return rest === "" ? `${indentation}- ${head}` : `${indentation}- ${head}${SEPARATOR}${rest}`;
}

/** The tree of `nodes`; with `under` only that topic, its ancestors and everything below it. */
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

/** `failed <subject>: <code>: <message>`. */
export function failedLine(subject: string, code: UserMemoryErrorCode, message: string): string {
  return `failed ${subject}: ${code}: ${oneLine(message)}`;
}

function isPresent(part: string | undefined): part is string {
  return part !== undefined && part !== "";
}

function oneLine(message: string): string {
  return message.split(LINE_BREAK).map((line) => line.trim()).filter(isPresent).join(" ");
}
