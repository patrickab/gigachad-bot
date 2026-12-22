/**
 * Markdown pages of user memory (contract user-memory-plugin, section Markdown pages): one page per topic, for a
 * person to read, rendered on call and synced into a folder; no write renders them.
 *
 * - Built from `topicTree` and `readTopic` of topics.ts only; written through `syncPages` of ts/render/sync.ts
 * - Page key: `<topic path>.md`; a topic's subtopics are linked relative to its page, so the folder can move whole
 * - Same store, same bytes: a page holds nothing that changes between two renders of an unchanged store
 * - Fact texts appear verbatim, so a multi-line text keeps its lines in the markdown source
 */
import { syncPages, type SyncResult } from "../render/sync.ts";
import { renderTree, type TreeNode } from "../render/tree.ts";
import { readTopic, topicTree, type Topic, type TopicFact, type TopicNode, type UserMemoryOptions } from "./topics.ts";

const PAGE_SUFFIX = ".md";

/** One page per topic: the topic `path` and every topic below it, the whole tree without `path`. Key: `<topic path>.md`, value: the page's markdown. */
export async function renderTopicPages(path: string | undefined, options: UserMemoryOptions): Promise<Map<string, string>> {
  const topNodes = path === undefined ? await topicTree(undefined, options) : [await subtreeNode(path, options)];
  const topicNodes = flatten(topNodes);
  const pages = await Promise.all(topicNodes.map(async (node) => renderPage(await readTopic(node.path, options), node.children)));
  return new Map(topicNodes.map((node, index) => [pageKey(node.path), pages[index] as string]));
}

/** Makes the folder `dir` (absolute) hold exactly the pages of the whole tree, through the library's `syncPages`. */
export async function syncTopicPages(dir: string, options: UserMemoryOptions): Promise<SyncResult> {
  return syncPages(dir, await renderTopicPages(undefined, options));
}

/** The topic `path` as a tree node with its subtree; rejects an unknown or bad path as `readTopic` does. */
async function subtreeNode(path: string, options: UserMemoryOptions): Promise<TopicNode> {
  const topic = await readTopic(path, options);
  const children = await topicTree(topic.path, options);
  return { path: topic.path, descriptor: topic.descriptor, factCount: topic.facts.length, pinned: topic.pinned, children };
}

/** `nodes` and every node below them, parents before their children. */
function flatten(nodes: readonly TopicNode[]): TopicNode[] {
  return nodes.flatMap((node) => [node, ...flatten(node.children)]);
}

function pageKey(topicPath: string): string {
  return `${topicPath}${PAGE_SUFFIX}`;
}

function renderPage(topic: Topic, children: readonly TopicNode[]): string {
  const header = [`# ${topic.path}`, topic.descriptor, ...(topic.pinned ? ["Pinned."] : [])];
  const factSections = topic.facts.length === 0 ? [] : ["## Facts", ...topic.facts.map(renderFact)];
  const subtopicSections = children.length === 0 ? [] : ["## Subtopics", renderSubtopics(topic.path, children).trimEnd()];
  return `${[...header, ...factSections, ...subtopicSections].join("\n\n")}\n`;
}

function renderFact(fact: TopicFact): string {
  const reason = fact.why === "" ? "" : `, why: ${fact.why}`;
  return [`### ${fact.id}`, fact.text, `Changed by ${fact.by} at ${fact.at}${reason}`].join("\n\n");
}

/** Every topic below `topicPath` as a nested list, each linked to its page relative to the page of `topicPath`. */
function renderSubtopics(topicPath: string, children: readonly TopicNode[]): string {
  const prefixLength = topicPath.length + 1;
  const pageFolderName = topicPath.slice(topicPath.lastIndexOf("/") + 1);
  const treeNodes: TreeNode[] = flatten(children).map((node) => {
    const relativePath = node.path.slice(prefixLength);
    const name = relativePath.slice(relativePath.lastIndexOf("/") + 1);
    const link = `${pageFolderName}/${pageKey(relativePath)}`;
    return { path: relativePath, label: `[${name}](${link})`, descriptor: node.descriptor };
  });
  return renderTree(treeNodes);
}
