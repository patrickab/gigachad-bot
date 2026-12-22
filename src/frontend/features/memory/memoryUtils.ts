// Pure helpers of the Memory window over the user memory's topic tree and facts (shapes: lib/domain/memory.ts).
import type { TopicFact, TopicNode } from "@/lib/domain/memory"

/** A topic of the tree as one row of the overview: `depth` 0 for a top-level topic. */
export interface TopicRow {
  node: TopicNode
  depth: number
}

/** The tree as rows, each topic followed by its subtopics. */
export function topicRows(nodes: readonly TopicNode[], depth = 0): TopicRow[] {
  return nodes.flatMap((node) => [{ node, depth }, ...topicRows(node.children, depth + 1)])
}

/** A topic's last path segment: its name under its parent. */
export function topicName(path: string): string {
  return path.split("/").at(-1) ?? path
}

/** The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level. */
export function withTopic(nodes: readonly TopicNode[], path: string, descriptor: string): TopicNode[] {
  const created: TopicNode = { path, descriptor, factCount: 0, children: [] }
  const parentPath = path.split("/").slice(0, -1).join("/")
  let isPlaced = false
  const place = (level: readonly TopicNode[]): TopicNode[] => level.map((node) => {
    if (node.path === parentPath) {
      isPlaced = true
      return { ...node, children: [...node.children, created] }
    }
    return { ...node, children: place(node.children) }
  })
  const placed = parentPath ? place(nodes) : [...nodes]
  return isPlaced ? placed : [...nodes, created]
}

/** Facts newest change first; ties keep their order. */
export function newestFirst(facts: readonly TopicFact[]): TopicFact[] {
  return [...facts].sort((a, b) => b.at.localeCompare(a.at))
}

/** "1 fact", "3 facts". */
export function factCountLabel(count: number): string {
  return count === 1 ? "1 fact" : `${count} facts`
}
