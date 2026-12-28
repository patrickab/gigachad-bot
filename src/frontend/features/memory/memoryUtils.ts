// Pure helpers of the memory library over the user memory's topic tree and facts (shapes: lib/domain/memory.ts).
import type { TopicFact, TopicNode } from "@/lib/domain/memory"

/** Topics listed together: under the top-level topic `name`, or "" for those without subtopics. */
export interface TopicSection {
  name: string
  topics: TopicNode[]
}

/** The topic and all below it, each before its subtopics. */
function withSubtopics(node: TopicNode): TopicNode[] {
  return [node, ...node.children.flatMap(withSubtopics)]
}

/** The tree as sections: the single topics first, then every topic that has subtopics, with itself and all of them. */
export function topicSections(nodes: readonly TopicNode[]): TopicSection[] {
  const single = nodes.filter((node) => node.children.length === 0)
  return [
    ...(single.length > 0 ? [{ name: "", topics: single }] : []),
    ...nodes.filter((node) => node.children.length > 0).map((node) => ({ name: node.path, topics: withSubtopics(node) })),
  ]
}

/** The tree with only the topics whose path or descriptor holds `query`, and those above them. */
export function matchingTopics(nodes: readonly TopicNode[], query: string): TopicNode[] {
  const wanted = query.trim().toLowerCase()
  if (!wanted) return [...nodes]
  return nodes.flatMap((node) => {
    const children = matchingTopics(node.children, query)
    const isMatch = [node.path, topicTitle(node.path), node.descriptor].some((text) => text.toLowerCase().includes(wanted))
    return isMatch || children.length > 0 ? [{ ...node, children }] : []
  })
}

/** A topic's path as a title, below `parent` without it: "coding_preferences/web_ui" is "Coding preferences / Web ui". */
export function topicTitle(path: string, parent = ""): string {
  const shown = parent && path.startsWith(`${parent}/`) ? path.slice(parent.length + 1) : path
  return shown.split("/").map((part) => {
    const words = part.replaceAll("_", " ")
    return words.charAt(0).toUpperCase() + words.slice(1)
  }).join(" / ")
}

/** The tree with a new empty topic at `path`, under its parent when the tree holds it, else at the top level. */
export function withTopic(nodes: readonly TopicNode[], path: string, descriptor: string): TopicNode[] {
  const created: TopicNode = { path, descriptor, factCount: 0, pinned: false, children: [] }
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
