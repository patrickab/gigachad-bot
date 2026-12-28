// What an agent loads of a repository's map, read from the factory and folded into a directory tree with token subtotals.

import type { MapAgentView, MapViewPart, MapViewRole } from "agent-factory/answers"
import { callFactory } from "@/lib/client"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

export interface MapDirectoryNode {
  /** "" for the root. */
  path: string
  parts: MapViewPart[]
  children: MapDirectoryNode[]
  /** Of every part at or below it. */
  tokens: number
}

const ROOT_PATH = ""

/** What a launch of `role` loads of `repo`'s map; throws when the answer has a shape this frontend does not know. */
export async function readMapAgentView(repo: string, role: MapViewRole): Promise<MapAgentView> {
  const parsed = parseFactoryAnswer("map.agentView", await callFactory<unknown>("map.agentView", { repo, role }))
  if (!parsed.ok) throw new Error(parsed.problem)
  return parsed.answer
}

function parentPath(path: string): string {
  const lastSlash = path.lastIndexOf("/")
  return lastSlash < 0 ? ROOT_PATH : path.slice(0, lastSlash)
}

function withSubtotals(node: MapDirectoryNode): MapDirectoryNode {
  const children = node.children.map(withSubtotals)
  const ownTokens = node.parts.reduce((sum, part) => sum + part.tokens, 0)
  const tokens = children.reduce((sum, child) => sum + child.tokens, ownTokens)
  return { ...node, children, tokens }
}

/** The parts as a tree of their directories; a directory only a deeper part names gets its node too. */
export function mapDirectoryTree(parts: readonly MapViewPart[]): MapDirectoryNode {
  const root: MapDirectoryNode = { path: ROOT_PATH, parts: [], children: [], tokens: 0 }
  const nodeByPath = new Map([[ROOT_PATH, root]])
  const nodeOf = (path: string): MapDirectoryNode => {
    const known = nodeByPath.get(path)
    if (known) return known
    const node: MapDirectoryNode = { path, parts: [], children: [], tokens: 0 }
    nodeOf(parentPath(path)).children.push(node)
    nodeByPath.set(path, node)
    return node
  }
  for (const part of parts) nodeOf(part.path).parts.push(part)
  return withSubtotals(root)
}
