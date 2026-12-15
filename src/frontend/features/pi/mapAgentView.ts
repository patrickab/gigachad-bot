// What an agent loads of a repository's map (`map.agentView`), read for the Factory sidebar's Docs tab (./FactoryDocs.tsx)
// and folded into a directory tree with token subtotals.
// - The answer is checked by the one factory answer parser (lib/domain/factoryAnswers.ts): a shape it does not know throws
// - A part's `path` is its directory, "" the root: the always-loaded parts and the root's own view sit at the root
// - A directory missing from the answer but named by a deeper part still gets its node, so no part is ever dropped

import type { MapAgentView, MapViewPart, MapViewRole } from "agent-factory/answers"
import { callFactory } from "@/lib/backend/api"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"

/** One directory of the map: its own parts, its subdirectories, and `tokens`, the sum of every part at or below it. */
export interface MapDirectoryNode {
  path: string
  parts: MapViewPart[]
  children: MapDirectoryNode[]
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

/** The parts as a tree of their directories, in the answer's order; the root's `tokens` is the sum of all parts. */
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
