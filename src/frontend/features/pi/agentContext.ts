import { useCallback, useState } from "react"
import { callFactory, fileRootTree, loadFileViewerText } from "@/lib/backend/api"
import type { FactoryAgentContext, FactoryContexts } from "@/lib/domain/factory"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"

/**
 * What the context panel shows: an agent's recorded first contexts (`contexts.get`) or a repo's `.docs`.
 *
 * - The docs context is built client-side from the mounted file tree: `contexts.get` takes no repo
 */

/** `handle` is `<type>:<id>`; `repo` the absolute path of the repo's primary checkout. */
export type ContextTarget = { kind: "agent"; handle: string } | { kind: "docs"; repo: string }

export type OpenContext = (target: ContextTarget) => void

/** The core's characters per token (context-launcher.ts). */
const CHARS_PER_TOKEN = 4

export function estimateTokens(text: string): number {
  return Math.ceil(text.length / CHARS_PER_TOKEN)
}

function markdownFilesUnder(node: FileTreeNode): string[] {
  if (node.type === "file") return node.path.endsWith(".md") ? [node.path] : []
  return (node.children ?? []).flatMap(markdownFilesUnder)
}

function repoRoot(tree: FileTreeNode[], repo: string): FileTreeNode {
  const root = tree.find((node) => mountOf(node) === repo || node.path === repo)
  if (!root) throw new Error(`${repo} is not a mounted folder`)
  return root
}

/** Absolute paths of every `.md` file under `<repo>/.docs/`, in tree order; throws when `repo` is not mounted. */
export function docsFiles(tree: FileTreeNode[], repo: string): string[] {
  const root = repoRoot(tree, repo)
  const docsFolder = root.children?.find((child) => child.type === "folder" && child.name === ".docs")
  return docsFolder ? markdownFilesUnder(docsFolder) : []
}

/** The docs as one launch of stable parts, named by their path relative to the repo. */
async function loadDocsContext(repo: string): Promise<FactoryAgentContext> {
  const { tree } = await fileRootTree()
  const paths = docsFiles(tree, repo)
  const root = repoRoot(tree, repo)
  const texts = await Promise.all(paths.map(loadFileViewerText))
  const parts = paths.map((path, index) => {
    const text = texts[index]
    const name = path.slice(root.path.length + 1)
    return { name, source: path, stable: true, chars: text.length, tokens: estimateTokens(text), text }
  })
  return { role: "docs", at: new Date().toISOString(), cacheShare: null, parts }
}

export async function loadContexts(target: ContextTarget): Promise<FactoryAgentContext[]> {
  if (target.kind === "docs") return [await loadDocsContext(target.repo)]
  const answer = await callFactory<FactoryContexts>("contexts.get", { agent: target.handle })
  return answer.contexts
}

/** The panel's target; each `open`, also of the same target, bumps `request` so the panel reveals and reloads. */
export function useContextPanel(): { target: ContextTarget | null; request: number; open: OpenContext; close: () => void } {
  const [target, setTarget] = useState<ContextTarget | null>(null)
  const [request, setRequest] = useState(0)
  const open = useCallback<OpenContext>((next) => {
    setTarget(next)
    setRequest((count) => count + 1)
  }, [])
  const close = useCallback(() => setTarget(null), [])
  return { target, request, open, close }
}
