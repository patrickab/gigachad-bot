// The `.md` pages of a mounted repository's `.docs` folder, as the rows of the wiki view.

import type { PiRepository } from "@/lib/client"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"

const DOCS_FOLDER_NAME = ".docs"
const FIRST_PAGE_NAME = "module-map.md"
const PAGE_EXTENSION = ".md"

export interface WikiNode {
  /** The page's path, or the folder's. */
  path: string
  label: string
  /** Absolute path of the page this row shows, null for a folder without one. */
  page: string | null
  children: WikiNode[]
}

/** `repo` is a path or a repository name. */
export function repositoryFolder(repo: string, repositories: readonly PiRepository[]): string | null {
  if (repo.startsWith("/")) return repo
  return repositories.find((repository) => repository.name === repo)?.path ?? null
}

/** Null when the repository at `folder` is not mounted or has no `.docs`. */
export function docsFolderOf(tree: readonly FileTreeNode[], folder: string): FileTreeNode | null {
  const root = tree.find((node) => mountOf(node) === folder || node.path === folder)
  return root?.children?.find((child) => child.type === "folder" && child.name === DOCS_FOLDER_NAME) ?? null
}

const isPage = (node: FileTreeNode): boolean => node.type === "file" && node.name.endsWith(PAGE_EXTENSION)
const pageStem = (name: string): string => name.slice(0, -PAGE_EXTENSION.length)
const byLabel = (first: WikiNode, second: WikiNode): number => first.label.localeCompare(second.label)
const isFirstPage = (node: WikiNode): boolean => node.page !== null && node.page.endsWith(`/${DOCS_FOLDER_NAME}/${FIRST_PAGE_NAME}`)

/**
 * Pages before folders, each by label, `module-map.md` first. A page `X.md` beside a folder `X/` is that folder's own page;
 * folders without a page are dropped.
 */
export function wikiTree(folder: FileTreeNode): WikiNode[] {
  const children = folder.children ?? []
  const pages = children.filter(isPage)
  const subfolders = children.filter((child) => child.type === "folder")
  const ownPageOf = (subfolder: FileTreeNode) => pages.find((page) => pageStem(page.name) === subfolder.name)
  const ownPages = new Set(subfolders.flatMap((subfolder) => ownPageOf(subfolder) ?? []))

  const folderNodes = subfolders.flatMap((subfolder): WikiNode[] => {
    const nested = wikiTree(subfolder)
    const ownPage = ownPageOf(subfolder)
    if (nested.length === 0 && ownPage === undefined) return []
    return [{ path: subfolder.path, label: subfolder.name, page: ownPage?.path ?? null, children: nested }]
  })
  const pageNodes = pages
    .filter((page) => !ownPages.has(page))
    .map((page): WikiNode => ({ path: page.path, label: pageStem(page.name), page: page.path, children: [] }))
  const sortedPages = pageNodes.sort(byLabel).sort((first, second) => Number(isFirstPage(second)) - Number(isFirstPage(first)))
  return [...sortedPages, ...folderNodes.sort(byLabel)]
}

export function wikiPages(nodes: readonly WikiNode[]): string[] {
  return nodes.flatMap((node) => [...(node.page === null ? [] : [node.page]), ...wikiPages(node.children)])
}
