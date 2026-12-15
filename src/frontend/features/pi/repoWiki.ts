// The human pages of a repository's `.docs` folder for the wiki view (./RepoWiki.tsx), read from the mounted file tree.
// - A repository has a wiki only when it is mounted and holds a `.docs` folder; a Pi view's repo may be a checkout name
// - Pages are the `.md` files: `module-map.md` first, then the others and the folders (`map/`, `adr/`), each by name
// - A page `X.md` beside a folder `X/` (the rendered map's directory pages) becomes that folder's own page
// - Folders without any page below them are dropped

import type { PiRepository } from "@/lib/backend/api"
import { mountOf, type FileTreeNode } from "@/lib/domain/files"

const DOCS_FOLDER_NAME = ".docs"
const FIRST_PAGE_NAME = "module-map.md"
const PAGE_EXTENSION = ".md"

/** A row of the wiki: a page, or a folder with its own page when it has one. */
export interface WikiNode {
  /** The page's path, or the folder's. */
  path: string
  label: string
  /** Absolute path of the page this row shows, null for a folder without one. */
  page: string | null
  children: WikiNode[]
}

/** The absolute folder of `repo`, a path or a repository name; null when it is neither. */
export function repositoryFolder(repo: string, repositories: readonly PiRepository[]): string | null {
  if (repo.startsWith("/")) return repo
  return repositories.find((repository) => repository.name === repo)?.path ?? null
}

/** The `.docs` folder of the mounted repository at `folder`, null when it is not mounted or has none. */
export function docsFolderOf(tree: readonly FileTreeNode[], folder: string): FileTreeNode | null {
  const root = tree.find((node) => mountOf(node) === folder || node.path === folder)
  return root?.children?.find((child) => child.type === "folder" && child.name === DOCS_FOLDER_NAME) ?? null
}

const isPage = (node: FileTreeNode): boolean => node.type === "file" && node.name.endsWith(PAGE_EXTENSION)
const pageStem = (name: string): string => name.slice(0, -PAGE_EXTENSION.length)
const byLabel = (first: WikiNode, second: WikiNode): number => first.label.localeCompare(second.label)
const isFirstPage = (node: WikiNode): boolean => node.page !== null && node.page.endsWith(`/${DOCS_FOLDER_NAME}/${FIRST_PAGE_NAME}`)

/** The wiki rows of `folder`'s children: its pages, then its folders, each sorted by label. */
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

/** Every page of the rows, depth first. */
export function wikiPages(nodes: readonly WikiNode[]): string[] {
  return nodes.flatMap((node) => [...(node.page === null ? [] : [node.page]), ...wikiPages(node.children)])
}
