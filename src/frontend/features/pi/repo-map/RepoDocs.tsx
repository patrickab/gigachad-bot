// The wiki of a repository's `.docs`: the list of its pages for the sidebar, and one page for the middle.
// A link to another page opens it there, any other local link opens as a file beside the chat.
"use client"

import { useCallback, useEffect, useMemo } from "react"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { usePathTree } from "@/components/ui/file-tree/useFileTree"
import { LibraryNote, LibraryScroll } from "@/components/ui/Library"
import { frontThread } from "@/features/pi/frontThread"
import { usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useLoaded } from "@/hooks/useLoaded"
import { useQuietResource, useQuietResourceState, useResourceOnMount } from "@/hooks/useResource"
import { loadFileViewerText, rootTreeKey, rootTreeResource } from "@/lib/client"
import type { FileTreeNode } from "@/lib/domain/files"
import { baseName, dirName, isInside } from "@/lib/paths"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { errorMessage } from "@/lib/utils"
import { docsFolderOf, repositoryFolder, wikiPages, wikiTree, type WikiNode } from "./repoWiki"

/** The `.docs` folder of `repo` (a path or a repository name) without its entries; null while unknown, unmounted or without one. */
export function useRepoDocsFolder(repo: string): FileTreeNode | null {
  const repositories = usePiRepositories()
  const tree = useQuietResource(rootTreeResource(rootTreeKey()))
  const folder = repositoryFolder(repo, repositories)
  return tree === undefined || folder === null ? null : docsFolderOf(tree, folder)
}

function foldersAbove(page: string, docsFolder: string): string[] {
  const folders: string[] = []
  for (let folder = dirName(page); folder !== docsFolder && isInside(folder, docsFolder); folder = dirName(folder)) folders.push(folder)
  return folders
}

function treeItems(nodes: readonly WikiNode[], selectedPage: string | null, selectPage: (page: string) => void): FileTreeItem[] {
  return nodes.map(({ path, label, page, children }) => ({
    id: path,
    label,
    type: children.length > 0 ? "folder" : "element",
    isActive: page !== null && page === selectedPage,
    onSelect: page === null ? undefined : () => selectPage(page),
    children: children.length > 0 ? treeItems(children, selectedPage, selectPage) : undefined,
  }))
}

const docsListing = (docsFolder: string) => rootTreeResource(rootTreeKey({ whole: [docsFolder] }))

/** The pages of `docsFolder` in its listing `tree`; null until that is loaded. */
function useWikiNodes(tree: FileTreeNode[] | undefined, docsFolder: string): WikiNode[] | null {
  return useMemo(() => {
    const listed = tree && docsFolderOf(tree, dirName(docsFolder))
    return listed ? wikiTree(listed) : tree ? [] : null
  }, [tree, docsFolder])
}

/** `page` "" stands for the first page. */
export function RepoDocsList({ docsFolder, page, onOpen }: { docsFolder: string; page: string | null; onOpen: (page: string) => void }) {
  const { value: tree, error } = useResourceOnMount(docsListing(docsFolder))
  const nodes = useWikiNodes(tree, docsFolder)
  const controller = usePathTree(DEVICE_SETTINGS.wikiTree(docsFolder).key)
  const { set: setExpanded } = controller
  const selectedPage = page === "" ? wikiPages(nodes ?? [])[0] ?? null : page
  useEffect(() => {
    if (selectedPage) setExpanded(Object.fromEntries(foldersAbove(selectedPage, docsFolder).map((folder) => [folder, true])))
  }, [selectedPage, docsFolder, setExpanded])
  if (error !== null) return <ErrorText className="px-4">The pages could not be listed: {error}</ErrorText>
  if (nodes === null) return <LibraryNote>Loading…</LibraryNote>
  if (nodes.length === 0) return <LibraryNote>The .docs folder holds no page.</LibraryNote>
  return <LibraryScroll><FileTree items={treeItems(nodes, selectedPage, onOpen)} controller={controller} label=".docs" hidesLabel /></LibraryScroll>
}

/** `page` "" stands for the first page. The list beside it keeps the listing current. */
export function RepoDocPage({ docsFolder, page, onOpen }: { docsFolder: string; page: string; onOpen: (page: string) => void }) {
  const { value: tree, error: listingError } = useQuietResourceState(docsListing(docsFolder))
  const nodes = useWikiNodes(tree, docsFolder)
  const pages = useMemo(() => wikiPages(nodes ?? []), [nodes])
  const shownPage = page === "" ? pages[0] ?? null : page
  const directory = shownPage === null ? undefined : dirName(shownPage)
  const openLink = useCallback((path: string, line?: number) => pages.includes(path) ? onOpen(path) : frontThread.get()?.openFile(path, line), [pages, onOpen])
  const fileLinks = useMemo<FileLinks | undefined>(() => directory === undefined ? undefined : { base: directory, open: openLink }, [directory, openLink])
  const { value: text, error } = useLoaded(shownPage, loadFileViewerText)
  const isEmpty = shownPage === null && listingError === null && nodes !== null
  const isLoading = shownPage === null ? listingError === null && nodes === null : error === null && text === undefined
  return (
    <article aria-label={shownPage === null ? "No page" : baseName(shownPage)} className="min-h-0 flex-1 overflow-y-auto p-6 scrollbar-thin">
      <div className="mx-auto max-w-3xl">
        {error !== null && <ErrorText>The page could not be read: {errorMessage(error, "unknown error")}</ErrorText>}
        {shownPage === null && listingError !== null && <ErrorText>The pages could not be listed: {listingError}</ErrorText>}
        {isLoading && <p className="text-xs text-ink-faint">Loading…</p>}
        {isEmpty && <p className="text-xs text-ink-faint">The .docs folder holds no page.</p>}
        {text !== undefined && <LaTeXMarkdown content={text} fileLinks={fileLinks} imageDirectory={directory} />}
      </div>
    </article>
  )
}
