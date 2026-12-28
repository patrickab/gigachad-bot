// The wiki view of a repository's `.docs` (./repoWiki): opened from the repo label in a Pi composer (./PiTopBar), shown in the
// tab's file panel where documents open, as the page tree beside the selected page rendered as markdown.
// - The first page is `module-map.md` (else the first page); a relative link to another page opens it here, any other local
//   link opens as a file in the panel, which replaces the wiki there
// - `useRepoDocsFolder` reads the shared mount tree quietly: until it loads, or for a repo that is not mounted, there is no wiki
"use client"

import { useCallback, useMemo, useState } from "react"
import { LaTeXMarkdown, type FileLinks } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { usePathTree } from "@/components/ui/file-tree/useFileTree"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { FilePanel, useOpenFile } from "@/features/editor/FilePanel"
import { usePiRepositories } from "@/features/threads/sessionCheckouts"
import { useLoaded } from "@/hooks/useLoaded"
import { useQuietResource, useResourceOnMount } from "@/hooks/useResource"
import { loadFileViewerText, rootTreeKey, rootTreeResource } from "@/lib/client"
import type { FileTreeNode } from "@/lib/domain/files"
import { baseName, dirName, isInside } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { docsFolderOf, repositoryFolder, wikiPages, wikiTree, type WikiNode } from "./repoWiki"

/** The `.docs` folder of `repo` (a path or a repository name) without its entries, null while unknown or when it has none. */
export function useRepoDocsFolder(repo: string): FileTreeNode | null {
  const repositories = usePiRepositories()
  const tree = useQuietResource(rootTreeResource(rootTreeKey()))
  const folder = repositoryFolder(repo, repositories)
  return tree === undefined || folder === null ? null : docsFolderOf(tree, folder)
}

/** The folders between `docsFolder` and `page`, which must show open for the page's row to show. */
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

/** The wiki of `docsFolder` in the tab's file panel; its pages are listed once it opens. */
export function RepoWikiPanel({ docsFolder, onClose }: { docsFolder: FileTreeNode; onClose: () => void }) {
  const { value: tree, error } = useResourceOnMount(rootTreeResource(rootTreeKey({ whole: [docsFolder.path] })))
  const repository = dirName(docsFolder.path)
  const listed = tree && docsFolderOf(tree, repository)
  return (
    <FilePanel label={`${baseName(repository)} docs`} onClose={onClose}>
      {listed ? <WikiPages docsFolder={listed} /> : <div className="p-4 text-xs text-ink-faint">
        {error ? <ErrorText>The pages could not be listed: {error}</ErrorText> : tree ? "The .docs folder holds no page." : "Loading…"}
      </div>}
    </FilePanel>
  )
}

/** `docsFolder`'s page tree beside the selected page. */
function WikiPages({ docsFolder }: { docsFolder: FileTreeNode }) {
  const nodes = useMemo(() => wikiTree(docsFolder), [docsFolder])
  const pages = useMemo(() => new Set(wikiPages(nodes)), [nodes])
  const [selectedPage, setSelectedPage] = useState<string | null>(() => wikiPages(nodes)[0] ?? null)
  const controller = usePathTree(DEVICE_SETTINGS.wikiTree(docsFolder.path).key)
  const openFile = useOpenFile()
  const { set: setExpanded } = controller

  const selectPage = useCallback((page: string) => {
    setSelectedPage(page)
    setExpanded(Object.fromEntries(foldersAbove(page, docsFolder.path).map((folder) => [folder, true])))
  }, [docsFolder.path, setExpanded])
  const pageDirectory = selectedPage === null ? undefined : dirName(selectedPage)
  const fileLinks = useMemo<FileLinks | undefined>(() => pageDirectory === undefined ? undefined : {
    base: pageDirectory,
    open: (path, line) => (pages.has(path) ? selectPage(path) : openFile(path, line)),
  }, [pageDirectory, pages, selectPage, openFile])
  const { value: text, error } = useLoaded(selectedPage, loadFileViewerText)

  return (
    <div className="flex min-h-0 flex-1">
      <nav aria-label="Pages" className="w-56 shrink-0 overflow-y-auto border-r border-divider/30 py-2">
        <FileTree items={treeItems(nodes, selectedPage, selectPage)} controller={controller} label=".docs" />
      </nav>
      <article aria-label={selectedPage === null ? "No page" : baseName(selectedPage)} className="min-w-0 flex-1 overflow-y-auto p-4">
        {selectedPage === null && <p className="text-xs text-ink-faint">The .docs folder holds no page.</p>}
        {error !== null && <ErrorText>The page could not be read: {errorMessage(error, "unknown error")}</ErrorText>}
        {selectedPage !== null && error === null && text === undefined && <p className="text-xs text-ink-faint">Loading…</p>}
        {text !== undefined && <LaTeXMarkdown content={text} fileLinks={fileLinks} imageDirectory={pageDirectory} />}
      </article>
    </div>
  )
}
