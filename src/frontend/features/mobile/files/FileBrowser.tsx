// The phone's files channel (`/m/files`): the mounted folders and the projects, one folder's entries, or one project's documents.
// - Each folder is its own address, so the phone's back gesture walks up the way the user came down
// - A folder's listing also holds the entries of the folders in it: tapping one shows them at once, while its own is read
// - A folder outside the mounted tree (an agent's worktree) is asked for as a worktree of its clone; one the tree cannot show says so
// - The host searches every file of the mounts, inside a folder only its own; focusing the field already has it list them
// - In the performance records it is the surface `files`; a tap on a file starts `open_file`, a query `search_files`
"use client"

import { useCallback, useEffect, useState, useSyncExternalStore, type ReactNode } from "react"
import Link from "next/link"
import { Bot, ChevronRight, File, FileText, Folder, Image as ImageIcon, Search, Shapes, Sigma, type LucideIcon } from "lucide-react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useResourceOnMount } from "@/hooks/useResource"
import { onResourcesReset, projectDocumentsResource, projectsResource, rootTreeKey, rootTreeResource, searchRootFiles } from "@/lib/client"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import { isFolderNode, type FileTreeNode, type RootFile } from "@/lib/domain/files"
import type { ProjectListItem } from "@/lib/domain/projects"
import { opensInWorkbench, workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, dirName, isDiskPath, isInside, kindOf, PATH_COLLATOR, relativeIn, shortPath } from "@/lib/paths"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { isCanvasPath } from "../canvas/CanvasList"
import { MobileScreen } from "../MobileScreen"
import { canvasHref, diskFileHref, documentHref, fileHref, FILES_HREF, folderHref, newSessionHref, projectHref } from "../routes"
import { EmptyNote, ICON_BUTTON, LinkRow, SectionHeading, useShownSurface } from "../ui"

function iconOf(path: string): LucideIcon {
  if (isCanvasPath(path) || isArchitecturePath(path)) return Shapes
  if (workbenchKindOf(path) === "latex") return Sigma
  const kind = kindOf(path)
  if (kind === "image") return ImageIcon
  return kind === "text" ? File : FileText
}

/** Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything else in the file view. `openedFrom` is the href of the screen that lists it. */
export function openFileHref(path: string, openedFrom: string): string {
  if (isCanvasPath(path)) return canvasHref(path)
  if (isArchitecturePath(path)) return fileHref("architecture", path, openedFrom)
  return opensInWorkbench(path) ? documentHref(path) : diskFileHref(path)
}

/** The node at `path` below `nodes`. */
export function findNode(nodes: readonly FileTreeNode[], path: string): FileTreeNode | undefined {
  for (const node of nodes) {
    if (node.path === path) return node
    if (node.children && isInside(path, node.path)) return findNode(node.children, path)
  }
  return undefined
}

function byFolderThenName(left: FileTreeNode, right: FileTreeNode): number {
  return Number(isFolderNode(right)) - Number(isFolderNode(left)) || PATH_COLLATOR.compare(left.name, right.name)
}

/** A row that opens a file. */
function FileRow({ path, openedFrom, label, detail, trailing }: { path: string; openedFrom: string; label: string; detail?: string; trailing?: ReactNode }) {
  return <LinkRow href={openFileHref(path, openedFrom)} onClick={() => startInteraction("open_file", { key: path })} icon={iconOf(path)} label={label} detail={detail} trailing={trailing} />
}

function FileSearch({ folder, children }: { folder: string | null; children: ReactNode }) {
  const [query, setQuery] = useState("")
  const needle = query.trim()
  const search = useCallback((text: string, signal: AbortSignal) => searchRootFiles(text, folder, signal), [folder])
  const { hits, error } = useDebouncedSearch(needle, search)
  // The hits of the query before stay until those of this one are in
  const [shown, setShown] = useState<RootFile[] | null>(null)
  const next = needle ? hits ?? shown : null
  if (next !== shown) setShown(next)
  useEffect(() => {
    if (error) cancelInteraction("search_files")
    else if (hits) interactionPainted("search_files", "results", { count: hits.length })
  }, [hits, error])
  const changeQuery = (text: string) => {
    const nextNeedle = text.trim()
    if (!nextNeedle) cancelInteraction("search_files")
    else if (nextNeedle !== needle) startInteraction("search_files")
    setQuery(text)
  }
  return <>
    <label className="sticky top-0 z-10 mx-3 my-1 flex items-center gap-2 rounded-full border border-divider bg-surface px-4">
      <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
      <input type="search" aria-label="Search files" placeholder="Search files" value={query} onChange={(event) => changeQuery(event.target.value)}
        onFocus={() => { searchRootFiles("", null).catch(() => undefined) }}
        spellCheck={false} autoCapitalize="off" className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none [&::-webkit-search-cancel-button]:hidden placeholder:text-ink-faint" />
    </label>
    {!needle ? children : <>
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {!shown && <LoadingPlaceholder />}
      {shown?.map((file) => <FileRow key={file.path} path={file.path} openedFrom={folder ? folderHref(folder) : FILES_HREF} label={file.name} detail={shortPath(dirName(file.path))} />)}
      {hits?.length === 0 && !error && <EmptyNote>No matches</EmptyNote>}
    </>}
  </>
}

/** The listing of the screen before, on whatever folder. */
const lastListing = createStore<readonly FileTreeNode[] | undefined>(undefined)
onResourcesReset(() => lastListing.set(undefined))

/** The mounts' tree with the entries of `folder` and of the folders in it. */
function useListing(folder?: string) {
  const { value, error } = useResourceOnMount(rootTreeResource(rootTreeKey({ expanded: folder ? [folder] : [] })))
  useEffect(() => {
    if (value) lastListing.set(value)
  }, [value])
  return { value, error }
}

export function FilesHome() {
  const { value: roots, error } = useListing()
  const { value: projects } = useResourceOnMount(projectsResource)
  const listed = (projects ?? []).filter((project) => !project.archived)
  useShownSurface("files", { count: roots && roots.length + listed.length, isReady: !!roots })
  return (
    <MobileScreen title="Files">
      <FileSearch folder={null}>
        <ErrorText className="px-4 py-2">{error}</ErrorText>
        {!roots && !error && <LoadingPlaceholder />}
        {roots && roots.length > 0 && <SectionHeading>Folders</SectionHeading>}
        {roots?.map((root) => <LinkRow key={root.path} href={folderHref(root.path)} icon={Folder} label={root.name} detail={shortPath(dirName(root.path))} />)}
        {listed.length > 0 && <SectionHeading>Projects</SectionHeading>}
        {listed.map((project) => <LinkRow key={project.slug} href={projectHref(project.slug)} icon={Shapes} label={project.name} detail={project.folder ? shortPath(project.folder) : undefined} />)}
        {roots?.length === 0 && listed.length === 0 && <EmptyNote>No folders or projects yet</EmptyNote>}
      </FileSearch>
    </MobileScreen>
  )
}

function Breadcrumb({ root, path }: { root: FileTreeNode; path: string }) {
  const steps = relativeIn(root.path, path).split("/")
  return (
    <nav aria-label="Path" className="flex items-center overflow-x-auto px-3 text-xs text-ink-subtle [scrollbar-width:none]">
      <Link href={folderHref(root.path)} className="flex min-h-11 shrink-0 items-center px-1">{root.name}</Link>
      {steps.map((step, index) => (
        <span key={index} className="flex shrink-0 items-center">
          <ChevronRight className="h-3 w-3 text-ink-faint" aria-hidden="true" />
          <Link href={folderHref(`${root.path}/${steps.slice(0, index + 1).join("/")}`)} className="flex min-h-11 items-center px-1">{step}</Link>
        </span>
      ))}
    </nav>
  )
}

export function FolderScreen({ path }: { path: string }) {
  const { value: mounted, error } = useListing(path)
  const previous = useSyncExternalStore(lastListing.subscribe, lastListing.get, lastListing.get)
  const isMounted = mounted === undefined || findNode(mounted, path) !== undefined
  const known = mounted ?? (previous && findNode(previous, path)?.children ? previous : undefined)
  return isMounted
    ? <FolderEntries path={path} roots={known} error={error} />
    : <WorktreeFolder path={path} />
}

/** A folder the mounts do not hold: shown when it lies in a worktree of one. */
function WorktreeFolder({ path }: { path: string }) {
  const { value, error } = useResourceOnMount(rootTreeResource(rootTreeKey({ worktrees: [path], expanded: [path] })))
  return <FolderEntries path={path} roots={value} error={error} />
}

function FolderEntries({ path, roots, error }: { path: string; roots: readonly FileTreeNode[] | undefined; error: string | null }) {
  const root = roots?.find((candidate) => isInside(path, candidate.path))
  const folder = roots && findNode(roots, path)
  const entries = folder?.children?.toSorted(byFolderThenName)
  useShownSurface("files", { count: entries?.length, isReady: !!entries })
  return (
    <MobileScreen title={baseName(path)} back={FILES_HREF} actions={
      <Link href={newSessionHref({ kind: "agent", repo: root?.path ?? path })} aria-label="New session here" className={ICON_BUTTON}><Bot className="h-5 w-5" aria-hidden="true" /></Link>
    }>
      {root && path !== root.path && <Breadcrumb root={root} path={path} />}
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {!roots && !error && <LoadingPlaceholder />}
      {roots && !folder && <EmptyNote>This folder is not among the mounted ones</EmptyNote>}
      {entries && <FileSearch folder={path}>
        {entries.map((entry) => isFolderNode(entry)
          ? <LinkRow key={entry.path} href={folderHref(entry.path)} icon={Folder} label={entry.name} />
          : <FileRow key={entry.path} path={entry.path} openedFrom={folderHref(path)} label={entry.name} trailing={null} />)}
        {entries.length === 0 && <EmptyNote>Empty folder</EmptyNote>}
      </FileSearch>}
    </MobileScreen>
  )
}

export function ProjectScreen({ slug }: { slug: string }) {
  const { value: projects } = useResourceOnMount(projectsResource)
  const project: ProjectListItem | undefined = projects?.find((candidate) => candidate.slug === slug)
  const { value: documents, error } = useResourceOnMount(projectDocumentsResource(slug))
  useShownSurface("files", { count: documents?.length, isReady: !!documents })
  return (
    <MobileScreen title={project?.name ?? slug} back={FILES_HREF} actions={project?.folder && (
      <Link href={newSessionHref({ kind: "agent", repo: project.folder })} aria-label="New session here" className={ICON_BUTTON}><Bot className="h-5 w-5" aria-hidden="true" /></Link>
    )}>
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {project?.folder && <LinkRow href={folderHref(project.folder)} icon={Folder} label={baseName(project.folder)} detail={shortPath(project.folder)} />}
      {!documents && !error && <LoadingPlaceholder />}
      {documents?.map((document) => {
        const name = document.name ?? baseName(document.path)
        if (document.children) return <section key={document.path} aria-label={name}>
          <SectionHeading>{name}</SectionHeading>
          {document.children.toSorted(byFolderThenName).map((node) => isFolderNode(node)
            ? <LinkRow key={node.path} href={folderHref(node.path)} icon={Folder} label={node.name} />
            : <FileRow key={node.path} path={node.path} openedFrom={projectHref(slug)} label={node.name} />)}
        </section>
        return <FileRow key={document.path} path={document.path} openedFrom={projectHref(slug)} label={name} detail={isDiskPath(document.path) ? shortPath(dirName(document.path)) : undefined} />
      })}
      {documents?.length === 0 && <EmptyNote>No documents</EmptyNote>}
    </MobileScreen>
  )
}
