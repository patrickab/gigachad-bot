// The phone's files screens: the mounted folders and projects, one folder, or one project's documents, with a file search.
// Each folder has its own address, so the phone's back gesture walks up the way the user came down.
// A login without host access gets no new-session buttons and opens workbench documents in the file view.
"use client"

import { useCallback, useEffect, useState, useSyncExternalStore, type ReactNode } from "react"
import Link from "next/link"
import { Bot, ChevronRight, File, FileText, Folder, Image as ImageIcon, Shapes, Sigma, type LucideIcon } from "lucide-react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { useIsHostAccessDenied } from "@/contexts/SettingsContext"
import { useDebouncedSearch } from "@/hooks/useDebouncedSearch"
import { useResourceOnMount } from "@/hooks/useResource"
import { onResourcesReset, projectDocumentsResource, projectsResource, rootTreeKey, rootTreeResource, searchRootFiles } from "@/lib/client"
import { isFolderNode, type FileTreeNode, type RootFile } from "@/lib/domain/files"
import type { ProjectListItem } from "@/lib/domain/projects"
import { opensInWorkbench, workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, dirName, isDiskPath, isInside, kindOf, PATH_COLLATOR, relativeIn, shortPath } from "@/lib/paths"
import { cancelInteraction, interactionPainted, startInteraction } from "@/lib/perf"
import { createStore } from "@/lib/store"
import { errorMessage } from "@/lib/utils"
import { MobileScreen } from "../MobileScreen"
import { canvasHref, diskFileHref, documentHref, fileHref, FILES_HREF, folderHref, newSessionHref, projectHref } from "../routes"
import { EmptyNote, ICON_BUTTON, LinkRow, SearchField, SectionHeading, useShownSurface } from "../ui"

function iconOf(path: string): LucideIcon {
  switch (kindOf(path)) {
    case "canvas": case "architecture": return Shapes
    case "image": return ImageIcon
    case "pdf": case "markdown": return FileText
    case "plot": case "notebook": return File
    case "text": return workbenchKindOf(path) === "latex" ? Sigma : File
  }
}

/** Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything else in the file view. `openedFrom` is the href of the screen that lists it. */
export function openFileHref(path: string, openedFrom: string): string {
  switch (kindOf(path)) {
    case "canvas": return canvasHref(path)
    case "architecture": return fileHref("architecture", path, openedFrom)
    case "image": case "pdf": case "plot": case "notebook": return diskFileHref(path)
    case "markdown": case "text": return opensInWorkbench(path) ? documentHref(path) : diskFileHref(path)
  }
}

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

function FileRow({ path, openedFrom, label, detail, trailing }: { path: string; openedFrom: string; label: string; detail?: string; trailing?: ReactNode }) {
  // The backend refuses the workbench to a login without host access
  const isWorkbenchRefused = useIsHostAccessDenied() && opensInWorkbench(path)
  const href = isWorkbenchRefused ? diskFileHref(path) : openFileHref(path, openedFrom)
  return <LinkRow href={href} onClick={() => startInteraction("open_file", { key: path })} icon={iconOf(path)} label={label} detail={detail} trailing={trailing} />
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
    <SearchField label="Search files" query={query} onChange={changeQuery} className="sticky top-0 z-10 mx-3 my-1"
      // Has the host list its files ahead of the first query
      onFocus={() => { searchRootFiles("", null).catch(() => undefined) }} />
    {!needle ? children : <>
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {!shown && <LoadingPlaceholder />}
      {shown?.map((file) => <FileRow key={file.path} path={file.path} openedFrom={folder ? folderHref(folder) : FILES_HREF} label={file.name} detail={shortPath(dirName(file.path))} />)}
      {hits?.length === 0 && !error && <EmptyNote>No matches</EmptyNote>}
    </>}
  </>
}

// A folder's listing holds its folders' entries too: the screen before shows the tapped folder while its own is read
const lastListing = createStore<readonly FileTreeNode[] | undefined>(undefined)
onResourcesReset(() => lastListing.set(undefined))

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

/** A folder the mounts do not hold, such as an agent's worktree. */
function WorktreeFolder({ path }: { path: string }) {
  const { value, error } = useResourceOnMount(rootTreeResource(rootTreeKey({ worktrees: [path], expanded: [path] })))
  return <FolderEntries path={path} roots={value} error={error} />
}

function FolderEntries({ path, roots, error }: { path: string; roots: readonly FileTreeNode[] | undefined; error: string | null }) {
  const root = roots?.find((candidate) => isInside(path, candidate.path))
  const folder = roots && findNode(roots, path)
  const entries = folder?.children?.toSorted(byFolderThenName)
  useShownSurface("files", { count: entries?.length, isReady: !!entries })
  const isHostAccessDenied = useIsHostAccessDenied()
  return (
    <MobileScreen title={baseName(path)} back={FILES_HREF} actions={!isHostAccessDenied &&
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
  const isHostAccessDenied = useIsHostAccessDenied()
  return (
    <MobileScreen title={project?.name ?? slug} back={FILES_HREF} actions={!isHostAccessDenied && project?.folder && (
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
