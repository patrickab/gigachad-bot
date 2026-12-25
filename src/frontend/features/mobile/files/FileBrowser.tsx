// The phone's files channel (`/m/files`): the mounted folders and the projects, one folder's entries, or one project's documents.
// - Each folder is its own address, so the phone's back gesture walks up the way the user came down
// - A folder outside the mounted tree (an agent's worktree) is asked for as a worktree of its clone; one the tree cannot show says so
// - Search ranks every file of the mounts (`listRootFiles`), inside a folder only its own
"use client"

import { useMemo, useState, type ReactNode } from "react"
import Link from "next/link"
import { Bot, ChevronRight, File, FileText, Folder, Image as ImageIcon, Search, Shapes, Sigma, type LucideIcon } from "lucide-react"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { ErrorText } from "@/components/ui/ErrorText"
import { useLoaded } from "@/hooks/useLoaded"
import { useResourceOnMount } from "@/hooks/useResource"
import { listRootFiles, projectDocumentsResource, projectsResource, rootTreeResource } from "@/lib/client"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import type { FileTreeNode } from "@/lib/domain/files"
import type { ProjectListItem } from "@/lib/domain/projects"
import { opensInWorkbench, workbenchKindOf } from "@/lib/domain/workbench"
import { fuzzyPathScore, rankByScore } from "@/lib/fuzzy"
import { baseName, dirName, isDiskPath, isInside, kindOf, PATH_COLLATOR, relativeIn, shortPath } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { isCanvasPath } from "../canvas/CanvasList"
import { MobileScreen } from "../MobileScreen"
import { canvasHref, diskFileHref, documentHref, fileHref, FILES_HREF, folderHref, newSessionHref, projectHref } from "../routes"
import { EmptyNote, ICON_BUTTON, LinkRow, SectionHeading } from "../ui"

const MAX_HITS = 60

function iconOf(path: string): LucideIcon {
  if (isCanvasPath(path) || isArchitecturePath(path)) return Shapes
  if (workbenchKindOf(path) === "latex") return Sigma
  const kind = kindOf(path)
  if (kind === "image") return ImageIcon
  return kind === "text" ? File : FileText
}

/** Where a file opens: a canvas and a diagram in their viewers, a workbench document with its preview and agent, anything else in the file view. */
export function openFileHref(path: string): string {
  if (isCanvasPath(path)) return canvasHref(path)
  if (isArchitecturePath(path)) return fileHref("architecture", path)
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
  return Number(right.children != null) - Number(left.children != null) || PATH_COLLATOR.compare(left.name, right.name)
}

const listAllRootFiles = async () => (await listRootFiles()).files

function FileSearch({ folder, children }: { folder: string | null; children: ReactNode }) {
  const [query, setQuery] = useState("")
  const needle = query.trim()
  const { value: listing, error } = useLoaded(needle ? "all" : null, listAllRootFiles)
  const hits = useMemo(() => {
    if (!needle || !listing) return []
    const files = folder ? listing.filter((file) => isInside(file.path, folder)) : listing
    return rankByScore(files, (file) => fuzzyPathScore(folder ? relativeIn(folder, file.path) : shortPath(file.path), needle)).slice(0, MAX_HITS)
  }, [needle, listing, folder])
  return <>
    <label className="sticky top-0 z-10 mx-3 my-1 flex items-center gap-2 rounded-full border border-divider bg-surface px-4">
      <Search className="h-4 w-4 shrink-0 text-ink-faint" aria-hidden="true" />
      <input type="search" aria-label="Search files" placeholder="Search files" value={query} onChange={(event) => setQuery(event.target.value)}
        spellCheck={false} autoCapitalize="off" className="min-h-11 min-w-0 flex-1 bg-transparent text-base text-ink outline-none [&::-webkit-search-cancel-button]:hidden placeholder:text-ink-faint" />
    </label>
    {!needle ? children : <>
      <ErrorText className="px-4 py-2">{error ? errorMessage(error, "Could not list the files") : null}</ErrorText>
      {!listing && !error && <LoadingPlaceholder />}
      {hits.map((file) => <LinkRow key={file.path} href={openFileHref(file.path)} icon={iconOf(file.path)} label={file.name} detail={shortPath(dirName(file.path))} />)}
      {listing && hits.length === 0 && <EmptyNote>No matches</EmptyNote>}
    </>}
  </>
}

export function FilesHome() {
  const { value: roots, error } = useResourceOnMount(rootTreeResource(""))
  const { value: projects } = useResourceOnMount(projectsResource)
  const listed = (projects ?? []).filter((project) => !project.archived)
  return (
    <MobileScreen title="Files">
      <FileSearch folder={null}>
        <ErrorText className="px-4 py-2">{error}</ErrorText>
        {!roots && !error && <LoadingPlaceholder />}
        {roots && roots.length > 0 && <SectionHeading>Folders</SectionHeading>}
        {roots?.map((root) => <LinkRow key={root.path} href={folderHref(root.path)} icon={Folder} label={root.name} detail={shortPath(dirName(root.path))} />)}
        {listed.length > 0 && <SectionHeading>Projects</SectionHeading>}
        {listed.map((project) => <LinkRow key={project.slug} href={projectHref(project.slug)} icon={Shapes} label={project.name} detail={project.linked_root ? shortPath(project.linked_root) : undefined} />)}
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
  const { value: mounted, error } = useResourceOnMount(rootTreeResource(""))
  const isMounted = mounted === undefined || findNode(mounted, path) !== undefined
  return isMounted
    ? <FolderEntries path={path} roots={mounted} error={error} />
    : <WorktreeFolder path={path} />
}

/** A folder the mounts do not hold: shown when it lies in a worktree of one. */
function WorktreeFolder({ path }: { path: string }) {
  const { value, error } = useResourceOnMount(rootTreeResource(path))
  return <FolderEntries path={path} roots={value} error={error} />
}

function FolderEntries({ path, roots, error }: { path: string; roots: readonly FileTreeNode[] | undefined; error: string | null }) {
  const root = roots?.find((candidate) => isInside(path, candidate.path))
  const folder = roots && findNode(roots, path)
  const entries = folder?.children?.toSorted(byFolderThenName)
  return (
    <MobileScreen title={baseName(path)} back={FILES_HREF} actions={
      <Link href={newSessionHref({ kind: "agent", repo: root?.path ?? path })} aria-label="New session here" className={ICON_BUTTON}><Bot className="h-5 w-5" aria-hidden="true" /></Link>
    }>
      {root && path !== root.path && <Breadcrumb root={root} path={path} />}
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {!roots && !error && <LoadingPlaceholder />}
      {roots && !folder && <EmptyNote>This folder is not among the mounted ones</EmptyNote>}
      {entries && <FileSearch folder={path}>
        {entries.map((entry) => entry.children
          ? <LinkRow key={entry.path} href={folderHref(entry.path)} icon={Folder} label={entry.name} />
          : <LinkRow key={entry.path} href={openFileHref(entry.path)} icon={iconOf(entry.path)} label={entry.name} trailing={null} />)}
        {entries.length === 0 && <EmptyNote>Empty folder</EmptyNote>}
      </FileSearch>}
    </MobileScreen>
  )
}

export function ProjectScreen({ slug }: { slug: string }) {
  const { value: projects } = useResourceOnMount(projectsResource)
  const project: ProjectListItem | undefined = projects?.find((candidate) => candidate.slug === slug)
  const { value: documents, error } = useResourceOnMount(projectDocumentsResource(slug))
  return (
    <MobileScreen title={project?.name ?? slug} back={FILES_HREF} actions={project?.linked_root && (
      <Link href={newSessionHref({ kind: "agent", repo: project.linked_root })} aria-label="New session here" className={ICON_BUTTON}><Bot className="h-5 w-5" aria-hidden="true" /></Link>
    )}>
      <ErrorText className="px-4 py-2">{error}</ErrorText>
      {project?.linked_root && <LinkRow href={folderHref(project.linked_root)} icon={Folder} label={baseName(project.linked_root)} detail={shortPath(project.linked_root)} />}
      {!documents && !error && <LoadingPlaceholder />}
      {documents?.map((document) => {
        const name = document.name ?? baseName(document.path)
        if (document.children) return <section key={document.path} aria-label={name}>
          <SectionHeading>{name}</SectionHeading>
          {document.children.toSorted(byFolderThenName).map((node) => node.children
            ? <LinkRow key={node.path} href={folderHref(node.path)} icon={Folder} label={node.name} />
            : <LinkRow key={node.path} href={openFileHref(node.path)} icon={iconOf(node.path)} label={node.name} />)}
        </section>
        return <LinkRow key={document.path} href={openFileHref(document.path)} icon={iconOf(document.path)} label={name} detail={isDiskPath(document.path) ? shortPath(dirName(document.path)) : undefined} />
      })}
      {documents?.length === 0 && <EmptyNote>No documents</EmptyNote>}
    </MobileScreen>
  )
}
