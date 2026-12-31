// The sidebar's rows: projects with their chats, canvases, files and plugins, and the mounted code folders. Pure, keeps no state.
import { Archive, Blocks, FileText, FolderPlus, GitCompare, History, MessageSquare, MessageSquarePlus, Shapes, Upload } from "lucide-react"
import { ArchitectureIcon } from "@/components/ui/ArchitectureIcon"
import { DEFAULT_DRAG_KIND, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import type { useInlineRename } from "@/components/ui/file-tree/useInlineRename"
import type { WorkspaceItem } from "@/contexts/TabContext"
import { isArchitecturePath } from "@/lib/domain/architecturePaths"
import { isFolderNode, mountOf, type FileTreeNode } from "@/lib/domain/files"
import type { BranchMeta } from "@/lib/domain/histories"
import type { PluginEntry } from "@/lib/client"
import type { ProjectDocument, ProjectListItem } from "@/lib/domain/projects"
import { isInside } from "@/lib/paths"
import type { ArchiveEntry } from "./ArchiveSelector"
import type { useBranches } from "./BranchContext"
import type { useCodeMounts } from "./useCodeMounts"
import type { useProjectActions } from "./useProjectActions"
import { isStoredProjectFile, type useWorkspaceDocuments } from "./useWorkspaceDocuments"

type CodeMounts = ReturnType<typeof useCodeMounts>

/** What the rows of a folder on disk do, a mounted one or a project's LaTeX folder. */
type FolderRowContext =
  & Pick<ReturnType<typeof useInlineRename>, "renameOf">
  & {
    /** Rename a file of project `scope`, "" for a mounted file. Rejects with the reason, e.g. a taken name. */
    renameFile: (scope: string, path: string, name: string) => Promise<void>
    onFileSelect: (path: string) => void
    moveToFolder: (path: string, folder: string) => Promise<void>
    /** Create `name` in the LaTeX project folder `folder` and open it. */
    createLatexFile: (folder: string, name: string) => Promise<void>
    /** The rows of a closed folder are not built. */
    isExpanded: (id: string) => boolean
    /** Git mark of a file or folder on disk, undefined when clean or outside a repository. */
    gitOf?: (path: string) => FileTreeItem<string>["git"]
  }

type ProjectTreeContext =
  & Pick<ReturnType<typeof useWorkspaceDocuments>, "documents" | "notes" | "move" | "createAndOpen" | "selectDocument" | "createFile" | "newFileChoice" | "remove" | "promote" | "importFiles" | "uploadFiles" | "hasArchitecture" | "openArchitecture">
  & Pick<ReturnType<typeof useProjectActions>, "renameProjectTo" | "removeProject" | "changeArchive">
  & FolderRowContext
  & Pick<ReturnType<typeof useBranches>, "branchMeta" | "visibleRootFiles" | "onFileClick">
  & {
    projects: ProjectListItem[]
    /** Whether the lists of chats, agents and worktrees show. */
    showsSessions: boolean
    /** Each project's plugins by its slug. */
    plugins: Record<string, PluginEntry[]>
    pending: (key: string) => boolean
    onNewChat: (slug: string | null) => void
    deleteChat: (path: string) => void
    onItemOpen: (item: WorkspaceItem) => void
    onProjectSelect: (slug: string) => void
  }

type CodeTreeContext =
  & Pick<CodeMounts, "modeButtons" | "rootTreeData" | "unmounted" | "unused" | "mountRepository" | "folder" | "archived" | "setArchived" | "removeMount">
  & FolderRowContext
  & {
    sessions: Pick<CodeMounts["sessions"], "directoryCode" | "directoryActions">
    showsSessions: boolean
    projects: ProjectListItem[]
    pending: (key: string) => boolean
    onItemOpen: (item: WorkspaceItem) => void
  }

/** What a dragged project file carries, so that only files sections and folders on disk accept it. */
const PROJECT_FILE_DRAG_KIND = "project-file"

/** False for a library PDF. */
const isRenamableFile = (path: string) => isStoredProjectFile(path) || path.startsWith("/")

/** Whether `path` is a `.tex` directly inside `<root>/workbench/latex/<slug>/<folder>/`, which can become a LaTeX project folder. */
function isPromotableLatex(path: string, slug: string): boolean {
  const [workbench, kind, owner, folder, file] = path.split("/").slice(-5)
  return workbench === "workbench" && kind === "latex" && owner === slug && Boolean(folder) && file?.toLowerCase().endsWith(".tex") === true
}

/** The slug of the project that lists the file `path` or a folder around it, else of the one whose own folder holds it. */
export function owningProject(path: string, documents: Record<string, ProjectDocument[]>, projects: ProjectListItem[]): string | null {
  const lister = projects.find((project) => documents[project.slug]?.some((doc) => isInside(path, doc.path)))
  if (lister) return lister.slug
  return projects.find((project) => project.folder !== null && isInside(path, project.folder))?.slug ?? null
}

type RowVisibility = Pick<CodeTreeContext, "projects" | "pending"> & { archived: ReadonlySet<string> }

const hasProjectRow = (project: ProjectListItem, { pending }: Pick<RowVisibility, "pending">) => !project.archived && !pending(`project:${project.slug}`)
const hasMountRow = (mount: string, { pending, archived }: Pick<RowVisibility, "pending" | "archived">) => !pending(`root:${mount}`) && !archived.has(mount)

/** Whether an open row shows the sections of `mount`: the row of each project whose folder it is, else its own. */
export function isMountOpen(mount: string, context: RowVisibility & Pick<FolderRowContext, "isExpanded">): boolean {
  if (!hasMountRow(mount, context)) return false
  const linkedProjects = context.projects.filter((project) => project.folder === mount && hasProjectRow(project, context))
  const rowIds = linkedProjects.length > 0 ? linkedProjects.map((project) => project.slug) : [mount]
  return rowIds.some(context.isExpanded)
}

/** Id of the row of the project's plugin `name`. */
export const pluginRowId = (projectSlug: string, name: string) => `project:${projectSlug}:plugin:${name}`

/**
 * `items` with the rows of `activeIds` active, and with the chat `branchedChat` holding its path as `data`.
 *
 * - Every other row, unless such a row lies below it, stays the same object, so the tree does not render it again
 */
export function markRows(items: FileTreeItem<string>[], activeIds: ReadonlySet<string>, branchedChat: string | null): FileTreeItem<string>[] {
  const marked = items.map((item) => {
    const children = item.children && markRows(item.children, activeIds, branchedChat)
    const sections = item.sections && markRows(item.sections, activeIds, branchedChat)
    const isActive = activeIds.has(item.id)
    const isBranched = item.id === branchedChat
    if (!isActive && !isBranched && children === item.children && sections === item.sections) return item
    return { ...item, children, sections, isActive: isActive || item.isActive, data: isBranched ? item.id : undefined }
  })
  return marked.some((item, index) => item !== items[index]) ? marked : items
}

/** Project roots followed by the shared "general" root, none marked as active: `markRows` does that. */
export function projectItems(context: ProjectTreeContext): FileTreeItem<string>[] {
  const { projects, hasArchitecture, move, importFiles } = context
  const chatsBySlug = Map.groupBy(Object.entries(context.branchMeta), ([path]) => path.split("/", 1)[0])
  return [
    ...projects.filter((project) => hasProjectRow(project, context)).map((project): FileTreeItem<string> => ({
      id: project.slug, label: project.name, type: "root",
      onSelect: () => context.onProjectSelect(project.slug),
      rename: context.renameOf(`project:${project.slug}`, (name) => context.renameProjectTo(project, name)),
      onDelete: () => context.removeProject(project),
      actions: [
        ...(context.showsSessions ? [] : [{ label: `New chat in ${project.name}`, menuLabel: "New chat", icon: MessageSquarePlus, onClick: () => context.onNewChat(project.slug) }]),
        { label: `Archive ${project.name}`, menuLabel: "Archive", icon: Archive, onClick: () => context.changeArchive(project.slug, true) },
        { label: `${hasArchitecture(project.slug) ? "Open" : "Create"} architecture for ${project.name}`,
          menuLabel: `${hasArchitecture(project.slug) ? "Open" : "Create"} architecture`, icon: ArchitectureIcon,
          onClick: () => context.openArchitecture(project.slug) },
      ],
      onMoveHere: (path) => move(path, project.slug),
      accepts: [DEFAULT_DRAG_KIND, PROJECT_FILE_DRAG_KIND],
      onDropFiles: (paths) => importFiles(project.slug, paths),
      sections: categoryItems(context, project, chatsBySlug.get(project.slug) ?? []),
      children: [],
    })),
    {
      id: "shared", label: "general", type: "root",
      onMoveHere: (path) => move(path, ""),
      sections: categoryItems(context, null),
      children: [],
    },
  ]
}

/** The Chats, Canvases, Files and Plugins folders of `project`; only the first two of the general scope (null). */
function categoryItems(context: ProjectTreeContext, project: ProjectListItem | null, projectMeta: [string, BranchMeta][] = []): FileTreeItem<string>[] {
  const { branchMeta, pending, move, createAndOpen, remove } = context
  const scope = project?.slug ?? ""
  const openCanvas = (path: string) => context.onItemOpen({ kind: "canvas", path, projectSlug: scope || null })
  const owner = project?.name ?? "general"
  const prefix = project ? `project:${scope}` : "shared"
  const docs = (project ? context.documents[scope] ?? [] : context.notes)
    .filter((doc) => !pending(`document:${scope}:${doc.path}`))
  const files = docs.filter((doc) => !doc.path.endsWith(".canvas") && !isArchitecturePath(doc.path))
  const listed = new Set(files.map((doc) => doc.path))
  /** The text extracted from a PDF shows in the PDF's own view, so it has no row and is deleted with the PDF. */
  const isShownByItsPdf = (doc: ProjectDocument) => Boolean(doc.extraction_of) && listed.has(doc.extraction_of!)
  const extractionsOf = (pdf: ProjectDocument) => files.filter((doc) => doc.extraction_of === pdf.path)
  const chats = project ? projectChats(project, projectMeta) : context.visibleRootFiles.map((path) => ({ path, label: path.replace(/\.json$/, "") }))
  return [
    ...(context.showsSessions ? [{
      id: `${prefix}:chats`, label: "Chats", icon: MessageSquare, type: "folder" as const,
      create: { label: `New chat in ${owner}`, onClick: () => context.onNewChat(scope || null) },
      onMoveHere: (path: string) => move(path, scope),
      children: chats.filter((chat) => !pending(`history:${chat.path}`)).map((chat): FileTreeItem<string> => {
        const count = branchMeta[chat.path]?.qa_count ?? 0
        return {
          id: chat.path, label: chat.label, type: "element", draggable: true,
          badge: count > 0 ? `@${count - 1}` : undefined,
          onSelect: () => context.onFileClick(chat.path),
          onDelete: () => context.deleteChat(chat.path),
        }
      }),
    }] : []),
    {
      id: `${prefix}:canvases`, label: "Canvases", icon: Shapes, type: "folder",
      onMoveHere: (path) => move(path, scope),
      create: {
        label: `New canvas in ${owner}`, placeholder: "Canvas name",
        onSubmit: (name) => createAndOpen(scope, name.endsWith(".canvas") ? name : `${name}.canvas`, openCanvas),
      },
      children: docs.filter((doc) => doc.path.endsWith(".canvas")).map((doc) => ({
        id: doc.path, label: doc.name.replace(/\.canvas$/, ""), type: "element", draggable: true,
        onSelect: () => openCanvas(doc.path),
        onDelete: () => remove(doc, scope),
      })),
    },
    ...(project ? [{
      id: `${prefix}:files`, label: "Files", icon: FileText, type: "folder" as const,
      actions: [{ label: `Upload files to ${owner}`, icon: Upload, onClick: () => void context.uploadFiles(scope) }],
      create: {
        label: `New file in ${owner}`, placeholder: "File name",
        choice: context.newFileChoice,
        onSubmit: (name: string, kind?: string, template?: string) => context.createFile(scope, name, kind ?? "Markdown", template),
      },
      onDropFiles: (paths: string[]) => context.importFiles(scope, paths),
      onMoveHere: (path: string) => move(path, scope),
      accepts: [PROJECT_FILE_DRAG_KIND],
      children: files.filter((doc) => !isShownByItsPdf(doc)).map((doc): FileTreeItem<string> => doc.children ? {
        // A LaTeX project folder on disk
        id: doc.path, label: doc.name, type: "folder",
        onDelete: () => remove(doc, scope),
        create: createFileAction(context, doc.path, doc.name),
        onMoveHere: (path) => context.moveToFolder(path, doc.path),
        accepts: [PROJECT_FILE_DRAG_KIND],
        children: rootFileItems(context, doc.children),
      } : {
        id: doc.path, label: doc.name, type: "element",
        draggable: isStoredProjectFile(doc.path), dragKind: PROJECT_FILE_DRAG_KIND,
        onSelect: () => context.selectDocument(doc.path, scope),
        onDelete: () => remove(doc, scope, extractionsOf(doc)),
        actions: isPromotableLatex(doc.path, scope)
          ? [{ label: "Make LaTeX project", icon: FolderPlus, onClick: () => context.promote(doc.path, scope) }]
          : undefined,
        rename: isRenamableFile(doc.path)
          ? context.renameOf(`file:${scope}:${doc.path}`, (name) => context.renameFile(scope, doc.path, name), true)
          : undefined,
      }),
    }] : []),
    ...(project && context.plugins[scope] ? [{
      id: `${prefix}:plugins`, label: "Plugins", icon: Blocks, type: "folder" as const,
      children: context.plugins[scope].map((plugin): FileTreeItem<string> => ({
        id: pluginRowId(scope, plugin.name), label: plugin.title, type: "element",
        description: plugin.error ?? plugin.description,
        onSelect: () => context.onItemOpen({ kind: "plugin", path: plugin.name, projectSlug: scope, pluginTitle: plugin.title }),
      })),
    }] : []),
  ]
}

/** The chats of `project` that are no branches, by the name of their project tab. */
function projectChats(project: ProjectListItem, projectMeta: [string, BranchMeta][]): { path: string; label: string }[] {
  const prefix = `${project.slug}/`
  const tabs = new Map((project.tabs ?? []).map((tab) => [tab.filename, tab]))
  return projectMeta.flatMap(([path, metadata]) => {
    if (metadata.parent_id) return []
    const filename = path.slice(prefix.length)
    if (filename === "project.json" || filename.startsWith("memory/")) return []
    const tab = tabs.get(filename)
    return [{ path, label: tab?.name ?? tab?.title ?? filename.replace(/\.json$/, "") }]
  })
}

/**
 * The whole tree: projects, mounts without a visible project, "general", checkouts outside every mount, unused ones.
 *
 * - A project whose folder is mounted is one root with the sections and files of both
 */
export function workspaceItems(projectRoots: FileTreeItem<string>[], context: CodeTreeContext): FileTreeItem<string>[] {
  const mountRoots = new Map(mountItems(context).map((root) => [root.id, root]))
  const linked = new Set<string>()
  const roots = projectRoots.map((root) => {
    const project = context.projects.find((candidate) => candidate.slug === root.id)
    const folder = project?.folder
    const mount = folder ? mountRoots.get(folder) : undefined
    if (!mount) return root
    linked.add(mount.id)
    // The project's own Archive and Delete stand for the whole root
    const mountActions = (mount.actions ?? []).filter((action) => action.menuLabel !== "Archive")
    return { ...root, actions: [...mountActions, ...(root.actions ?? [])], sections: [...(root.sections ?? []), ...(mount.sections ?? [])], children: mount.children }
  })
  const general = roots.filter((root) => root.id === "shared")
  return [
    ...roots.filter((root) => root.id !== "shared"),
    ...[...mountRoots.values()].filter((root) => !linked.has(root.id)),
    ...general,
    ...unmountedItems(context), ...unusedItems(context),
  ]
}

function mountItems(context: CodeTreeContext): FileTreeItem<string>[] {
  const { sessions, projects } = context
  return context.rootTreeData
    .filter((node) => hasMountRow(mountOf(node), context))
    .map((node) => {
      const mount = mountOf(node)
      const code = sessions.directoryCode(mount, node.name, projects.find((project) => project.folder === mount)?.slug ?? null)
      return {
        // Not `node.path`, which changes with the worktree and would collapse the row
        id: mount,
        label: node.name,
        type: "folder",
        // Dragging a mount adds its path, which names another folder while it shows a worktree
        multiSelect: node.path === mount,
        actions: [
          { label: `Open changelog of ${node.name}`, menuLabel: "Open changelog", icon: History, inline: true, onClick: () => context.onItemOpen({ kind: "changelog", path: node.path, projectSlug: null }) },
          { label: `Open diff for ${node.name}`, menuLabel: "Open diff", icon: GitCompare, onClick: () => context.onItemOpen({ kind: "diff", path: node.path, projectSlug: null }) },
          { label: `Archive ${node.name}`, menuLabel: "Archive", icon: Archive, onClick: () => context.setArchived(mount, true) },
          ...sessions.directoryActions(mount, node.name),
        ],
        onDelete: () => context.removeMount(mount, node.name),
        onMoveHere: (path) => context.moveToFolder(path, node.path),
        accepts: [PROJECT_FILE_DRAG_KIND],
        sections: [...(context.showsSessions ? [context.folder(mount), code] : []), ...context.modeButtons(mount)].filter((section) => section !== null),
        children: rootFileItems(context, node.children ?? []),
      }
    })
}

const holdsTex = (folder: FileTreeNode) => folder.has_tex || !!folder.children?.some((child) => !isFolderNode(child) && /\.tex$/i.test(child.name))

function createFileAction(context: FolderRowContext, folder: string, name: string): NonNullable<FileTreeItem<string>["create"]> {
  return { label: `New file in ${name}`, placeholder: "File name", onSubmit: (file) => context.createLatexFile(folder, file) }
}

const NO_ROWS: FileTreeItem<string>[] = []

/** Rows of the files and folders of a folder on disk. A folder that is closed or still being read gets no rows. */
function rootFileItems(context: FolderRowContext, nodes: FileTreeNode[]): FileTreeItem<string>[] {
  return nodes.map((node) => ({
    id: node.path,
    label: node.name,
    type: node.type === "file" ? "element" : "folder",
    git: context.gitOf?.(node.path),
    onMoveHere: node.type === "file" ? undefined : (path: string) => context.moveToFolder(path, node.path),
    accepts: [PROJECT_FILE_DRAG_KIND],
    multiSelect: true,
    onSelect: node.type === "file" ? () => context.onFileSelect(node.path) : undefined,
    create: isFolderNode(node) && holdsTex(node) ? createFileAction(context, node.path, node.name) : undefined,
    rename: node.type === "file"
      ? context.renameOf(`code:${node.path}`, (name) => context.renameFile("", node.path, name), true)
      : undefined,
    children: isFolderNode(node) ? (node.children && context.isExpanded(node.path) ? rootFileItems(context, node.children) : NO_ROWS) : undefined,
  }))
}

/** The checkouts with sessions outside every mount, each a row holding only its sessions. */
function unmountedItems({ unmounted, archived, sessions, setArchived, showsSessions }: CodeTreeContext): FileTreeItem<string>[] {
  if (!showsSessions) return []
  return unmounted
    .filter((workspace) => !archived.has(workspace.path))
    .map((workspace) => {
      const code = sessions.directoryCode(workspace.path, workspace.label, null, workspace.sessions)
      return {
        id: workspace.path,
        label: workspace.label,
        type: "folder",
        actions: [
          { label: `Archive ${workspace.label}`, menuLabel: "Archive", icon: Archive, onClick: () => setArchived(workspace.path, true) },
          ...sessions.directoryActions(workspace.path, workspace.label),
        ],
        sections: [code],
        children: [],
      }
    })
}

/** One folder of the checkouts that are neither mounted nor hold a session; picking one mounts it. */
function unusedItems({ unused, archived, sessions, mountRepository }: CodeTreeContext): FileTreeItem<string>[] {
  const shown = unused.filter((repository) => !archived.has(repository.path))
  if (shown.length === 0) return []
  return [{
    id: "code-unused",
    label: "Not yet used",
    type: "folder",
    chevronOnly: true,
    children: shown.map((repository) => ({
      id: `unused:${repository.path}`,
      label: repository.name,
      type: "element",
      onSelect: () => { void mountRepository(repository.path) },
      actions: [
        { label: `Mount ${repository.name}`, menuLabel: "Mount", icon: FolderPlus, onClick: () => { void mountRepository(repository.path) } },
        ...sessions.directoryActions(repository.path, repository.name),
      ],
    })),
  }]
}

/** Every mount and every checkout with sessions outside them, with its archive state. */
export function directoryEntries({ rootTreeData, unmounted, pending, archived }: CodeTreeContext): ArchiveEntry[] {
  return [
    ...rootTreeData.filter((node) => !pending(`root:${mountOf(node)}`)).map((node) => ({ key: mountOf(node), name: node.name })),
    ...unmounted.map((workspace) => ({ key: workspace.path, name: workspace.label })),
  ].map((entry) => ({ ...entry, archived: archived.has(entry.key) }))
}
