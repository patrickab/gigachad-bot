// The sidebar's content: projects, notes, documents, file roots and their actions, the inbox, usage and settings.
// Its effects end when the panel is shut and run again with every opening.
// A tab switch renders neither the hooks that gather the rows nor the rows, but for those whose marking changes.
"use client"

import { createContext, useContext, useMemo, type ComponentProps } from "react"
import { FolderPlus } from "lucide-react"
import { ConnectionStatus } from "@/components/ui/ConnectionStatus"
import { ErrorText } from "@/components/ui/ErrorText"
import { FileTree, type FileTreeItem } from "@/components/ui/file-tree/FileTree"
import { useFileTree, usePathTree } from "@/components/ui/file-tree/useFileTree"
import type { WorkbenchKind } from "@/lib/domain/workbench"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { useShowsSessions } from "@/contexts/useShowsSessions"
import { useInlineRename } from "@/components/ui/file-tree/useInlineRename"
import { useProject } from "@/contexts/ProjectContext"
import { useHostAccess } from "@/contexts/SettingsContext"
import { fileItem, itemOf, piThreadOf, tabSurface, useTab, type Tab, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { SessionInbox } from "@/features/pi/SessionInbox"
import { sessionRowId, useReadFront, type ReadFront } from "@/features/pi/usePiSidebar"
import {
  createTexProjectFile, pluginsResource, refreshDocumentLists, refreshRootTree, renameDocument,
} from "@/lib/client"
import { usePolling } from "@/hooks/usePolling"
import { useQuietResource } from "@/hooks/useResource"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ArchiveSelector } from "./ArchiveSelector"
import { rootChatOf, useBranches } from "./BranchContext"
import { ChatBranchPreview } from "./ChatBranchPreview"
import { ProviderUsage } from "./ProviderUsage"
import { useCodeMounts, useMountActivationReads } from "./useCodeMounts"
import { useDeleteChat } from "./useDeleteChat"
import { useProjectActions } from "./useProjectActions"
import { useWorkspaceDocuments } from "./useWorkspaceDocuments"
import { directoryEntries, markRows, owningProject, pluginRowId, projectItems, workspaceItems } from "./workspaceTree"

const NO_PLUGINS = {}
const PLUGIN_POLL_MS = 10_000

/** `name` as a LaTeX project file name: `.tex` appended unless it names its own extension. */
const texFileName = (name: string) => (/\.[^./]+$/.test(name) ? name : `${name}.tex`)

const renameFile = async (scope: string, path: string, name: string) => {
  await renameDocument(scope, path, name)
}

export interface SidebarBodyProps {
  onProjectSelect: (slug: string) => void
  onProjectRenamed: (oldSlug: string, newSlug: string) => void
  onNewChat: (slug: string | null) => void
  /** The kinds of files that open in a workbench. */
  workbenches: readonly WorkbenchKind[]
  onItemOpen: (item: WorkspaceItem, inNewTab?: boolean) => void
  renderSettings: () => React.ReactNode
  /** The question of the tab's chat that was revealed last, marked in its branch rows. */
  activeQaIndex: number | null
}

/** The question of the chat in front that was revealed last. Apart from the tree's props, as it changes with the tab. */
const ActiveQuestionContext = createContext<number | null>(null)

export function SidebarBody({ onProjectSelect, onProjectRenamed, onNewChat, workbenches, onItemOpen, onAddFileMount, renderSettings, activeQaIndex }: SidebarBodyProps & { onAddFileMount: () => void }) {
  const hostAccess = useHostAccess()
  const readFront = useReadFront()
  useMountActivationReads(useTab().tab.id)
  // The same element while its props are the same, so React skips it on a tab switch
  const tree = useMemo(() => <WorkspaceTree
    onProjectSelect={onProjectSelect} onProjectRenamed={onProjectRenamed} onNewChat={onNewChat} workbenches={workbenches} onItemOpen={onItemOpen}
    onAddFileMount={onAddFileMount} hostAccess={hostAccess} readFront={readFront}
  />, [onProjectSelect, onProjectRenamed, onNewChat, workbenches, onItemOpen, onAddFileMount, hostAccess, readFront])

  return <>
    {hostAccess && <SessionInbox onOpenItem={onItemOpen} />}
    <ActiveQuestionContext.Provider value={activeQaIndex}>{tree}</ActiveQuestionContext.Provider>
    <ConnectionStatus className="mx-2 shrink-0 truncate border-t border-divider/50 px-2 py-2" />
    <ProviderUsage />
    <div className="shrink-0 p-2">{renderSettings()}</div>
  </>
}

/** Ids of the rows that stand for what `tab` shows. A chat's row does not while one of its questions is revealed. */
function frontRowIds(tab: Tab, activeQaIndex: number | null): ReadonlySet<string> {
  const isWholeChatShown = tabSurface(tab) === "chat" && activeQaIndex === null
  const plugin = itemOf(tab, "plugin")
  const threadId = piThreadOf(tab)
  const ids = [
    tab.projectSlug,
    isWholeChatShown ? tab.historyFile : null,
    itemOf(tab, "canvas")?.path,
    (itemOf(tab, "document") ?? itemOf(tab, "workbench"))?.path,
    plugin && tab.projectSlug && pluginRowId(tab.projectSlug, plugin.path),
    threadId && sessionRowId(threadId),
  ]
  return new Set(ids.filter((id) => typeof id === "string"))
}

/** The branches of the chat in front, above the row of the chat `file` they come from. */
function FrontChatBranches({ file }: { file: string }) {
  const { tab } = useTab()
  return <ChatBranchPreview file={file} activeFile={tab.historyFile} activeQaIndex={useContext(ActiveQuestionContext)} />
}

const renderBranches = (item: FileTreeItem<string>) => item.data ? <FrontChatBranches file={item.data} /> : null

/** The tree with the rows of the tab in front marked. */
function MarkedTree({ items, ...tree }: ComponentProps<typeof FileTree<string>>) {
  const { tab } = useTab()
  const activeQaIndex = useContext(ActiveQuestionContext)
  const { branchMeta, pathByChatId } = useBranches()
  const branchedChat = tab.historyFile && rootChatOf(tab.historyFile, branchMeta, pathByChatId)
  return <FileTree {...tree} items={markRows(items, frontRowIds(tab, activeQaIndex), branchedChat)} renderBeforeItem={renderBranches} />
}

interface WorkspaceTreeProps extends Omit<SidebarBodyProps, "renderSettings" | "activeQaIndex"> {
  onAddFileMount: () => void
  hostAccess: boolean
  readFront: ReadFront
}

/** The tree of projects, chats, files and code folders with their actions. Nothing here may subscribe to the tab in front: a switch would build every row again. */
function WorkspaceTree({ onAddFileMount, hostAccess, readFront, ...props }: WorkspaceTreeProps) {
  const { onNewChat } = props
  const [showsSessions] = useShowsSessions()
  const branches = useBranches()
  const { projects, createProject } = useProject()
  const { pending } = useUndoDelete()
  const deleteChat = useDeleteChat()
  const defaultExpanded = useMemo(() => [
    "shared", "shared:chats",
    ...projects.map((project) => `project:${project.slug}:chats`),
  ], [projects])
  const stored = useFileTree({ storageKey: DEVICE_SETTINGS.workspaceTree.key, defaultExpanded })
  // Rows of folders on disk have their absolute path as id
  const paths = usePathTree(DEVICE_SETTINGS.diskFolders.key)
  const pick = (id: string) => id.startsWith("/") ? paths : stored
  const controller = {
    isExpanded: (id: string) => pick(id).isExpanded(id),
    toggleBranch: (id: string) => pick(id).toggleBranch(id),
    expand: (id: string) => pick(id).expand(id),
    set: (changes: Record<string, boolean>) => {
      const entries = Object.entries(changes)
      stored.set(Object.fromEntries(entries.filter(([id]) => !id.startsWith("/"))))
      paths.set(Object.fromEntries(entries.filter(([id]) => id.startsWith("/"))))
    },
  }
  const projectActions = useProjectActions(props.onProjectRenamed)
  const { renameOf } = useInlineRename()
  const documents = useWorkspaceDocuments({ ...props, projects, moveHistory: branches.moveHistory })
  const code = useCodeMounts({ ...props, hostAccess, readFront, expandedFolders: paths.expanded, isExpanded: controller.isExpanded, projects, showsSessions })
  const plugins = useQuietResource(pluginsResource, hostAccess) ?? NO_PLUGINS
  // No change event reports the plugin folders that agents write
  usePolling(() => pluginsResource.invalidate(), { intervalMs: PLUGIN_POLL_MS, active: hostAccess })
  const selectFile = (path: string) => props.onItemOpen(fileItem(path, owningProject(path, documents.documents, projects), props.workbenches))
  const folderRows = {
    renameOf,
    renameFile,
    onFileSelect: selectFile,
    isExpanded: controller.isExpanded,
    gitOf: code.gitOf,
    moveToFolder: async (path: string, folder: string) => {
      await documents.moveToFolder(path, folder)
      await refreshRootTree()
    },
    createLatexFile: async (folder: string, name: string) => {
      const path = await createTexProjectFile(folder, texFileName(name))
      await Promise.all([refreshDocumentLists(), refreshRootTree()])
      selectFile(path)
    },
  }

  const items = projectItems({
    plugins, showsSessions,
    ...props, ...branches, ...documents, ...projectActions, ...folderRows, projects, pending, deleteChat,
  })
  const codeContext = { ...props, ...code, ...folderRows, projects, pending, showsSessions }
  const archiveEntries = [
    ...projects.filter((project) => !pending(`project:${project.slug}`)).map((project) => ({ key: `project:${project.slug}`, name: project.name, archived: Boolean(project.archived) })),
    ...directoryEntries(codeContext).map((entry) => ({ ...entry, key: `directory:${entry.key}` })),
  ]
  const restore = (key: string) => key.startsWith("project:")
    ? projectActions.changeArchive(key.slice("project:".length), false)
    : code.setArchived(key.slice("directory:".length), false)

  return <>
    <nav aria-label="Workspace" className="flex min-h-0 flex-1 flex-col">
      <SidePanelScroll className="px-2 py-2">
        <MarkedTree label="Projects" items={workspaceItems(items, codeContext)} controller={controller} loading={branches.historiesLoading}
          headerActions={<>
            <ArchiveSelector noun="projects" entries={archiveEntries} onRestore={restore} />
            {hostAccess && <button aria-label="Add file mount" onClick={onAddFileMount}
              className="rounded p-1 text-ink-faint opacity-0 hover:text-ink group-hover/row:opacity-100 focus-visible:opacity-100">
              <FolderPlus className="h-3 w-3" />
            </button>}
          </>}
          create={{ label: "New project", placeholder: "Project name", onSubmit: async (name) => {
            const slug = await createProject(name)
            controller.expand(slug)
            onNewChat(slug)
          } }}
          onMoveToRoot={(path) => documents.move(path, "")}
        />
        <ErrorText className="px-2 py-1">{projectActions.archiveError}</ErrorText>
        <ErrorText className="px-2 py-1">{documents.fileError}</ErrorText>
        <ErrorText className="px-2 py-1">{code.sessions.error}</ErrorText>
      </SidePanelScroll>
    </nav>
    {code.sessions.dialog}
  </>
}
