// The sidebar's content: projects, notes, documents, file roots and their actions, the inbox, usage and settings.
// Its effects end when the panel is shut and run again with every opening.
"use client"

import { useMemo } from "react"
import { FolderPlus } from "lucide-react"
import { ConnectionStatus } from "@/components/ui/ConnectionStatus"
import { ErrorText } from "@/components/ui/ErrorText"
import { FileTree } from "@/components/ui/file-tree/FileTree"
import { useFileTree, usePathTree } from "@/components/ui/file-tree/useFileTree"
import type { WorkbenchKind } from "@/lib/domain/workbench"
import { DEVICE_SETTINGS } from "@/lib/settings/deviceSettings"
import { useShowsSessions } from "@/contexts/useShowsSessions"
import { useInlineRename } from "@/components/ui/file-tree/useInlineRename"
import { useProject } from "@/contexts/ProjectContext"
import { fileItem, itemOf, tabSurface, useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { useUndoDelete } from "@/contexts/UndoDeleteContext"
import { SessionInbox } from "@/features/pi/SessionInbox"
import {
  createTexProjectFile, pluginsResource, refreshDocumentLists, refreshRootTree, renameDocument,
} from "@/lib/client"
import { usePolling } from "@/hooks/usePolling"
import { useQuietResource } from "@/hooks/useResource"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { ArchiveSelector } from "./ArchiveSelector"
import { useBranches } from "./BranchContext"
import { ChatBranchPreview } from "./ChatBranchPreview"
import { ProviderUsage } from "./ProviderUsage"
import { useCodeMounts } from "./useCodeMounts"
import { useDeleteChat } from "./useDeleteChat"
import { useProjectActions } from "./useProjectActions"
import { useWorkspaceDocuments } from "./useWorkspaceDocuments"
import { directoryEntries, owningProject, projectItems, workspaceItems } from "./workspaceTree"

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

export function SidebarBody({ onAddFileMount, ...props }: SidebarBodyProps & { onAddFileMount: () => void }) {
  const { onNewChat, renderSettings } = props
  const { tab } = useTab()
  const front = {
    appMode: tabSurface(tab), activeCanvasPath: itemOf(tab, "canvas")?.path ?? null, activeDocumentPath: (itemOf(tab, "document") ?? itemOf(tab, "workbench"))?.path,
    activePlugin: itemOf(tab, "plugin")?.path ?? null,
  }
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
  const code = useCodeMounts({ ...props, expandedFolders: paths.expanded, isExpanded: controller.isExpanded, projects, showsSessions })
  const plugins = useQuietResource(pluginsResource, code.hostAccess) ?? NO_PLUGINS
  // No change event reports the plugin folders that agents write
  usePolling(() => pluginsResource.invalidate(), { intervalMs: PLUGIN_POLL_MS, active: code.hostAccess })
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

  const activeFile = tab.historyFile
  const { activeQaIndex } = props
  const items = projectItems({
    plugins, showsSessions,
    ...props, ...front, ...branches, activeFile, ...documents, ...projectActions, ...folderRows, projects, pending, deleteChat, activeProjectSlug: tab.projectSlug,
  })
  const codeContext = { ...props, ...front, ...code, ...folderRows, projects, pending, showsSessions }
  const archiveEntries = [
    ...projects.filter((project) => !pending(`project:${project.slug}`)).map((project) => ({ key: `project:${project.slug}`, name: project.name, archived: Boolean(project.archived) })),
    ...directoryEntries(codeContext).map((entry) => ({ ...entry, key: `directory:${entry.key}` })),
  ]
  const restore = (key: string) => key.startsWith("project:")
    ? projectActions.changeArchive(key.slice("project:".length), false)
    : code.setArchived(key.slice("directory:".length), false)

  return <>
    {code.hostAccess && <SessionInbox onOpenItem={props.onItemOpen} />}
    <nav aria-label="Workspace" className="flex min-h-0 flex-1 flex-col">
      <SidePanelScroll className="px-2 py-2">
        <FileTree label="Projects" items={workspaceItems(items, codeContext)} controller={controller} loading={branches.historiesLoading}
          headerActions={<>
            <ArchiveSelector noun="projects" entries={archiveEntries} onRestore={restore} />
            {code.hostAccess && <button aria-label="Add file mount" onClick={onAddFileMount}
              className="rounded p-1 text-ink-faint opacity-0 hover:text-ink group-hover/row:opacity-100 focus-visible:opacity-100">
              <FolderPlus className="h-3 w-3" />
            </button>}
          </>}
          create={{ label: "New project", placeholder: "Project name", onSubmit: async (name) => {
            const slug = await createProject(name)
            controller.expand(slug)
            onNewChat(slug)
          } }}
          renderBeforeItem={(item) => item.data ? <ChatBranchPreview file={item.data} activeFile={activeFile} activeQaIndex={activeQaIndex} /> : null}
          onMoveToRoot={(path) => documents.move(path, "")}
        />
        <ErrorText className="px-2 py-1">{projectActions.archiveError}</ErrorText>
        <ErrorText className="px-2 py-1">{documents.fileError}</ErrorText>
        <ErrorText className="px-2 py-1">{code.sessions.error}</ErrorText>
      </SidePanelScroll>
    </nav>
    {code.sessions.dialog}
    <ConnectionStatus className="mx-2 shrink-0 truncate border-t border-divider/50 px-2 py-2" />
    <ProviderUsage />
    <div className="shrink-0 p-2">{renderSettings()}</div>
  </>
}
