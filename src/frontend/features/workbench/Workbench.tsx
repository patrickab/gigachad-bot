// The desktop workbench of a LaTeX file or project: the rendered pane the owner draws or Neovim, and the chat beside it.
"use client"

import type { ReactNode } from "react"
import { flushSync } from "react-dom"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { dirName } from "@/lib/paths"
import { useFileOpening } from "@/hooks/useFileOpening"
import { errorMessage } from "@/lib/utils"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import type { AskProps } from "@/components/content/passages/Passages"
import { forkOf, ThreadAsk } from "@/features/pi/ThreadAsk"
import { NeovimEditor } from "@/features/editor/NeovimEditor"
import { LOAD_MESSAGES } from "@/features/editor/FilePanel"
import type { NeovimCommand } from "@/features/editor/neovimProtocol"
import { fileLead, projectLead } from "@/lib/workbenchLead"
import { EDITOR_PAGE } from "@/components/ui/pages"
import { quoteSelection } from "./quote"
import { DocumentFrame, useDocumentChatPanel, useDocumentView } from "./DocumentFrame"
import { useWorkbenchChat, type WorkbenchChatProps, type WorkbenchChatState } from "./WorkbenchChat"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { useWorkbenchEditor, type WorkbenchEditor } from "@/features/editor/useWorkbenchEditor"
import type { WorkbenchNoticeChannel } from "./useWorkbenchNotice"
import { EditorNote, WorkbenchNotice } from "./WorkbenchNotes"
import type { PaneLayout } from "./WorkbenchSplit"

/** The source of the editor's notices in the workbench's notice channel. */
const EDITOR_NOTICE = "editor"

/** Refusals show in the workbench's notice. */
export interface WorkbenchEditorActions {
  /** `line` is 1-based, `column` a 0-based UTF-8 byte offset. `focus` also shows Neovim in place of the rendered pane. */
  reveal: (path: string, line: number, column?: number, options?: { focus?: boolean }) => void
  /** False while the session is not open, the notice then says `refusal`. */
  send: (command: NeovimCommand, refusal: string) => boolean
  /** Show Neovim and type into it. */
  focus: () => void
}

export interface WorkbenchPane {
  layout: PaneLayout
  /** Null while Neovim is not enabled. */
  editor: WorkbenchEditorActions | null
  /** False while Neovim shows in its place. */
  isShown: boolean
  saveUnsaved: WorkbenchEditor["saveUnsaved"]
  comments: WorkbenchComments
}

/** The chat that takes the comments on the workbench's files. */
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit"> {
  /** Their key in `commentStore`: the chat's, whichever of its threads shows. */
  recipient: string
  /** Asks a fork of the chat's thread, answered at the passage. */
  renderAsk: (props: AskProps) => ReactNode
}

interface WorkbenchProject {
  /** The project folder, the key of the project's chat. */
  folder: string
  /** The root file, null when none was found. */
  root: string | null
}

export interface WorkbenchProps extends WorkbenchChatProps {
  /** Absolute disk path of the shown file. A new one switches Neovim's buffer. */
  path: string
  /** Its files share the chat of its folder. Without one the chat belongs to the shown file. */
  project?: WorkbenchProject
  /** `path` should follow: Neovim shows another file (`:bnext`), or another one could not open. */
  onPathChange: (path: string) => void
  /** Without Neovim in view the pane ends the `open_file` measurement once it has drawn. */
  renderPane: (pane: WorkbenchPane) => ReactNode
  /** What the document says of itself, e.g. its build. */
  status?: ReactNode
  /** What is rarely needed, unfolded on demand. `editor` is null while Neovim is off. */
  tools: (editor: WorkbenchEditorActions | null) => ReactNode
  notices: WorkbenchNoticeChannel
  /** A `:w` stored `text` as the file at `path`. */
  onSaved?: (text: string, path: string) => void
  /** Fence language of the lines `<leader>a` quotes into the chat. */
  quoteLanguage: string
  /** `<leader>v` in a `.tex` buffer, `line` 1-based. Resolve true when the rendered pane moved there, to bring it into view. */
  onForwardSearch?: (path: string, line: number) => Promise<boolean>
}

/**
 * One file, or the files of one LaTeX project: the rendered pane or Neovim in the center, the chat on the right. It opens on the rendered pane with the chat.
 * The chat is linked to the project folder, else to the file.
 */
export function Workbench({ path, project, onPathChange, renderPane, status, tools, notices, onSaved, quoteLanguage, onForwardSearch, originThread, ...chatProps }: WorkbenchProps) {
  const neovim = useNeovimSetting()
  useTabWorkingDirectory(project?.folder ?? dirName(path))
  const documentKey = project?.folder ?? path
  const [view, setView] = useDocumentView(documentKey)
  const chatPanel = useDocumentChatPanel(documentKey)
  const chat = useWorkbenchChat(
    documentKey,
    (cwd) => (project ? projectLead(project.folder, project.root, cwd) : fileLead(path, cwd)),
    { ...chatProps, originThread },
    chatPanel,
  )
  const { notice, report } = notices

  const editor = useWorkbenchEditor({
    path,
    enabled: neovim.enabled,
    onPathChange,
    onSaved,
    onClose: () => setView("render"),
    onSelection: (selection) => chat.quote(quoteSelection(selection, quoteLanguage)),
    onForwardSearch: onForwardSearch && ((target, line) => void onForwardSearch(target, line).then((moved) => {
      if (moved) setView("render")
    })),
    onNotice: (text) => report(EDITOR_NOTICE, text),
  })
  const { content, loadError } = editor
  useSavesOnMove(path, () => editor.saveAll().then(() => true, (cause: unknown) => {
    report(EDITOR_NOTICE, errorMessage(cause, "The text could not be saved, so the document stays open"))
    return false
  }))

  // Neovim and the pane each mark themselves once drawn
  useFileOpening(path, false, loadError !== null)

  const focusEditor = () => {
    // Out of view it takes no focus
    flushSync(() => setView("editor"))
    editor.terminal?.focus()
  }
  const actions: WorkbenchEditorActions | null = neovim.enabled ? {
    reveal: (target, line, column, { focus = false } = {}) => {
      editor.reveal(target, line, column)
      if (focus) focusEditor()
    },
    send: editor.send,
    focus: focusEditor,
  } : null

  return (
    <DocumentFrame
      view={view}
      onViewChange={(next) => next === "editor" ? focusEditor() : setView(next)}
      renderName="PDF"
      editor={neovim.enabled ? (loadError ? <EditorNote>{LOAD_MESSAGES[loadError]}</EditorNote>
        : content === null ? <EditorNote>Loading…</EditorNote>
        : <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} className={EDITOR_PAGE} />) : null}
      renderPane={(layout) => renderPane({
        layout,
        editor: actions,
        isShown: view === "render" || !neovim.enabled,
        saveUnsaved: editor.saveUnsaved,
        comments: { recipient: `document:${documentKey}`, submit: chat.submit, renderAsk: (ask) => <ThreadAsk {...ask} open={forkOf(chat.threadId)} /> },
      })}
      chat={chat}
      chatPanel={chatPanel}
      modelProps={chatProps.modelProps}
      status={(status || notice) && <>
        {status}
        {notice && <WorkbenchNotice>{notice}</WorkbenchNotice>}
      </>}
      tools={tools(actions)}
    />
  )
}
