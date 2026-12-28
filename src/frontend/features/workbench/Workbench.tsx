// The desktop workbench for one file or LaTeX project: Neovim, the rendered pane the owner draws and the chat drawer.
"use client"

import { useEffect, type ReactNode } from "react"
import { flushSync } from "react-dom"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { dirName } from "@/lib/paths"
import { cancelInteraction, interactionPainted } from "@/lib/perf"
import { cn } from "@/lib/utils"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import type { AskProps } from "@/components/content/passages/Passages"
import { forkOf, ThreadAsk } from "@/features/pi/ThreadAsk"
import { NeovimEditor } from "@/features/editor/NeovimEditor"
import { LOAD_MESSAGES } from "@/features/editor/FilePanel"
import type { NeovimCommand } from "@/features/editor/neovimProtocol"
import { fileLead, projectLead } from "@/lib/workbenchLead"
import { EDITOR_PAGE, FRAMED_PAGE } from "@/components/ui/pages"
import { quoteSelection } from "./quote"
import { useWorkbenchSnap } from "./snapWorkbenchView"
import { WorkbenchChat, WorkbenchMainChat, useWorkbenchChat, type WorkbenchChatProps, type WorkbenchChatState } from "./WorkbenchChat"
import { useWorkbenchEditor, type WorkbenchEditor } from "@/features/editor/useWorkbenchEditor"
import type { WorkbenchNoticeChannel } from "./useWorkbenchNotice"
import { EditorNote, WorkbenchFrame, WorkbenchNotice } from "./WorkbenchFrame"
import { useWorkbenchView, type PaneLayout } from "./WorkbenchSplit"

/** The source of the editor's notices in the workbench's notice channel. */
const EDITOR_NOTICE = "editor"

/** Refusals show in the workbench's notice. */
export interface WorkbenchEditorActions {
  /** `line` is 1-based, `column` a 0-based UTF-8 byte offset. `focus` also brings Neovim's page back when the view hides it. */
  reveal: (path: string, line: number, column?: number, options?: { focus?: boolean }) => void
  /** False while the session is not open, the notice then says `refusal`. */
  send: (command: NeovimCommand, refusal: string) => boolean
  focus: () => void
}

export interface WorkbenchPane {
  layout: PaneLayout
  /** The text Neovim and the disk last agreed on. Null while loading or after a failed load. */
  text: string | null
  /** Neovim's text of the shown file while it has unsaved edits, null otherwise. Markdown files only. */
  unsaved: string | null
  /** Put the edit from `base` to `next` into Neovim's buffer, unsaved. False while Neovim takes none. */
  editUnsaved: (next: string, base: string) => boolean
  loadError: string | null
  /** Read the file at `path` again into `text`. Never rejects. */
  refresh: (path: string) => Promise<void>
  /** Null while Neovim is not enabled. */
  editor: WorkbenchEditorActions | null
  showPassage: WorkbenchEditor["showPassage"]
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
  /** `:q` in Neovim. */
  onClose: () => void
  renderPane: (pane: WorkbenchPane) => ReactNode
  /** The pane's content comes after the text, e.g. a built PDF: without Neovim in view the pane ends `open_file` itself. */
  isPaneDrawnLater?: boolean
  /** Shown in the `workbenchStatus` top-bar slot after the view switch. */
  status?: ReactNode
  /** Controls in the top bar's `center` slot, given what they may do to Neovim. Only while Neovim is enabled. */
  center?: (editor: WorkbenchEditorActions) => ReactNode
  notices: WorkbenchNoticeChannel
  /** A `:w` stored `text` as the file at `path`. */
  onSaved?: (text: string, path: string) => void
  /** Fence language of the lines `<leader>a` quotes into the chat. */
  quoteLanguage: string
  /** `<leader>v` in a `.tex` buffer, `line` 1-based. Resolve true when the rendered pane moved there, to bring it into view. */
  onForwardSearch?: (path: string, line: number) => Promise<boolean>
}

/**
 * One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat in a drawer.
 * The chat is linked to the project folder, else to the file.
 */
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, center, notices, onSaved, quoteLanguage, onForwardSearch, originThread, isPaneDrawnLater = false, ...chatProps }: WorkbenchProps) {
  const neovim = useNeovimSetting()
  useTabWorkingDirectory(project?.folder ?? dirName(path))
  const snap = useWorkbenchSnap()
  const chat = useWorkbenchChat(project?.folder ?? path, (cwd) => (project ? projectLead(project.folder, project.root, cwd) : fileLead(path, cwd)), {
    ...chatProps,
    chatSessionId: chatProps.chatSessionId ?? originThread,
    drawerOpen: chatProps.drawerOpen || snap.isFramed,
  })
  const [view, setView, show] = useWorkbenchView(snap.isFramed)
  const { notice, report } = notices

  const editor = useWorkbenchEditor({
    path,
    enabled: neovim.enabled,
    onPathChange,
    onSaved,
    onClose,
    onSelection: (selection) => chat.quote(quoteSelection(selection, quoteLanguage)),
    onForwardSearch: onForwardSearch && ((target, line) => void onForwardSearch(target, line).then((moved) => {
      if (moved) show("render")
    })),
    onNotice: (text) => report(EDITOR_NOTICE, text),
  })
  const { content, loadError } = editor

  // A Neovim page in view marks itself once it has drawn
  const isNeovimInView = neovim.enabled && view !== "render"
  const isTextShown = content !== null && !isNeovimInView && !isPaneDrawnLater
  useEffect(() => {
    if (loadError) cancelInteraction("open_file")
    else if (isTextShown) interactionPainted("open_file", "shown", { key: path })
  }, [loadError, isTextShown, path])

  const actions: WorkbenchEditorActions | null = neovim.enabled ? {
    reveal: (target, line, column, { focus = false } = {}) => {
      editor.reveal(target, line, column)
      if (!focus) return
      // A page the view brings back takes focus only once it is laid out
      flushSync(() => show("editor"))
      editor.terminal?.focus()
    },
    send: editor.send,
    focus: () => editor.terminal?.focus(),
  } : null

  return (
    <WorkbenchFrame
      view={view}
      onViewChange={setView}
      editor={loadError ? <EditorNote>{LOAD_MESSAGES[loadError]}</EditorNote>
        : content === null ? <EditorNote>Loading…</EditorNote>
        : !neovim.enabled ? <EditorNote>Neovim is not enabled.</EditorNote>
        : <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} className={cn(EDITOR_PAGE, snap.isFramed && FRAMED_PAGE)} />}
      renderPane={(layout) => renderPane({
        layout,
        text: editor.shownText,
        unsaved: editor.unsavedText,
        editUnsaved: editor.editUnsaved,
        loadError: loadError ? LOAD_MESSAGES[loadError] : null,
        refresh: editor.refresh,
        editor: actions,
        showPassage: editor.showPassage,
        saveUnsaved: editor.saveUnsaved,
        comments: { recipient: `document:${project?.folder ?? path}`, submit: chat.submit, renderAsk: (ask) => <ThreadAsk {...ask} open={forkOf(chat.threadId)} /> },
      })}
      snap={snap}
      chat={snap.isFramed ? <WorkbenchMainChat state={chat} modelProps={chatProps.modelProps} /> : <WorkbenchChat state={chat} {...chatProps} />}
      status={(status || notice) && <>
        {status}
        {notice && <WorkbenchNotice>{notice}</WorkbenchNotice>}
      </>}
      center={actions ? center?.(actions) : undefined}
    />
  )
}
