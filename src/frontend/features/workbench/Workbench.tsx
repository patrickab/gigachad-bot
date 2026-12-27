// The desktop workbench frame for one file or LaTeX project: Neovim, the rendered pane the owner draws and the Pi chat drawer.
// - Every open file follows its file on disk; the backend merges outside changes into unsaved edits
// - The chat is keyed by the project folder, else the file; its lead (`lib/workbenchLead`) names the project or the file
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
import { EDITOR_PAGE, FRAMED_PAGE } from "./pages"
import { quoteSelection } from "./quote"
import { useWorkbenchSnap } from "./snapWorkbenchView"
import { WorkbenchChat, WorkbenchMainChat, useWorkbenchChat, type WorkbenchChatProps, type WorkbenchChatState } from "./WorkbenchChat"
import { useWorkbenchEditor, type WorkbenchEditor } from "@/features/editor/useWorkbenchEditor"
import type { WorkbenchNoticeChannel } from "./useWorkbenchNotice"
import { EditorNote, WorkbenchFrame, WorkbenchNotice } from "./WorkbenchFrame"
import { useWorkbenchView, type PaneLayout } from "./WorkbenchSplit"

/** The source of the editor's notices in the workbench's notice channel. */
const EDITOR_NOTICE = "editor"

/** What the rendered pane and the `center` controls may do to Neovim. Refusals show in the workbench's notice. */
export interface WorkbenchEditorActions {
  /** Put Neovim's cursor on 1-based `line` and 0-based UTF-8 byte `column` (0 without one) of the file at `path`, switching buffers when it shows another file. `focus` also brings Neovim's page back when the view hides it and focuses Neovim. */
  reveal: (path: string, line: number, column?: number, options?: { focus?: boolean }) => void
  /** Hand `command` to Neovim. False while the session is not open, the notice then says `refusal`. */
  send: (command: NeovimCommand, refusal: string) => boolean
  focus: () => void
}

/** What the rendered pane draws from: where it sits, the synced text, why it could not load, and what it may do to Neovim. */
export interface WorkbenchPane {
  layout: PaneLayout
  /** The text Neovim and the disk last agreed on for the shown file: the loaded file, then every save and every agent edit. Null while loading or after a failed load. */
  text: string | null
  /** Neovim's text of the shown file while it has unsaved edits, null otherwise. Markdown files only. */
  unsaved: string | null
  /** Put the edit from `base` to `next` into Neovim's buffer, unsaved. False while Neovim takes none. */
  editUnsaved: (next: string, base: string) => boolean
  /** Why the file could not load, null otherwise. */
  loadError: string | null
  /** Read the file at `path` again, `text` then holds what the disk does. Never rejects. */
  refresh: (path: string) => Promise<void>
  /** Null while Neovim is not enabled. */
  editor: WorkbenchEditorActions | null
  showPassage: WorkbenchEditor["showPassage"]
  saveUnsaved: WorkbenchEditor["saveUnsaved"]
  comments: WorkbenchComments
}

/** Where the comments on the workbench's files go: its chat. */
export interface WorkbenchComments extends Pick<WorkbenchChatState, "submit"> {
  /** Their key in `commentStore`: the chat's, whichever of its threads shows. */
  recipient: string
  /** Asks a fork of the chat's thread, answered at the passage. */
  renderAsk: (props: AskProps) => ReactNode
}

/** The LaTeX project a workbench's files belong to. */
interface WorkbenchProject {
  /** The project folder, the key of the project's chat. */
  folder: string
  /** The root file, null when none was found. */
  root: string | null
}

export interface WorkbenchProps extends WorkbenchChatProps {
  /** Absolute disk path of the shown file. The first path starts Neovim, a later one switches its buffer, so one workbench can walk the files of a project. */
  path: string
  /** The project every file of the workbench belongs to: its folder's chat is shared by them all. Without one the chat belongs to the shown file. */
  project?: WorkbenchProject
  /** Neovim shows another file than `path` (`:bnext`), `path` should follow. Also asks to go back to the shown file when another one could not open. */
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
  /** The notice channel the owner reports into, the editor reports there too. */
  notices: WorkbenchNoticeChannel
  /** A `:w` stored `text` as the file at `path`. */
  onSaved?: (text: string, path: string) => void
  /** Fence language of the lines `<leader>a` quotes into the chat. */
  quoteLanguage: string
  /** Normal-mode `<leader>v` in a `.tex` buffer asked for the rendered spot of 1-based `line` of the file at `path`. Resolves whether the rendered pane moved to it, the workbench then brings the pane back when the view hides it. */
  onForwardSearch?: (path: string, line: number) => Promise<boolean>
}

/**
 * One file, or the files of one LaTeX project, as an Overleaf-like workspace: Neovim on the left, the rendered file in the middle, the Pi chat in a drawer on the right.
 *
 * - Every open file follows its file on disk, whoever writes it (the chat, another agent, a terminal, another device): a change is read and handed to Neovim, the backend merges it into unsaved edits
 * - Visual-mode `<leader>a` in Neovim quotes the selected lines into the chat draft, opening the drawer if it is closed
 * - Normal-mode `<leader>v` in a `.tex` buffer goes to `onForwardSearch` with its file and cursor line
 * - The chat's session is linked to the project folder, else to the file. The backend picks its folder, its first message names the project (`Project: <folder>, root: <root>`) or the file (`File: <path>`)
 * - A pasted image is stored in `imgs/` next to the shown file and pasted as its reference, Ctrl+Shift+V fills an `example-image` placeholder on the cursor line with it
 * - The top bar's status renders into its `workbenchStatus` slot, `center` into its `center` slot while Neovim is enabled
 * - Its document can leave the tab for a window or panel (`snapWorkbenchView`), the chat then fills the tab
 * - Until the item shows a chat of its own, its chat is the one the document was opened from (`originThread`), attached once the drawer opens or the document leaves the tab
 * - One notice in the status says why the latest thing beside the editor did not work, the owner's and the editor's alike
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
