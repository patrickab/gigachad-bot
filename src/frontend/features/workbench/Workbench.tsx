// The desktop workbench for one file or LaTeX project: Neovim, the rendered pane the owner draws and the chat.
"use client"

import type { ReactNode } from "react"
import { flushSync } from "react-dom"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { baseName, dirName } from "@/lib/paths"
import { useFileOpening } from "@/hooks/useFileOpening"
import { cn, errorMessage } from "@/lib/utils"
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
import { revealed, withEditor, type DocumentPart } from "./arrangement"
import { WorkbenchChat, useWorkbenchChat, type WorkbenchChatProps, type WorkbenchChatState } from "./WorkbenchChat"
import { useSavesOnMove } from "@/features/editor/openDocuments"
import { useWorkbenchEditor, type WorkbenchEditor } from "@/features/editor/useWorkbenchEditor"
import type { WorkbenchNoticeChannel } from "./useWorkbenchNotice"
import { EditorNote, WorkbenchFrame, WorkbenchNotice } from "./WorkbenchFrame"
import { useFramedView, type PaneLayout } from "./WorkbenchSplit"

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
  /** `:q` in the document's window. In the tab it closes the editor only. */
  onClose: () => void
  renderPane: (pane: WorkbenchPane) => ReactNode
  /** The pane's content comes after the text, e.g. a built PDF: without Neovim in view the pane ends `open_file` itself. */
  isPaneDrawnLater?: boolean
  /** What the document says of itself, e.g. its build. */
  status?: ReactNode
  /** Controls shown with the editor, given what they may do to Neovim. Only while Neovim is enabled. */
  editorActions?: (editor: WorkbenchEditorActions) => ReactNode
  notices: WorkbenchNoticeChannel
  /** A `:w` stored `text` as the file at `path`. */
  onSaved?: (text: string, path: string) => void
  /** Fence language of the lines `<leader>a` quotes into the chat. */
  quoteLanguage: string
  /** `<leader>v` in a `.tex` buffer, `line` 1-based. Resolve true when the rendered pane moved there, to bring it into view. */
  onForwardSearch?: (path: string, line: number) => Promise<boolean>
}

/**
 * One file, or the files of one LaTeX project: Neovim, the rendered pane and the chat, placed by `places`.
 * The chat is linked to the project folder, else to the file.
 */
export function Workbench({ path, project, onPathChange, onClose, renderPane, status, editorActions, notices, onSaved, quoteLanguage, onForwardSearch, originThread, isPaneDrawnLater = false, ...chatProps }: WorkbenchProps) {
  const neovim = useNeovimSetting()
  useTabWorkingDirectory(project?.folder ?? dirName(path))
  const snap = useWorkbenchSnap()
  const chat = useWorkbenchChat(project?.folder ?? path, (cwd) => (project ? projectLead(project.folder, project.root, cwd) : fileLead(path, cwd)), {
    ...chatProps,
    originThread,
  })
  const { places } = chatProps
  const [framedView, setFramedView] = useFramedView()
  const show = (part: DocumentPart) => snap.isFramed ? setFramedView(part) : places.arrange((from) => revealed(part, from))
  const { notice, report } = notices

  const editor = useWorkbenchEditor({
    path,
    enabled: neovim.enabled,
    onPathChange,
    onSaved,
    onClose: snap.isFramed ? onClose : () => places.arrange((from) => withEditor(false, from)),
    onSelection: (selection) => chat.quote(quoteSelection(selection, quoteLanguage)),
    onForwardSearch: onForwardSearch && ((target, line) => void onForwardSearch(target, line).then((moved) => {
      if (moved) show("render")
    })),
    onNotice: (text) => report(EDITOR_NOTICE, text),
  })
  const { content, loadError } = editor
  useSavesOnMove(path, () => editor.saveAll().then(() => true, (cause: unknown) => {
    report(EDITOR_NOTICE, errorMessage(cause, "The text could not be saved, so the document stays open"))
    return false
  }))

  // A Neovim page in view marks itself once it has drawn
  const isNeovimInView = neovim.enabled && (snap.isFramed ? framedView === "editor" : places.arrangement.isEditorOpen)
  const isTextShown = content !== null && !isNeovimInView && !isPaneDrawnLater
  useFileOpening(path, isTextShown, loadError !== null)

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
      places={places}
      framedView={framedView}
      onFramedViewChange={setFramedView}
      title={baseName(path)}
      editor={neovim.enabled ? (layout) => loadError ? <EditorNote>{LOAD_MESSAGES[loadError]}</EditorNote>
        : content === null ? <EditorNote>Loading…</EditorNote>
        : <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} className={cn(EDITOR_PAGE, layout.isFramed && FRAMED_PAGE)} /> : null}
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
      renderChat={(place) => <WorkbenchChat state={chat} place={place} modelProps={chatProps.modelProps} />}
      status={(status || notice) && <>
        {status}
        {notice && <WorkbenchNotice>{notice}</WorkbenchNotice>}
      </>}
      editorActions={actions ? editorActions?.(actions) : undefined}
    />
  )
}
