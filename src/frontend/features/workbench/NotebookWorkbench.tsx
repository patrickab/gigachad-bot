// A notebook in the workbench: the notebook view, or a Neovim buffer of its percent text, and the chat beside it.
"use client"

import { useEffect, useEffectEvent, useState, useSyncExternalStore } from "react"
import { flushSync } from "react-dom"
import { useTabWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { NeovimEditor, NeovimStopped, useNeovimTerminal } from "@/features/editor/NeovimEditor"
import { useNeovimInEditor, useSavesOnMove } from "@/features/editor/openDocuments"
import { NotebookDocument } from "@/features/notebook/NotebookDocument"
import { createNotebookTextStore } from "@/features/notebook/notebookTextStore"
import { useEditorPath } from "@/hooks/useEditorPath"
import { baseName, dirName, extOf } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { fileLead } from "@/lib/workbenchLead"
import { EDITOR_PAGE, NOTEBOOK_PAGE } from "@/components/ui/pages"
import { quoteSelection } from "./quote"
import { DocumentFrame, useDocumentChatPanel, useDocumentView } from "./DocumentFrame"
import { useWorkbenchChat, type WorkbenchChatProps } from "./WorkbenchChat"
import { EditorNote, WorkbenchNotice } from "./WorkbenchNotes"
import { useWorkbenchNotice } from "./useWorkbenchNotice"

/** `path` is the Neovim buffer's, e.g. `<notebook>.ipynb.py`. */
function quoteLanguage(path: string): string {
  const extension = extOf(path)
  return extension === "py" ? "python" : extension
}

type NotebookWorkbenchProps = WorkbenchChatProps & { path: string; tabId: string }

/**
 * The notebook stays the source of truth: Neovim's buffer of its percent text is never on disk, `:w` applies it.
 * `:q` shows the cells and leaves a button in the editor that opens a fresh buffer.
 */
export function NotebookWorkbench({ path, tabId, ...chatProps }: NotebookWorkbenchProps) {
  const isNeovimOn = useNeovimInEditor(path)
  useTabWorkingDirectory(dirName(path))
  const editor = useEditorPath(path)
  const sessionKey = `${tabId}:${editor.generation}`
  const [view, setView] = useDocumentView(sessionKey)
  const chatPanel = useDocumentChatPanel(sessionKey)
  const chat = useWorkbenchChat(path, (cwd) => fileLead(path, cwd), chatProps, chatPanel)
  // One text store per session, so another notebook opened in the tab never starts its session with the previous notebook's text
  const [held, setHeld] = useState(() => ({ key: sessionKey, store: createNotebookTextStore() }))
  if (held.key !== sessionKey) setHeld({ key: sessionKey, store: createNotebookTextStore() })
  const textStore = held.store
  const textState = useSyncExternalStore(textStore.subscribe, textStore.state, textStore.state)
  // The session `:q` closed: another notebook opened in the tab is a new key, so it opens Neovim again
  const [closedKey, setClosedKey] = useState<string | null>(null)
  const closed = closedKey === sessionKey
  // The render that renews the store still reads the previous one, it never opens the new key's session on that text
  const open = held.key === sessionKey && isNeovimOn && !closed && textState !== null

  const buffer = open ? { key: sessionKey, path: editor.path + textState.extension, filename: baseName(editor.path) + textState.extension, content: textState.text, notebook: true } : null
  const session = useNeovimTerminal(
    buffer,
    (edited) => textStore.save(edited),
    () => { setClosedKey(sessionKey); setView("render") },
    {
      askKeymap: true,
      on: {
        selection: (selection) => chat.quote(quoteSelection({ ...selection, path }, quoteLanguage(selection.path))),
        run_cell: ({ line }) => textStore.runAt(line),
      },
    },
  )

  const { notice, report } = useWorkbenchNotice()
  useSavesOnMove(path, async () => {
    try {
      if (buffer) await session.saveUnsaved(buffer.path)
      report("editor", null)
      return true
    } catch (cause) {
      // The closed notebook offers the text to copy, staying open would only trap it
      if (textStore.isHoldingTextOfGoneFile()) return true
      report("editor", errorMessage(cause, "The text could not be saved, so the notebook stays open"))
      return false
    }
  })

  const push = useEffectEvent((text: string) => {
    if (buffer) session.send({ type: "set_content", content: text, path: buffer.path })
  })
  // Followed while bound, Neovim open or not, so a session opens on the current text
  const bound = textState !== null
  useEffect(() => (bound ? textStore.follow((text) => push(text)) : undefined), [textStore, bound])

  return (
    <DocumentFrame
      view={view}
      onViewChange={(next) => {
        // Out of view Neovim takes no focus
        flushSync(() => setView(next))
        if (next === "editor") session.terminal?.focus()
      }}
      renderName="Notebook"
      editor={!isNeovimOn ? null
        : closed ? <div className={cn("relative min-h-0 flex-1", EDITOR_PAGE)}><NeovimStopped action="Start Neovim" onAction={() => setClosedKey(null)} /></div>
        : textState === null ? <EditorNote>Loading…</EditorNote>
        : <NeovimEditor terminal={session.terminal} status={session.status} onRestart={session.restart} className={EDITOR_PAGE} />}
      renderPane={(layout) => (
        <div className="flex h-full justify-center" style={{ paddingTop: layout.top, paddingBottom: layout.bottom }}>
          <div className={cn("relative h-full", NOTEBOOK_PAGE)} style={{ width: layout.width }}>
            <NotebookDocument editor={editor} tabId={tabId} textStore={textStore} />
          </div>
        </div>
      )}
      status={notice && <WorkbenchNotice>{notice}</WorkbenchNotice>}
      chat={chat}
      chatPanel={chatPanel}
      modelProps={chatProps.modelProps}
    />
  )
}
