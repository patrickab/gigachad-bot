// What the file panel shows for an opened file, by its type, and `FilePreview`, a read-only look at any file.
// - Loaded on demand by ./FilePanel and the thread view: a static import would pull Neovim and the notebook code into the start page
// - A notebook's controls go into the panel's header through a top bar slot scope of its own, never into the tab's top bar
// Works with ./FilePanel, ./NeovimEditor, ./RawFileView and features/notebook.
"use client"

import { useEffect, useEffectEvent, useMemo, useState } from "react"
import { PanelsTopLeft, PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { useTabId } from "@/contexts/TabContext"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import { TEXT_CODEC, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { PlotElement } from "@/components/content/PlotElement"
import { fileContentOf } from "@/lib/domain/fileContent"
import { useWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { extOf, isInside, isNotebookPath, kindOf, relativeIn, shortPath } from "@/lib/paths"
import { fenceCode } from "@gigachad/chat-ui"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { NotebookDocument, useEditorPath } from "@/features/notebook/NotebookDocument"
import { createNotebookTextStore } from "@/features/notebook/notebookTextStore"
import { opensInWorkbench } from "@/lib/domain/workbench"
import { errorMessage } from "@/lib/utils"
import { cancelInteraction, interactionPainted } from "@/lib/perf"
import { FilePanel, LOAD_MESSAGES, useOpenInWorkbench } from "./FilePanel"
import { NeovimEditor } from "./NeovimEditor"
import { RawFileView } from "./RawFileView"
import { fileView } from "./snapViews"
import { useWorkbenchEditor } from "./useWorkbenchEditor"

/** Markdown renders as itself, any other text as a code block highlighted by its extension. */
function asMarkdown(path: string, content: string): string {
  return kindOf(path) === "markdown" ? content : fenceCode(extOf(path), content)
}

/** `path` as the panel names it: relative to the tab's working directory when inside it, else with `~` for the home directory. */
function useFileLabel(path: string): string {
  const workingDirectory = useWorkingDirectory(useTabId())
  const isInWorkingDirectory = workingDirectory !== undefined && isInside(path, workingDirectory)
  return isInWorkingDirectory ? relativeIn(workingDirectory, path) : shortPath(path)
}

export interface RootFileViewProps {
  path: string
  at: { line: number } | null
  /** Neovim shows another of its buffers, or goes back to the shown one when a file did not open. */
  onPathChange: (path: string) => void
  onClose: () => void
}

/** Show `path` (absolute, inside a file root): image and PDF as such, text in Neovim (setting on) or read-only. */
export function RootFileView(props: RootFileViewProps) {
  const label = useFileLabel(props.path)
  const kind = kindOf(props.path)
  if (kind === "image" || kind === "pdf") return <FilePanel label={label} onClose={props.onClose} actions={<FloatFileButton path={props.path} onFloat={props.onClose} />}><RawFileView path={props.path} kind={kind} /></FilePanel>
  if (isNotebookPath(props.path)) return <NotebookFileView path={props.path} label={label} onClose={props.onClose} />
  return <TextFileView {...props} label={label} />
}

function FloatFileButton({ path, onFloat }: { path: string; onFloat: () => void }) {
  return <IconButton icon={PictureInPicture2} label="Float file" className="h-6 w-6" onClick={() => { onFloat(); openSnapView(fileView, { path, projectSlug: null }) }} />
}

// The preview never saves
const refuseWrite = () => Promise.reject(new Error("A file preview is read-only"))

/**
 * `path` to look at, never to edit: image and PDF as such, plots as figures, HTML as an isolated page, other text rendered; follows the file.
 *
 * - `onShown` is called once the content shows, or the file could not be read
 */
export function FilePreview({ path, title, onShown }: { path: string; title: string; onShown?: () => void }) {
  const kind = kindOf(path)
  return kind === "image" || kind === "pdf" ? <RawFileView path={path} kind={kind} onShown={onShown} onLoadFailed={onShown} /> : <TextPreview path={path} title={title} onShown={onShown} />
}

function TextPreview({ path, title, onShown }: { path: string; title: string; onShown?: () => void }) {
  const { value, loadError, reload } = useRootFileDocument({ path, codec: TEXT_CODEC, write: refuseWrite, blankWhenMissing: false })
  useEffect(() => { void reload() }, [reload])
  const content = useMemo(() => value === null ? null : fileContentOf(path, value), [path, value])
  const isTextRead = content !== null
  useEffect(() => {
    if (loadError) cancelInteraction("open_file")
    else if (isTextRead) interactionPainted("open_file", "shown", { key: path })
    if (loadError || isTextRead) onShown?.()
  }, [loadError, isTextRead, path, onShown])
  if (value === null || content === null) return <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{loadError ? LOAD_MESSAGES[loadError] : "Loading…"}</div>
  if (content.kind === "html") return <HtmlFrame html={value} title={title} isFilling />
  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4">
      {content.kind === "plot" ? <PlotElement figure={content.figure} /> : <LaTeXMarkdown outline content={asMarkdown(path, value)} />}
    </div>
  )
}

/** Notebook: the app's notebook editor, without Neovim, its controls in the panel's header. */
function NotebookFileView({ path, label, onClose }: { path: string; label: string; onClose: () => void }) {
  const editor = useEditorPath(path)
  const [textStore] = useState(createNotebookTextStore)
  const tabId = useTabId()
  if (tabId === null) throw new Error("A notebook opens only inside a tab")
  return (
    <TopBarSlotProvider>
      <FilePanel
        label={label}
        onClose={onClose}
        actions={<TopBarSlot name="center">{(ref) => <div ref={ref} className="flex min-w-0 max-w-2/3" />}</TopBarSlot>}
      >
        <NotebookDocument editor={editor} tabId={tabId} textStore={textStore} />
      </FilePanel>
    </TopBarSlotProvider>
  )
}

/** Text file: in Neovim `:w` saves the buffer in place and `:q` closes the panel, `at` puts the cursor on its line, `path` changes switch Neovim's buffer. */
function TextFileView({ path, at, onPathChange, onClose, label }: RootFileViewProps & { label: string }) {
  const neovim = useNeovimSetting()
  const [notice, setNotice] = useState<string | null>(null)
  const editor = useWorkbenchEditor({ path, enabled: neovim.enabled, onPathChange, onClose, onNotice: setNotice })
  const revealLine = useEffectEvent((line: number) => editor.reveal(path, line))
  // Once the session takes commands (its terminal is set)
  const { terminal } = editor
  const openInWorkbench = useOpenInWorkbench()
  // The workbench reads the stored file, and closing the panel ends the session with every file opened in it
  const moveToWorkbench = async () => {
    try {
      await editor.saveAll()
    } catch (cause) {
      setNotice(errorMessage(cause, "Could not save the file"))
      return
    }
    onClose()
    openInWorkbench?.(path)
  }
  useEffect(() => {
    if (terminal && at) revealLine(at.line)
  }, [terminal, at])
  // Neovim marks itself once it has drawn
  const isTextShown = !neovim.enabled && editor.content !== null
  useEffect(() => {
    if (editor.loadError) cancelInteraction("open_file")
    else if (isTextShown) interactionPainted("open_file", "shown", { key: path })
  }, [editor.loadError, isTextShown, path])

  return (
    <FilePanel
      label={label}
      onClose={onClose}
      actions={openInWorkbench && terminal && opensInWorkbench(path) && <IconButton icon={PanelsTopLeft} label="Open in workbench" className="h-6 w-6" onClick={() => void moveToWorkbench()} />}
    >
      <ErrorText className="px-4 pb-1">{notice}</ErrorText>
      {editor.loadError ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{LOAD_MESSAGES[editor.loadError]}</div>
      ) : editor.content === null ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">Loading…</div>
      ) : neovim.enabled ? (
        <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} />
      ) : (
        <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4">
          <LaTeXMarkdown outline content={asMarkdown(path, editor.content)} />
        </div>
      )}
    </FilePanel>
  )
}
