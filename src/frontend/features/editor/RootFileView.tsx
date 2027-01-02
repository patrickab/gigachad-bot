// What the file panel shows for an opened file, by its type, canvases and plots drawn, and a read-only preview of any file.
// Import it on demand: it brings Neovim and the notebook code with it.
"use client"

import { useEffect, useEffectEvent, useMemo, useState, type ReactElement } from "react"
import { PanelsTopLeft, PictureInPicture2 } from "lucide-react"
import { IconButton } from "@/components/ui/IconButton"
import { openSnapView } from "@/components/ui/snap-view/defineSnapView"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { useTabId } from "@/contexts/TabContext"
import { HtmlFrame } from "@/components/content/HtmlFrame"
import { useFileOpening } from "@/hooks/useFileOpening"
import { TEXT_CODEC, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { PlotElement } from "@/components/content/PlotElement"
import { fileContentOf, isHtmlPath } from "@/lib/domain/fileContent"
import { KeyScope } from "@/contexts/KeyScope"
import { useWorkingDirectory } from "@/contexts/tabWorkingDirectory"
import { extOf, isInside, kindOf, relativeIn, shortPath } from "@/lib/paths"
import { fenceCode } from "@gigachad/chat-ui"
import { TopBarSlot, TopBarSlotProvider } from "@/components/ui/top-bar/TopBarSlots"
import { NotebookDocument } from "@/features/notebook/NotebookDocument"
import { createNotebookTextStore } from "@/features/notebook/notebookTextStore"
import { useEditorPath } from "@/hooks/useEditorPath"
import { opensInWorkbench } from "@/lib/domain/workbench"
import { errorMessage } from "@/lib/utils"
import { FilePanel, LOAD_MESSAGES, useOpenFile, useOpenInWorkbench } from "./FilePanel"
import { LazyDocumentEditor } from "./LazyDocumentEditor"
import { MarkdownEditor } from "./MarkdownEditor"
import { NeovimEditor } from "./NeovimEditor"
import { useLeaveOnceSaved, useNeovimInEditor, useSavesOnMove } from "./openDocuments"
import { RawFileView } from "./RawFileView"
import { fileView } from "./snapViews"
import { useWorkbenchEditor } from "./useWorkbenchEditor"

function asMarkdown(path: string, content: string): string {
  return kindOf(path) === "markdown" ? content : fenceCode(extOf(path), content)
}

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

/** Show the file at `path` (absolute, inside a file root). Canvases and plots open in their document editor, Markdown as a page to edit, other text in Neovim, or read-only where Neovim is off. */
export function RootFileView(props: RootFileViewProps): ReactElement {
  const label = useFileLabel(props.path)
  const kind = kindOf(props.path)
  switch (kind) {
    case "image": case "pdf": return <FilePanel label={label} onClose={props.onClose} actions={<FloatFileButton path={props.path} onFloat={props.onClose} />}><RawFileView path={props.path} kind={kind} /></FilePanel>
    case "notebook": return <NotebookFileView path={props.path} label={label} onClose={props.onClose} />
    case "canvas": case "plot": return <DrawnFileView {...props} label={label} />
    case "markdown": return <MarkdownFileView {...props} label={label} />
    // A diagram source is stored, never a file on disk
    case "architecture": case "text": return <TextFileView {...props} label={label} />
  }
}

function FloatFileButton({ path, onFloat }: { path: string; onFloat: () => void }) {
  return <IconButton icon={PictureInPicture2} label="Float file" className="h-6 w-6" onClick={() => { onFloat(); openSnapView(fileView, { path, projectSlug: null }) }} />
}

const refuseWrite = () => Promise.reject(new Error("A file preview is read-only"))

/** A read-only look at the file at `path`, following its changes. `onShown` is called once the content shows, or the file could not be read. */
export function FilePreview({ path, title, onShown }: { path: string; title: string; onShown?: () => void }) {
  const kind = kindOf(path)
  return kind === "image" || kind === "pdf" ? <RawFileView path={path} kind={kind} onShown={onShown} onLoadFailed={onShown} /> : <TextPreview path={path} title={title} onShown={onShown} />
}

function TextPreview({ path, title, onShown }: { path: string; title: string; onShown?: () => void }) {
  const { value, loadError } = useRootFileDocument({ path, codec: TEXT_CODEC, write: refuseWrite, blankWhenMissing: false })
  const isTextRead = value !== null
  useFileOpening(path, isTextRead, loadError !== null)
  useEffect(() => {
    if (loadError || isTextRead) onShown?.()
  }, [loadError, isTextRead, path, onShown])
  if (value === null) return <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{loadError ? LOAD_MESSAGES[loadError] : "Loading…"}</div>
  if (isHtmlPath(path)) return <HtmlFrame html={value} title={title} />
  return <ReadOnlyText path={path} text={value} />
}

/** A text file to read: a plot drawn, a notebook's cells and any other text rendered. */
function ReadOnlyText({ path, text }: { path: string; text: string }) {
  const content = useMemo(() => fileContentOf(path, text), [path, text])
  return (
    <div className="min-h-0 flex-1 overflow-y-auto px-6 py-4">
      {content.kind === "plot" ? <PlotElement figure={content.figure} />
        : content.kind === "notebook" ? <LaTeXMarkdown outline showsDataImages content={content.markdown} />
        : <LaTeXMarkdown outline content={asMarkdown(path, text)} />}
    </div>
  )
}

/** The notebook editor, its controls in the panel's header instead of the tab's top bar. */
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

/** A canvas or plot in its document editor, which saves by itself. */
function DrawnFileView({ path, onClose, label }: Pick<RootFileViewProps, "path" | "onClose"> & { label: string }) {
  // A plot's text edited in Neovim is unsaved until asked for
  const leaveOnceSaved = useLeaveOnceSaved(path)
  return (
    <FilePanel label={label} onClose={() => void leaveOnceSaved(onClose)}>
      {/* Its own scope: Escape and shortcuts pressed in the chat leave the file alone */}
      <KeyScope className="relative min-h-0 flex-1">
        <LazyDocumentEditor isFramed path={path} slug="" onClose={onClose} />
      </KeyScope>
    </FilePanel>
  )
}

function MarkdownFileView({ path, at, onClose, label }: Omit<RootFileViewProps, "onPathChange"> & { label: string }) {
  const openFile = useOpenFile()
  const openInWorkbench = useOpenInWorkbench()
  const leaveOnceSaved = useLeaveOnceSaved(path)
  const moveToWorkbench = () => {
    onClose()
    openInWorkbench?.(path)
  }
  return (
    <FilePanel
      label={label}
      onClose={() => void leaveOnceSaved(onClose)}
      actions={openInWorkbench && opensInWorkbench(path) && <IconButton icon={PanelsTopLeft} label="Open with its own chat" className="h-6 w-6" onClick={() => void leaveOnceSaved(moveToWorkbench)} />}
    >
      <MarkdownEditor path={path} projectSlug={null} onNavigate={openFile} at={at} />
    </FilePanel>
  )
}

function TextFileView({ path, at, onPathChange, onClose, label }: RootFileViewProps & { label: string }) {
  const isNeovimOn = useNeovimInEditor(path)
  const [notice, setNotice] = useState<string | null>(null)
  const editor = useWorkbenchEditor({ path, enabled: isNeovimOn, onPathChange, onClose, onNotice: setNotice })
  const revealLine = useEffectEvent((line: number) => editor.reveal(path, line))
  const openInWorkbench = useOpenInWorkbench()
  // The workbench reads the stored file, and closing the panel ends the session with every file opened in it
  const saveAll = async () => {
    try {
      await editor.saveAll()
      return true
    } catch (cause) {
      setNotice(errorMessage(cause, "Could not save the file"))
      return false
    }
  }
  useSavesOnMove(path, saveAll)
  const leaveOnceSaved = useLeaveOnceSaved(path)
  const moveToWorkbench = () => {
    onClose()
    openInWorkbench?.(path)
  }
  useEffect(() => {
    if (isNeovimOn && at) revealLine(at.line)
  }, [isNeovimOn, at])
  // Neovim marks itself once it has drawn
  const isTextShown = !isNeovimOn && editor.content !== null
  useFileOpening(path, isTextShown, editor.loadError !== null)

  return (
    <FilePanel
      label={label}
      onClose={() => void leaveOnceSaved(onClose)}
      actions={openInWorkbench && editor.terminal && opensInWorkbench(path) && <IconButton icon={PanelsTopLeft} label="Open in workbench" className="h-6 w-6" onClick={() => void leaveOnceSaved(moveToWorkbench)} />}
    >
      <ErrorText className="px-4 pb-1">{notice}</ErrorText>
      {editor.loadError ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">{LOAD_MESSAGES[editor.loadError]}</div>
      ) : editor.content === null ? (
        <div className="flex flex-1 items-center justify-center text-xs text-ink-faint">Loading…</div>
      ) : isNeovimOn ? (
        <NeovimEditor terminal={editor.terminal} status={editor.status} onRestart={editor.restart} />
      ) : (
        <ReadOnlyText path={path} text={editor.content} />
      )}
    </FilePanel>
  )
}
