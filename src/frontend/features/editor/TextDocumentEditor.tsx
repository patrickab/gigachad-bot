// Edits a text document, or a `.c4` architecture source, in Neovim or a plain code editor, beside a rendered preview.
// Escape saves before it closes, and a refused save keeps the document open.
"use client"

import { useCallback, useMemo, useState } from "react"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { cn, errorMessage, isModKey } from "@/lib/utils"
import { AssistedConsoleEditor } from "./AssistedConsoleEditor"
import { NeovimEditor, useNeovimTerminal } from "./NeovimEditor"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PlotElement } from "@/components/content/PlotElement"
import { PictureHost } from "@/components/diagram/PictureHost"
import {
  readFileRootRendered, writeArchitectureSource, writeReference, architectureResource,
} from "@/lib/client"
import { architectureSlug, architectureSource, isArchitecturePath } from "@/lib/domain/architecturePaths"
import { baseName, isDiskPath, kindOf } from "@/lib/paths"
import { useTabActive } from "@/contexts/TabContext"
import { useFileOpening } from "@/hooks/useFileOpening"
import { TEXT_CODEC, isFileGone, isRefusedOverStored, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { fileContentOf } from "@/lib/domain/fileContent"
import { followFileLink, useEditorView } from "./useEditorView"
import { useLeaveOnceSaved, useNeovimInEditor, useSavesOnMove } from "./openDocuments"
import { usePreviewEdits } from "./usePreviewEdits"
import { ShowAsToggle, ViewPills } from "./EditorViewSwitch"
import { EditorShell } from "./EditorShell"
import { PAGE_CLASS, PAGE_GUTTER } from "@/components/ui/top-bar/TopBarFit"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEventListener } from "@/hooks/useEventListener"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLoaded } from "@/hooks/useLoaded"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

export interface DocumentEditorProps {
  path: string
  slug: string
  /** Ends the editor and the text it holds unsaved, which Escape saves first. */
  onClose: () => void
  persistOverride?: (content: string, base?: string) => Promise<void>
  onNavigate?: (path: string) => void
  model?: string
  /** Its frame already is a page's card: no margin and card of its own. */
  isFramed?: boolean
}

/** Whether the preview shows the text itself. The backend resolves wiki links and images, so a text with them is not edited in the preview. */
function isShownAsWritten(content: string): boolean {
  return !/\[\[|!\[/.test(content)
}

function editorLanguage(path: string): string {
  if (path.endsWith(".tex")) return "latex"
  if (path.endsWith(".c4")) return "likec4"
  return "markdown"
}

/** The text of `path` with wiki links and images resolved, null before the first copy and after a failed read. Read only while `isShown`: resolving can take over a minute. */
function useRenderedCopy(path: string, fileVersion: number, isShown: boolean): string | null {
  const [latest, setLatest] = useState<{ path: string; content: string } | null>(null)
  const load = useCallback(() => readFileRootRendered(path), [path])
  const { value, error } = useLoaded(isShown ? fileVersion : null, load)
  useResetOnChange(value, (content) => {
    if (content !== undefined) setLatest({ path, content })
  })
  return error === null && latest?.path === path ? latest.content : null
}

/** Edit a project's `.c4` source as text. Text that no longer parses into a model is not saved, a save reaches every open window of the project. */
export function ArchitectureSourceEditor(props: DocumentEditorProps) {
  const slug = architectureSlug(props.path)
  return <TextDocumentEditor {...props} persistOverride={async (content, base) => { architectureResource(slug).set(await writeArchitectureSource(slug, architectureSource(props.path), content, base)) }} />
}

/**
 * Edit the text document at `path`.
 *
 * - A save is merged with what others wrote since the text was read. When both changed the same lines it is refused with a message, saving again replaces the stored text
 * - A change on disk reaches a clean editor and is merged into Neovim's unsaved edits. Unsaved text in the plain editor stays as it is
 * - A stored document is saved under its own key, also when another project lists it. `persistOverride` replaces that write
 * - Another `path` is the same document renamed: its text and Neovim session stay, and later saves go there
 */
export function TextDocumentEditor({ path, onClose, persistOverride, onNavigate, model, isFramed = false }: DocumentEditorProps) {
  const isActive = useTabActive()
  const isNeovimOn = useNeovimInEditor(path)
  // Counts the saves and followed changes, each of which outdates the rendered copy
  const [fileVersion, setFileVersion] = useState(0)
  /** Why the document could not be saved before closing or moving it, "" once it was saved. */
  const [leaveError, setLeaveError] = useState("")

  const filename = baseName(path)
  const store = useCallback(async (next: string, base?: string) => {
    const stored = persistOverride ? await persistOverride(next, base) : await writeReference(path, next, base)
    setFileVersion((version) => version + 1)
    setLeaveError("")
    return stored
  }, [path, persistOverride])
  // A confirmed-missing document legitimately starts blank. The server prunes uses of removed elements
  // from a hand-edited `.c4`, so its saves read back what it stored.
  const { value: content, loadError, reload: loadFromServer, refresh, setValue: handleTextChange, persist, hasUnsavedEdit, saveFromNeovim } = useRootFileDocument({
    path, codec: TEXT_CODEC, write: store, blankWhenMissing: true, followsRename: true, readBackAfterSave: isArchitecturePath(path),
    // While Neovim runs it holds the text, so a change on disk is merged into its buffer
    onFollowed: (text, changedPath) => {
      setFileVersion((version) => version + 1)
      neovimSession.send({ type: "set_content", content: text, path: changedPath })
    },
  })
  const [view, setView] = useEditorView(path, content)

  // Neovim's source view marks itself once it has drawn
  const isTextShown = content !== null && (view === "preview" || !isNeovimOn)
  useFileOpening(path, isTextShown, loadError !== null)

  const language = editorLanguage(path)
  const fileContent = useMemo(() => fileContentOf(path, content ?? ""), [content, path])
  const isPlot = fileContent.kind === "plot" || fileContent.kind === "brokenPlot"
  const isArtifact = isPlot || fileContent.kind === "diagram"
  const isLoaded = content !== null
  const needsRenderedCopy = isLoaded && !isPlot && kindOf(path) === "markdown" && !isShownAsWritten(content)
  const renderedCopy = useRenderedCopy(path, fileVersion, view === "preview" && needsRenderedCopy)

  // Stays through a rename: another key would end the session
  const [sessionKey] = useState(path)
  const neovimSession = useNeovimTerminal(
    isNeovimOn && content !== null ? { key: sessionKey, path, filename, content } : null,
    (text, _path, base) => saveFromNeovim(text, base),
    onClose,
  )

  const saveOnRequest = useCallback(async (next: string, isAutomatic = false) => {
    try {
      await persist(next, isAutomatic)
    } catch (error) {
      // Only the refusal of a file on disk says itself that saving again replaces what is stored
      if (!isRefusedOverStored(error) || isDiskPath(path)) throw error
      throw new Error(`${errorMessage(error, "Save failed")} Save again to replace it with your text.`)
    }
  }, [persist, path])

  const { run: save, pending: saving, error: saveError } = useAsyncAction(saveOnRequest, "Save failed")
  const handleSave = () => {
    if (!isLoaded || loadError || saving) return
    setLeaveError("")
    void save(content)
  }

  const [previewNotice, setPreviewNotice] = useState<string | null>(null)
  // Neovim's buffer holds the text while it runs, so an edit in the preview goes to disk and reaches it from there
  const { send: sendToNeovim } = neovimSession
  const unsaved = neovimSession.unsaved.get(path) ?? null
  const previewEdits = usePreviewEdits({
    text: content,
    unsaved,
    editUnsaved: useCallback((next: string, base: string) => sendToNeovim({ type: "edit_content", content: next, base, path }), [sendToNeovim, path]),
    write: store,
    refresh,
    report: setPreviewNotice,
  })
  const handlePreviewEdit = isNeovimOn ? previewEdits.edit : handleTextChange

  const { saveUnsaved } = neovimSession
  const saveAll = async () => {
    if (isNeovimOn) {
      // An edit still on its way to Neovim would miss the save
      if (!await previewEdits.settled()) throw new Error("The last edit was not saved, so the document stays here")
      await saveUnsaved(path)
    } else if (isLoaded) {
      await saveOnRequest(content, true)
      if (hasUnsavedEdit()) throw new Error("The text changed while it was being saved, so the document stays here")
    }
  }
  const saveBeforeLeaving = async () => {
    try {
      await saveAll()
      return true
    } catch (error) {
      const reason = errorMessage(error, "The text could not be saved, so the document stays here")
      // The click, as a close button outside the editor holds the keys. Twice, as the user's first save of a file that is gone is refused too
      setLeaveError(isFileGone(error) ? `${reason} Click into the text and press Ctrl+S twice to write it anew.` : reason)
      return false
    }
  }
  useSavesOnMove(path, saveBeforeLeaving)

  const leaveOnceSaved = useLeaveOnceSaved(path)

  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("document", "keydown", (event) => {
    if (!isActive) return
    if (!isNeovimOn && isModKey(event) && (event.key === "s" || event.key === "Enter")) {
      event.preventDefault()
      if (isOwnKeyTarget(event.target)) handleSave()
    }
  })

  useEscapeLayer(() => void leaveOnceSaved(onClose))

  const handlePreviewClick = useCallback((e: React.MouseEvent) => followFileLink(e, onNavigate), [onNavigate])

  if (loadError === "binary") {
    return <div className="flex items-center justify-center py-6 text-xs text-ink-faint">This is not a text file, so it cannot be opened in the editor.</div>
  }

  if (loadError) return <LoadFailure message={leaveError || "Failed to load this document. Its stored content was left untouched."} onRetry={loadFromServer} />

  if (content === null) return <LoadingPlaceholder />

  const pills = !isArtifact && <ViewPills view={view} onViewChange={setView} />

  const preview = (
    <PictureHost
      isFilled={isArtifact}
      className="flex-1 overflow-y-auto min-h-0 p-6"
      onClick={handlePreviewClick}
    >
      {isPlot
        ? fileContent.kind === "plot" ? <PlotElement figure={fileContent.figure} fill /> : <p className="text-xs text-danger">This plot file is not valid Plotly JSON.</p>
        : language === "markdown" && isShownAsWritten(content)
          ? <LaTeXMarkdown outline content={previewEdits.shownText ?? content} onContentChange={handlePreviewEdit} savesWhileTyping />
          : <LaTeXMarkdown outline content={needsRenderedCopy ? renderedCopy ?? content : content} />}
    </PictureHost>
  )

  // Neovim stays mounted while previewing, so switching views keeps unsaved edits.
  const editorBody = isNeovimOn ? (
    <div className="relative flex-1 min-h-0 group/editor flex flex-col">
      {pills}
      <NeovimEditor terminal={neovimSession.terminal} status={neovimSession.status} onRestart={neovimSession.restart} className={view === "edit" ? "px-3 pt-3" : "hidden"} />
      {view === "preview" && preview}
    </div>
  ) : view === "edit" ? (
    <AssistedConsoleEditor value={content} onChange={handleTextChange} language={language} model={model} placeholder="Start writing..." className="group/editor">
      {pills}
    </AssistedConsoleEditor>
  ) : (
    <div className="relative flex-1 min-h-0 group/editor flex flex-col">
      {pills}
      {preview}
    </div>
  )

  const notice = leaveError || saveError || previewNotice
  return (
    <EditorShell transparent>
      {/* Barrier surface: the page keeps the workbench's margins and rounded corners, text scrolls inside it */}
      <div className={cn("flex min-h-0 flex-1 flex-col", !isFramed && PAGE_GUTTER)}>
        <div className={cn("relative flex min-h-0 flex-1 flex-col", !isFramed && PAGE_CLASS)}>
          {/* A notice, and without a mouse the artifact switch, takes a row of its own, so that it covers no text */}
          <div className={cn("z-10 flex items-center gap-1", notice ? "justify-end px-3 pt-2" : "absolute top-2 right-3",
            isArtifact && "[@media(hover:none)]:static [@media(hover:none)]:justify-end [@media(hover:none)]:px-3 [@media(hover:none)]:pt-2")}>
            {notice && <span role="alert" className="max-w-[60ch] text-right text-[10px] leading-snug text-danger">{notice}</span>}
            {isArtifact && <ShowAsToggle view={view} onViewChange={setView} />}
          </div>
          {editorBody}
        </div>
      </div>
    </EditorShell>
  )
}
