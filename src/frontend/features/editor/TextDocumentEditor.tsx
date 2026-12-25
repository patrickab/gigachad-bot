// Text document editor of a workspace file, and the `.c4` architecture source editor built on it.
// - The backend resolves wiki links and images by searching every mounted folder, which can take over a minute:
//   its rendered copy is asked for only while a Markdown preview shows it, and again after each change of the file
// - A save names the text it was made from, so the backend merges in what others wrote since or refuses the save.
//   Neovim's names none: its session merged the file into its text already
"use client"

import { useCallback, useEffect, useMemo, useState } from "react"
import { cn, errorMessage, isModKey } from "@/lib/utils"
import { AssistedConsoleEditor } from "./AssistedConsoleEditor"
import { NeovimEditor, useNeovimTerminal } from "./NeovimEditor"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { PlotElement } from "@/components/content/PlotElement"
import {
  readFileRootRendered, writeArchitectureSource, writeDocument, writeRootFile, architectureResource,
} from "@/lib/client"
import { architectureSlug, architectureSource, isArchitecturePath } from "@/lib/domain/architecturePaths"
import { baseName, isDiskPath, kindOf } from "@/lib/paths"
import { useTabActive } from "@/contexts/TabContext"
import { useDisplayName } from "@/contexts/ProjectContext"
import { useNeovimSetting } from "@/contexts/SettingsContext"
import { TEXT_CODEC, isRefusedOverStored, useRootFileDocument } from "@/hooks/useRootFileDocument"
import { plotFigureOf } from "@/lib/domain/types"
import { ARTIFACT_FILL, followFileLink, isMarkdownArtifact, useEditorView } from "./useEditorView"
import { usePreviewEdits } from "./usePreviewEdits"
import { ShowAsToggle, ViewPills } from "./EditorViewSwitch"
import { EditorShell } from "./EditorShell"
import { PAGE_CLASS, PAGE_GUTTER } from "@/components/ui/TopBarFit"
import { useAsyncAction } from "@/hooks/useAsyncAction"
import { useEventListener } from "@/hooks/useEventListener"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useLoaded } from "@/hooks/useLoaded"
import { useModeLabel } from "@/hooks/useModeLabel"
import { useResetOnChange } from "@/hooks/useResetOnChange"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

export interface DocumentEditorProps {
  path: string
  slug: string
  onClose: () => void
  onSaved?: () => void
  persistOverride?: (content: string, base?: string) => Promise<void>
  onModeLabel?: (label: string) => void
  onNavigate?: (path: string) => void
  model?: string
}

/** Whether the preview shows the text itself: wiki links and images are resolved by the backend, so its text is not the source an edit could go into. */
function isShownAsWritten(content: string): boolean {
  return !/\[\[|!\[/.test(content)
}

function editorLanguage(path: string): string {
  if (path.endsWith(".tex")) return "latex"
  if (path.endsWith(".c4")) return "likec4"
  return "markdown"
}

/** The backend's copy of `path` with wiki links and images resolved, read while `isShown` and again for each `fileVersion`.
 *  The previous copy stays until the next one arrives; null before the first and after a failed read. */
function useRenderedCopy(path: string, fileVersion: number, isShown: boolean): string | null {
  const [latest, setLatest] = useState<{ path: string; content: string } | null>(null)
  const load = useCallback(() => readFileRootRendered(path), [path])
  const { value, error } = useLoaded(isShown ? fileVersion : null, load)
  useResetOnChange(value, (content) => {
    if (content !== undefined) setLatest({ path, content })
  })
  return error === null && latest?.path === path ? latest.content : null
}

/** Edit a workspace's `.c4` source as text; the architecture route refuses text that no longer parses into a model. The answer is what every window of the project shows. */
export function ArchitectureSourceEditor(props: DocumentEditorProps) {
  const slug = architectureSlug(props.path)
  return <TextDocumentEditor {...props} persistOverride={async (content, base) => { architectureResource(slug).set(await writeArchitectureSource(slug, architectureSource(props.path), content, base)) }} />
}

/** Text document editor; `persistOverride` replaces the default document write. */
export function TextDocumentEditor({ path, slug, onClose, onSaved, persistOverride, onModeLabel, onNavigate, model }: DocumentEditorProps) {
  const isActive = useTabActive()
  const neovim = useNeovimSetting()
  // Counts the saves and followed changes, each of which outdates the rendered copy
  const [fileVersion, setFileVersion] = useState(0)

  const filename = baseName(path)
  const shownName = useDisplayName()(slug, path) ?? filename
  const store = useCallback(async (next: string, base?: string) => {
    let stored: string | undefined
    if (persistOverride) await persistOverride(next, base)
    // An absolute path is a file mount file, referenced by a project or opened directly: save it in place.
    else if (isDiskPath(path)) stored = await writeRootFile(path, next, base)
    else stored = (await writeDocument(slug, filename, next, base)).content
    setFileVersion((version) => version + 1)
    return stored
  }, [slug, filename, path, persistOverride])
  const write = useCallback((next: string, base?: string) => store(next, neovim.enabled ? undefined : base), [store, neovim.enabled])
  // A confirmed-missing document legitimately starts blank. The server prunes uses of removed elements
  // from a hand-edited `.c4`, so its saves read back what it stored.
  const { value: content, loadedPath, loadError, reload: loadFromServer, refresh, setValue: handleTextChange, persist, saveFromNeovim } = useRootFileDocument({
    path, codec: TEXT_CODEC, write, blankWhenMissing: true, readBackAfterSave: isArchitecturePath(path), onSaved,
    // While Neovim runs it holds the text, so a change on disk is merged into its buffer
    onFollowed: (text, changed) => {
      setFileVersion((version) => version + 1)
      neovimSession.send({ type: "set_content", content: text, path: changed })
    },
  })
  const [view, setView] = useEditorView(path, content, loadedPath)

  const language = editorLanguage(path)
  const plotFigure = useMemo(() => content === null ? null : plotFigureOf(path, content), [content, path])
  const isPlot = path.endsWith(".plot.json") || plotFigure !== null
  const isArtifact = isPlot || isMarkdownArtifact(content ?? "")
  const isLoaded = content !== null && loadedPath === path
  const needsRenderedCopy = isLoaded && !isPlot && kindOf(path) === "markdown" && !isShownAsWritten(content)
  const renderedCopy = useRenderedCopy(path, fileVersion, view === "preview" && needsRenderedCopy)

  useModeLabel(shownName, true, onModeLabel)

  useEffect(() => {
    loadFromServer()
  }, [path, loadFromServer])

  const neovimSession = useNeovimTerminal(
    neovim.enabled && content !== null && loadedPath === path ? { key: path, path, filename, content } : null,
    saveFromNeovim,
    onClose,
  )

  const saveOnRequest = useCallback(async (next: string) => {
    try {
      await persist(next)
    } catch (error) {
      // Only the refusal of a file on disk says itself that saving again replaces what is stored
      if (!isRefusedOverStored(error) || isDiskPath(path)) throw error
      throw new Error(`${errorMessage(error, "Save failed")} Save again to replace it with your text.`)
    }
  }, [persist, path])

  const { run: save, pending: saving, error: saveError } = useAsyncAction(saveOnRequest, "Save failed")
  const handleSave = () => {
    if (isLoaded && !loadError && !saving) void save(content)
  }

  const [previewNotice, setPreviewNotice] = useState<string | null>(null)
  const writePreviewEdit = useCallback(async (next: string, base: string) => {
    const stored = await store(next, base)
    onSaved?.()
    return stored
  }, [store, onSaved])
  // Neovim's buffer holds the text while it runs, so there an edit in the preview goes to disk and is merged like any change on disk
  const previewEdits = usePreviewEdits({
    text: content,
    write: writePreviewEdit,
    refresh,
    report: setPreviewNotice,
  })
  const handlePreviewEdit = neovim.enabled ? previewEdits.edit : handleTextChange

  useEventListener("document", "keydown", (event) => {
    if (!isActive) return
    if (!neovim.enabled && isModKey(event) && (event.key === "s" || event.key === "Enter")) {
      event.preventDefault()
      handleSave()
    }
  })

  useEscapeLayer(onClose)

  const handlePreviewClick = useCallback((e: React.MouseEvent) => followFileLink(e, onNavigate), [onNavigate])

  if (loadError === "binary") {
    return <div className="flex items-center justify-center py-6 text-xs text-ink-faint">This is not a text file, so it cannot be opened in the editor.</div>
  }

  if (loadError) return <LoadFailure message="Failed to load this document. Its stored content was left untouched." onRetry={loadFromServer} />

  // After a path change, `content` still belongs to the previous document until the new load lands.
  if (content === null || loadedPath !== path) return <LoadingPlaceholder />

  const pills = !isArtifact && <ViewPills view={view} onViewChange={setView} />

  // A tool artifact is the whole document, so its figure takes the pane.
  const preview = (
    <div
      className={cn("flex-1 overflow-y-auto min-h-0 p-6", isArtifact && ARTIFACT_FILL)}
      onClick={handlePreviewClick}
    >
      {isPlot
        ? plotFigure ? <PlotElement figure={plotFigure} fill /> : <p className="text-xs text-danger">This plot file is not valid Plotly JSON.</p>
        : language === "markdown" && isShownAsWritten(content)
          ? <LaTeXMarkdown outline content={previewEdits.shownText ?? content} onContentChange={handlePreviewEdit} />
          : <LaTeXMarkdown outline content={needsRenderedCopy ? renderedCopy ?? content : content} />}
    </div>
  )

  // Neovim stays mounted while previewing, so switching views keeps unsaved edits.
  const editorBody = neovim.enabled ? (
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

  const notice = saveError || previewNotice
  return (
    <EditorShell transparent>
      {/* Barrier surface: the page keeps the workbench's margins and rounded corners, text scrolls inside it */}
      <div className={cn("flex min-h-0 flex-1 flex-col", PAGE_GUTTER)}>
        <div className={cn("relative flex min-h-0 flex-1 flex-col", PAGE_CLASS)}>
          {editorBody}
          <div className="absolute top-2 right-3 z-10 flex items-center gap-1">
            {notice && <span role="alert" className="max-w-[min(60ch,60vw)] text-right text-[10px] leading-snug text-danger">{notice}</span>}
            {isArtifact && <ShowAsToggle view={view} onViewChange={setView} />}
          </div>
        </div>
      </div>
    </EditorShell>
  )
}
