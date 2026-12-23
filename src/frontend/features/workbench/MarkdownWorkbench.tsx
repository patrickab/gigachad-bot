"use client"

import { useCallback, useRef } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useDisplayName } from "@/contexts/ProjectContext"
import { ARTIFACT_FILL, followFileLink, isToolArtifact } from "@/features/editor/useEditorView"
import { useModeLabel } from "@/hooks/useModeLabel"
import { writeRootFile } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { cn, errorMessage } from "@/lib/utils"
import { PREVIEW_PAGE } from "./pages"
import { useWorkbenchNotice } from "./useWorkbenchNotice"
import { Workbench, type WorkbenchPane, type WorkbenchProps } from "./Workbench"

interface MarkdownWorkbenchProps extends Omit<WorkbenchProps, "renderPane" | "status" | "project" | "notices" | "onSaved" | "quoteLanguage"> {
  /** The project the file belongs to, which may give it a display name. */
  projectSlug: string | null
  /** A clicked `#file:<path>` link in the preview. */
  onNavigate: (path: string) => void
  onModeLabel: (label: string) => void
}

const CENTERED_NOTE = "flex h-full items-center justify-center text-xs text-ink-faint"

/** The rendered Markdown on a page like a PDF page, lined up with the editor. Pages longer than the pane scroll, artifacts fill the page. */
function MarkdownPage({ path, layout, text, loadError, onNavigate, onEdit }: WorkbenchPane & {
  path: string
  onNavigate: (path: string) => void
  onEdit: (next: string) => void
}) {
  if (loadError) return <div className={CENTERED_NOTE}>{loadError}</div>
  if (text === null) return <LoadingPlaceholder size="fill" />
  const artifact = isToolArtifact(path, text)
  return (
    <div className="h-full overflow-y-auto" onClick={(event) => followFileLink(event, onNavigate)}>
      <div style={{ paddingTop: layout.top, paddingBottom: layout.bottom }}>
        <div
          className={cn("mx-auto", PREVIEW_PAGE, artifact && ARTIFACT_FILL)}
          style={{ width: layout.width, minHeight: layout.height, height: artifact ? layout.height : undefined }}
        >
          {artifact ? <LaTeXMarkdown content={text} /> : <LaTeXMarkdown outline content={text} onContentChange={onEdit} />}
        </div>
      </div>
    </div>
  )
}

/**
 * One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer.
 *
 * - The preview renders the synced text, so it follows every save and every agent edit
 * - An edit in the preview is written to the file; Neovim takes it like any change from outside, merged into unsaved edits
 * - Mermaid and markmap documents fill the page height
 * - `#file:` links in the preview go to `onNavigate`, the file's shown name to `onModeLabel`
 */
export function MarkdownWorkbench({ projectSlug, onNavigate, onModeLabel, ...props }: MarkdownWorkbenchProps) {
  const shownName = useDisplayName()(projectSlug, props.path) ?? baseName(props.path)
  useModeLabel(shownName, true, onModeLabel)
  const notices = useWorkbenchNotice()
  const { report } = notices
  const { path } = props
  // One write at a time: overlapping ones could finish out of order and leave the older text on disk
  const saveChain = useRef<Promise<unknown>>(Promise.resolve())
  const saveEdit = useCallback((next: string) => {
    saveChain.current = saveChain.current.then(() => writeRootFile(path, next)).then(
      () => report("preview", null),
      (cause: unknown) => report("preview", errorMessage(cause, "The edit was not saved")),
    )
  }, [path, report])
  return (
    <Workbench
      {...props}
      renderPane={(pane) => <MarkdownPage path={path} onNavigate={onNavigate} onEdit={saveEdit} {...pane} />}
      notices={notices}
      quoteLanguage="markdown"
    />
  )
}
