// The workbench of one Markdown file: Neovim, its rendered preview and the agent chat.
// - The preview's edits go to the file through `usePreviewEdits`, which names the text each was made from
// - The page is keyed by path: an edit not yet answered belongs to the file it was made in
"use client"

import { useCallback } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { useDisplayName } from "@/contexts/ProjectContext"
import { ARTIFACT_FILL, followFileLink, isToolArtifact } from "@/features/editor/useEditorView"
import { usePreviewEdits } from "@/features/editor/usePreviewEdits"
import { useModeLabel } from "@/hooks/useModeLabel"
import { writeRootFile } from "@/lib/client"
import { baseName } from "@/lib/paths"
import { cn } from "@/lib/utils"
import { FRAMED_PAGE, PREVIEW_PAGE } from "./pages"
import { useWorkbenchNotice, type ReportNotice } from "./useWorkbenchNotice"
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
function MarkdownPage({ path, layout, text, unsaved, editUnsaved, loadError, refresh, onNavigate, onNotice }: WorkbenchPane & {
  path: string
  onNavigate: (path: string) => void
  onNotice: ReportNotice
}) {
  const { shownText, edit } = usePreviewEdits({
    text,
    unsaved,
    editUnsaved,
    write: useCallback((next, base) => writeRootFile(path, next, base), [path]),
    refresh: useCallback(() => refresh(path), [path, refresh]),
    report: useCallback((notice) => onNotice("preview", notice), [onNotice]),
  })
  if (loadError) return <div className={CENTERED_NOTE}>{loadError}</div>
  if (shownText === null) return <LoadingPlaceholder size="fill" />
  const artifact = isToolArtifact(path, shownText)
  return (
    <div className="h-full overflow-y-auto" onClick={(event) => followFileLink(event, onNavigate)}>
      <div style={{ paddingTop: layout.top, paddingBottom: layout.bottom }}>
        <div
          className={cn("mx-auto", PREVIEW_PAGE, layout.isFramed && FRAMED_PAGE, artifact && ARTIFACT_FILL)}
          style={{ width: layout.width, minHeight: layout.height, height: artifact ? layout.height : undefined }}
        >
          {artifact ? <LaTeXMarkdown content={shownText} /> : <LaTeXMarkdown outline content={shownText} onContentChange={edit} savesWhileTyping />}
        </div>
      </div>
    </div>
  )
}

/**
 * One `.md` file in the workbench: Neovim, its rendered preview and the Pi chat drawer.
 *
 * - The preview renders what Neovim holds: unsaved typing shows at once, and every save and agent edit
 * - An edit in the preview is written to the file, merged with changes made there meanwhile; Neovim takes it like any change from outside, merged into unsaved edits
 * - An edit refused because the same lines changed is told in the notice
 * - Mermaid and markmap documents fill the page height
 * - `#file:` links in the preview go to `onNavigate`, the file's shown name to `onModeLabel`
 */
export function MarkdownWorkbench({ projectSlug, onNavigate, onModeLabel, ...props }: MarkdownWorkbenchProps) {
  const shownName = useDisplayName()(projectSlug, props.path) ?? baseName(props.path)
  useModeLabel(shownName, true, onModeLabel)
  const notices = useWorkbenchNotice()
  return (
    <Workbench
      {...props}
      renderPane={(pane) => <MarkdownPage key={props.path} path={props.path} onNavigate={onNavigate} onNotice={notices.report} {...pane} />}
      notices={notices}
      quoteLanguage="markdown"
    />
  )
}
