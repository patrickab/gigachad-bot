// The desktop LaTeX workbench: Neovim over a project's files, its built PDF, slide insertion and the chat.
"use client"

import { useEffect, useEffectEvent } from "react"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { Workbench, type WorkbenchProps } from "@/features/workbench/Workbench"
import { useWorkbenchNotice } from "@/features/workbench/useWorkbenchNotice"
import { cancelInteraction, interactionPainted } from "@/lib/perf"
import { InsertIntoDocument } from "@/features/workbench/InsertIntoDocument"
import { pdfFileNameOf, type TexProject } from "@/lib/domain/latex"
import { AddSlide } from "./AddSlide"
import { DownloadPdfButton } from "./DownloadPdfButton"
import { LatexBuildStatus } from "./LatexBuildStatus"
import { LatexPdfPane } from "./LatexPdfPane"
import { LatexRootPicker } from "./LatexRootPicker"
import { PresentButton } from "./present/PresentButton"
import { useLatexBuild } from "@/hooks/useLatexBuild"
import { useLatexTemplates } from "./useLatexTemplates"
import { LatexComments } from "./LatexComments"
import { useForwardSearch, useInverseSearch, useSlideGap } from "./useSynctex"
import { useTexProject } from "./useTexProject"

type ProjectWorkbenchProps = Omit<WorkbenchProps, "project" | "renderPane" | "status" | "editorActions" | "notices" | "onSaved" | "quoteLanguage" | "onForwardSearch"> & {
  /** The project whose saved plots can be inserted, null for a file outside any. */
  projectSlug: string | null
}

type LatexWorkbenchProps = ProjectWorkbenchProps & {
  /** The project folder the tab's item remembers, undefined before the first one. */
  texFolder: string | undefined
  /** The shown file's project folder, for the tab's item to remember. */
  onTexFolder: (folder: string) => void
}

const NO_ROOT_MESSAGE = "No root document"

/**
 * The LaTeX project of the shown file: Neovim, the PDF built from the project's root and the chat.
 * The chat belongs to the project folder, so all its files share it. The PDF rebuilds on any change in that folder.
 */
export function LatexWorkbench({ texFolder, onTexFolder, ...props }: LatexWorkbenchProps) {
  const { project, error, reload, choose } = useTexProject(props.path)
  const rememberFolder = useEffectEvent(onTexFolder)
  const folder = project?.folder
  useEffect(() => {
    if (folder !== undefined && folder !== texFolder) rememberFolder(folder)
  }, [folder, texFolder])
  useEffect(() => {
    if (error) cancelInteraction("open_file")
  }, [error])

  if (!project) {
    return <div className="pt-11">{error ? <LoadFailure message={error} onRetry={reload} /> : <LoadingPlaceholder />}</div>
  }
  return <ProjectWorkbench {...props} project={project} reload={reload} choose={choose} />
}

function ProjectWorkbench({ project, projectSlug, reload, choose, ...props }: ProjectWorkbenchProps & {
  project: TexProject
  reload: () => void
  choose: (root: string) => Promise<void>
}) {
  const build = useLatexBuild(project.root, { folder: project.folder })
  const notices = useWorkbenchNotice()
  const { theme, primitives } = useLatexTemplates(project.root, notices.report)
  const inverseSearch = useInverseSearch(project.root, notices.report)
  const forwardSearch = useForwardSearch(project.root, notices.report)
  const slideGap = useSlideGap(project.root, notices.report)
  const { trigger } = build
  useEffect(() => { void trigger() }, [trigger])

  const pdfFailure = build.failure?.message ?? (build.result && !build.result.ok ? "Build failed" : null)
  return (
    <Workbench
      {...props}
      project={{ folder: project.folder, root: project.root }}
      isPaneDrawnLater
      notices={notices}
      renderPane={({ layout, editor, saveUnsaved, showPassage, comments }) => project.root === null && project.candidates.length > 0 ? (
        <LatexRootPicker folder={project.folder} candidates={project.candidates} onChoose={choose} />
      ) : (
        <LatexComments root={project.root} path={props.path} showPassage={showPassage} comments={comments} saveUnsaved={saveUnsaved} onNotice={notices.report}><LatexPdfPane
          url={build.pdfUrl}
          documentKey={project.root}
          building={build.building}
          emptyMessage={pdfFailure ?? (project.root === null ? NO_ROOT_MESSAGE : null)}
          pageBox={layout}
          onPageDoubleClick={editor === null ? undefined : (page, x, y, word) => inverseSearch.reveal(page, x, y, word, (path, line, column) => editor.reveal(path, line, column, { focus: true }))}
          reveal={forwardSearch.target}
          onPageRenderSettled={() => interactionPainted("open_file", "shown", { key: props.path })}
          slideGap={theme === null || editor === null ? undefined : {
            marked: slideGap.marked,
            onChoose: (page) => slideGap.choose(page, (path, line) => editor.reveal(path, line)),
            onClear: slideGap.clear,
          }}
        /></LatexComments>
      )}
      status={<>
        <LatexBuildStatus build={build} path={props.path} folder={project.folder} />
        {project.root !== null && <DownloadPdfButton pdfUrl={build.pdfUrl} fileName={pdfFileNameOf(project.root)} />}
        {project.root !== null && <PresentButton pdfUrl={build.pdfUrl} />}
      </>}
      editorActions={(editor) => <>
        <InsertIntoDocument path={props.path} projectSlug={projectSlug} editor={editor} onNotice={notices.report} />
        {theme !== null && <AddSlide theme={theme} primitives={primitives} onInsert={(text) => {
        if (!editor.send({ type: "insert_frame", text }, "Neovim is not ready, the slide was not added")) return false
        editor.focus()
        slideGap.clear()
        return true
      }} />}
      </>}
      onForwardSearch={forwardSearch.reveal}
      onSaved={(_, savedPath) => {
        // A saved magic comment may change the root
        if (savedPath === props.path) reload()
      }}
      quoteLanguage="latex"
    />
  )
}
