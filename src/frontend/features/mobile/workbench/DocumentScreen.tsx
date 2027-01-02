// The phone's view of one workbench document (`/m/document`): rendered Markdown or LaTeX PDF, its source to edit, and its
// agent in a panel below. LaTeX is rebuilt on every change; while a build fails, the last good PDF stays below the errors.
"use client"

import { useEffect, useState } from "react"
import { Bot, ChevronDown } from "lucide-react"
import { fileRootTree, loadTexProject } from "@/lib/client"
import { isFolderNode, type FileTreeNode } from "@/lib/domain/files"
import type { LatexIssue, TexProject } from "@/lib/domain/latex"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, isInside, PATH_COLLATOR, relativeIn } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { fileLead, projectLead } from "@/lib/workbenchLead"
import { useLatexBuild } from "@/hooks/useLatexBuild"
import { useLoaded } from "@/hooks/useLoaded"
import { preloadPdfViewer } from "@/components/content/LazyPdfViewer"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { usePreparedWorkbench } from "@/features/workbench/usePreparedWorkbench"
import { MobileScreen } from "../MobileScreen"
import { MarkdownFileView, PdfFileView } from "../files"
import { SourceEditor } from "../files/SourceEditor"
import { AlertNote, BottomSheet, ICON_BUTTON, Segments, SheetRow, useShownSurface } from "../ui"
import { documentHref, WORKBENCH_HREF } from "../routes"
import { useReplaceScreen } from "../screenTrail"
import { DocumentChatSheet } from "./DocumentChatSheet"

interface DocumentChatTarget {
  chatKey: string
  namedLead: (cwd: string) => string
}

type DocumentView = "read" | "source"

function filePathsIn(nodes: readonly FileTreeNode[]): string[] {
  return nodes.flatMap((node) => isFolderNode(node) ? filePathsIn(node.children ?? []) : [node.path])
}

async function listLatexSources(folder: string): Promise<string[]> {
  // Lists only `folder` completely: listing every mounted file takes seconds
  const { tree } = await fileRootTree({ whole: [folder] })
  // Nested mounts list a file once each
  const paths = [...new Set(filePathsIn(tree))]
  return paths.filter((path) => isInside(path, folder) && workbenchKindOf(path) === "latex").sort(PATH_COLLATOR.compare)
}

/** `listedPath` is a stored key or a disk path. */
export function DocumentScreen({ listedPath }: { listedPath: string }) {
  const replaceScreen = useReplaceScreen()
  const [hasMoved, setMoved] = useState(false)
  // A moved document's old path is gone: the address takes the new one, whose screen replaces this one
  const prepared = usePreparedWorkbench(listedPath, (movedPath) => {
    setMoved(true)
    replaceScreen(documentHref(movedPath))
  })
  const diskPath = prepared.ready && !hasMoved ? listedPath : null
  const kind = diskPath ? workbenchKindOf(diskPath) : null
  const project = useLoaded(kind === "latex" ? diskPath : null, loadTexProject)
  // Ahead of prepare and build, after which the PDF would else wait for the viewer's code
  const isLatexListed = workbenchKindOf(listedPath) === "latex"
  useEffect(() => { if (isLatexListed) preloadPdfViewer() }, [isLatexListed])
  const [isChatOpen, setChatOpen] = useState(false)
  const [hasChatOpened, setChatOpened] = useState(false)

  const [view, setView] = useState<DocumentView>("read")
  const [pickedSource, setPickedSource] = useState<string | null>(null)
  const [isPickingSource, setPickingSource] = useState(false)
  const { value: listing } = useLoaded(project.value ? project.value.folder : null, listLatexSources)
  const sources = listing ?? []
  const shownSource = pickedSource ?? diskPath

  const chatTarget: DocumentChatTarget | null =
    kind === "markdown" && diskPath ? { chatKey: diskPath, namedLead: (cwd) => fileLead(diskPath, cwd) }
    : project.value ? { chatKey: project.value.folder, namedLead: latexLeadOf(project.value) }
    : null

  const openChat = () => {
    setChatOpen((open) => !open)
    setChatOpened(true)
  }
  const chatButton = (
    <button type="button" aria-label="Open chat" disabled={!chatTarget} onClick={openChat} className={ICON_BUTTON}>
      <Bot className="h-5 w-5" aria-hidden="true" />
    </button>
  )

  const loadError = prepared.error ?? (project.error ? errorMessage(project.error, "Could not open the document") : null)
  // Its content's paint is marked by the views that draw it
  useShownSurface("document", { isReady: false })
  return (
    <MobileScreen title={baseName(diskPath ?? listedPath)} back={WORKBENCH_HREF} actions={chatButton}>
      <div className="flex h-full flex-col">
        {kind && (
          <div className="flex shrink-0 items-center">
            <Segments label="Document view" value={view} onChange={setView} className="flex-1" options={[{ value: "read", label: kind === "latex" ? "PDF" : "Read" }, { value: "source", label: "Source" }]} />
            {view === "source" && sources.length > 1 && (
              <button type="button" aria-label="Source file" onClick={() => setPickingSource(true)} className="flex min-h-11 max-w-[50%] items-center gap-1 px-3 text-xs text-ink-subtle">
                <span className="truncate">{shownSource && baseName(shownSource)}</span><ChevronDown className="h-4 w-4 shrink-0" aria-hidden="true" />
              </button>
            )}
          </div>
        )}
        <div className="min-h-0 flex-1 overflow-y-auto">
          {loadError ? <AlertNote>{loadError}</AlertNote>
            : !diskPath ? <LoadingPlaceholder />
            : view === "source" && shownSource ? <SourceEditor key={shownSource} path={shownSource} />
            : kind === "markdown" ? <MarkdownFileView path={diskPath} />
            : kind === "latex" ? (project.value ? <LatexPdf project={project.value} /> : <LoadingPlaceholder />)
            : <AlertNote>This file does not open in the workbench</AlertNote>}
        </div>
        {chatTarget && (
          <DocumentChatSheet
            chatKey={chatTarget.chatKey}
            namedLead={chatTarget.namedLead}
            isOpen={isChatOpen}
            hasOpened={hasChatOpened}
            onClose={() => setChatOpen(false)}
          />
        )}
      </div>
      <BottomSheet title="Source file" isOpen={isPickingSource} onClose={() => setPickingSource(false)}>
        {sources.map((path) => <SheetRow key={path} label={project.value ? relativeIn(project.value.folder, path) : baseName(path)} selected={path === shownSource} onClick={() => { setPickedSource(path); setPickingSource(false) }} />)}
      </BottomSheet>
    </MobileScreen>
  )
}

function latexLeadOf(project: TexProject): (cwd: string) => string {
  return (cwd) => projectLead(project.folder, project.root, cwd)
}

function LatexPdf({ project }: { project: TexProject }) {
  const build = useLatexBuild(project.root, { folder: project.folder })
  const { trigger } = build
  useEffect(() => { void trigger() }, [trigger])

  if (project.root === null) return <AlertNote>This LaTeX project has no root file to build</AlertNote>
  // `pdf_path` names the newest PDF on disk, an earlier build's when this one failed
  const pdfPath = build.result?.pdf_path ?? null
  const problems = build.failure ? [build.failure.message]
    : build.result && !build.result.ok ? build.result.errors.map((issue) => issueText(issue, project.folder))
    : []
  return (
    <div className="flex h-full flex-col">
      {build.building && <p role="status" className="shrink-0 px-4 py-1 text-xs text-ink-subtle">Building…</p>}
      {problems.length > 0 && <BuildProblems problems={problems} />}
      <div className="min-h-0 flex-1">
        {/* Each build has a new PDF path: keyed by the root, the reader keeps their page */}
        {pdfPath ? <PdfFileView path={pdfPath} documentKey={project.root} />
          : build.result || build.failure ? <AlertNote>No PDF yet: the build failed</AlertNote>
          : <LoadingPlaceholder />}
      </div>
    </div>
  )
}

function issueText(issue: LatexIssue, folder: string): string {
  const location = [issue.file ? relativeIn(folder, issue.file) : null, issue.line !== null ? `line ${issue.line}` : null].filter(Boolean).join(" ")
  return location ? `${location}: ${issue.message}` : issue.message
}

function BuildProblems({ problems }: { problems: string[] }) {
  return (
    <details className="max-h-[40%] shrink-0 overflow-y-auto border-b border-divider px-4 py-2 text-xs">
      <summary className="flex min-h-11 items-center text-danger">Build failed ({problems.length})</summary>
      {problems.map((problem, index) => <p key={index} className="py-1 text-ink">{problem}</p>)}
    </details>
  )
}
