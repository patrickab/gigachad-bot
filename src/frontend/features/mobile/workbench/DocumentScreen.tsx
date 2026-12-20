// The phone's view of one workbench document (`/m/document`): prepared like the desktop's workbench (`prepareWorkbench`),
// rendered read-only, with its chat as a bottom sheet. No editor.
// - Markdown shows through `MarkdownFileView`, read again whenever the file changes on disk
// - LaTeX shows the PDF of its project's root (`loadTexProject`, `useLatexBuild`): built on open and on every change in
//   the project folder, the last good PDF stays while a build fails, the build's errors show above it
// - The chat is the desktop's: keyed by the LaTeX project folder, else the file, its lead naming the project or the file
"use client"

import { useEffect, useState } from "react"
import { MessageSquare } from "lucide-react"
import { loadTexProject, prepareWorkbench } from "@/lib/client"
import type { LatexIssue, TexProject } from "@/lib/domain/latex"
import { workbenchKindOf } from "@/lib/domain/workbench"
import { baseName, relativeIn } from "@/lib/paths"
import { errorMessage } from "@/lib/utils"
import { fileLead, projectLead } from "@/lib/workbenchLead"
import { useFollowFiles } from "@/hooks/useFollowFiles"
import { useLatexBuild } from "@/hooks/useLatexBuild"
import { useLoaded } from "@/hooks/useLoaded"
import { LoadingPlaceholder } from "@/components/ui/DocumentLoadState"
import { MobileScreen } from "../MobileScreen"
import { MarkdownFileView, PdfFileView } from "../files"
import { WORKBENCH_HREF } from "../routes"
import { DocumentChatSheet } from "./DocumentChatSheet"

/** The chat a shown document links to: its key and the line naming the file or project. */
interface DocumentChatTarget {
  chatKey: string
  namedLead: (cwd: string) => string
}

function Notice({ children }: { children: string }) {
  return <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">{children}</p>
}

/** One workbench document by its listed path (stored key or disk path). */
export function DocumentScreen({ listedPath }: { listedPath: string }) {
  const prepared = useLoaded(listedPath, prepareWorkbench)
  const diskPath = prepared.value?.path ?? null
  const kind = diskPath ? workbenchKindOf(diskPath) : null
  const project = useLoaded(kind === "latex" ? diskPath : null, loadTexProject)
  const [isChatOpen, setChatOpen] = useState(false)
  const [hasChatOpened, setChatOpened] = useState(false)

  const chatTarget: DocumentChatTarget | null =
    kind === "markdown" && diskPath ? { chatKey: diskPath, namedLead: (cwd) => fileLead(diskPath, cwd) }
    : project.value ? { chatKey: project.value.folder, namedLead: latexLeadOf(project.value) }
    : null

  const openChat = () => {
    setChatOpen(true)
    setChatOpened(true)
  }
  const chatButton = (
    <button type="button" aria-label="Open chat" disabled={!chatTarget} onClick={openChat} className="flex h-11 w-11 items-center justify-center rounded-md text-ink-subtle active:bg-hover disabled:opacity-40">
      <MessageSquare className="h-5 w-5" aria-hidden="true" />
    </button>
  )

  const loadError = prepared.error ?? project.error
  return (
    <MobileScreen title={baseName(diskPath ?? listedPath)} back={WORKBENCH_HREF} actions={chatButton}>
      {loadError ? <Notice>{errorMessage(loadError, "Could not open the document")}</Notice>
        : !diskPath ? <LoadingPlaceholder />
        : kind === "markdown" ? <FollowedMarkdown path={diskPath} />
        : kind === "latex" ? (project.value ? <LatexPdf project={project.value} /> : <LoadingPlaceholder />)
        : <Notice>This file does not open in the workbench</Notice>}
      {chatTarget && (
        <DocumentChatSheet
          chatKey={chatTarget.chatKey}
          namedLead={chatTarget.namedLead}
          isOpen={isChatOpen}
          hasOpened={hasChatOpened}
          onClose={() => setChatOpen(false)}
        />
      )}
    </MobileScreen>
  )
}

function latexLeadOf(project: TexProject): (cwd: string) => string {
  return (cwd) => projectLead(project.folder, project.root, cwd)
}

/** The Markdown view, mounted afresh on every change of the file on disk so it reads the new text. */
function FollowedMarkdown({ path }: { path: string }) {
  const [revision, setRevision] = useState(0)
  useFollowFiles([path], () => setRevision((current) => current + 1))
  return <MarkdownFileView key={revision} path={path} />
}

/** The PDF of the project's root, rebuilt on every change in its folder, with the latest build's problems above it. */
function LatexPdf({ project }: { project: TexProject }) {
  const build = useLatexBuild(project.root, { folder: project.folder })
  const { trigger } = build
  useEffect(() => { void trigger() }, [trigger])

  if (project.root === null) return <Notice>This LaTeX project has no root file to build</Notice>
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
        {pdfPath ? <PdfFileView key={pdfPath} path={pdfPath} />
          : build.result || build.failure ? <Notice>No PDF yet: the build failed</Notice>
          : <LoadingPlaceholder />}
      </div>
    </div>
  )
}

/** A TeX error with where it is: its file relative to the project `folder`, then its line, when the log names them. */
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
