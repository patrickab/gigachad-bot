// The editor's views that float and snap (`components/ui/snap-view`): drawings, C4 diagrams, documents and files on disk.
// - Their content loads on demand; the definitions themselves are in the start page, which restores open views
"use client"

import { useState } from "react"
import dynamic from "next/dynamic"
import { FileText, Network, PenLine } from "lucide-react"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView, type OpenView, type SnapParams } from "@/components/ui/snap-view/openViews"
import { useDisplayName } from "@/contexts/ProjectContext"
import { architectureSlug, architectureSource } from "@/lib/domain/architecturePaths"
import type { EdgeStyle } from "@/lib/domain/edgeRouting"
import { baseName, kindOf } from "@/lib/paths"
import { LazyArchitectureWindow } from "./architecture/LazyArchitectureWindow"
import { LazyCompanionCanvas } from "./canvas/LazyCanvas"
import { LazyAnnotatedPdfViewer } from "./pdf/LazyAnnotatedPdfViewer"

const LazyDocumentEditor = dynamic(() => import("./DocumentEditor").then((m) => ({ default: m.DocumentEditor })), { ssr: false })
const LazyFilePreview = dynamic(() => import("./RootFileView").then((m) => ({ default: m.FilePreview })), { ssr: false })

/** Name of a document as the sidebar shows it. */
export function useDocumentTitle({ path, projectSlug, title }: SnapParams): string {
  const nameOf = useDisplayName()
  return title ?? nameOf(projectSlug, path) ?? baseName(path)
}

function useCanvasTitle(params: SnapParams): string {
  return useDocumentTitle(params).replace(/\.canvas$/, "")
}

export const canvasView = defineSnapView({
  kind: "canvas",
  noun: "canvas",
  icon: PenLine,
  useTitle: useCanvasTitle,
  render: ({ path, projectSlug }) => <div className="relative min-h-0 flex-1 bg-paper"><LazyCompanionCanvas path={path} projectSlug={projectSlug} /></div>,
  tabItem: ({ path, projectSlug }) => ({ kind: "canvas", path, projectSlug }),
})

function Diagram({ view }: { view: OpenView }) {
  const [edgeStyle, setEdgeStyle] = useState<EdgeStyle>("elbow")
  return (
    <div className="min-h-0 flex-1">
      <LazyArchitectureWindow path={view.path} maximized hostScale={1} edgeStyle={edgeStyle} onEdgeStyleChange={setEdgeStyle}
        onNavigate={(path) => navigateView(view.id, { path, projectSlug: architectureSlug(path) })} />
    </div>
  )
}

export const diagramView = defineSnapView({
  kind: "architecture",
  noun: "diagram",
  icon: Network,
  useTitle: ({ path }) => architectureSource(path).replace(/\.c4$/, "") || "Architecture",
  render: (view) => <Diagram view={view} />,
  tabItem: ({ path, projectSlug }) => ({ kind: "architecture", path, projectSlug }),
})

const nothing = () => {}

/** A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. */
export const documentView = defineSnapView({
  kind: "document",
  noun: "document",
  icon: FileText,
  useTitle: useDocumentTitle,
  render: ({ path, projectSlug }) => (
    <div className="pdf-flush relative min-h-0 flex-1">
      {kindOf(path) === "pdf" ? <LazyAnnotatedPdfViewer key={path} path={path} /> : <LazyDocumentEditor isFramed path={path} slug={projectSlug ?? ""} onClose={nothing} onModeLabel={nothing} />}
    </div>
  ),
  tabItem: ({ path, projectSlug }) => ({ kind: "document", path, projectSlug }),
})

/** A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown. */
export const fileView = defineSnapView({
  kind: "file",
  noun: "file",
  icon: FileText,
  useTitle: ({ path, title }) => title ?? baseName(path),
  render: ({ path, title }) => <div className="pdf-flush flex min-h-0 flex-1 flex-col"><LazyFilePreview path={path} title={title ?? baseName(path)} /></div>,
})
