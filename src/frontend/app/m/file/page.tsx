// The phone's full-screen view of a canvas attachment window, `/m/file?kind=document|pdf|architecture&path=<path>`
// (contract mobile-ui): picks the file view for `kind`. Without `kind`, `path` is a file of a mounted folder (`DiskFileScreen`).
// - Back leads to the canvas list: the route carries no canvas key, the browser's own back returns to the canvas
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { CANVASES_HREF, type MobileFileKind } from "@/features/mobile/routes"
import { ArchitectureFileView, MarkdownFileView, PdfFileView } from "@/features/mobile/files"
import { DiskFileScreen } from "@/features/mobile/files/DiskFileScreen"
import { useShownSurface } from "@/features/mobile/ui"
import { baseName } from "@/lib/paths"

const FILE_KINDS: readonly MobileFileKind[] = ["document", "pdf", "architecture"]

const isMobileFileKind = (kind: string | null): kind is MobileFileKind => FILE_KINDS.includes(kind as MobileFileKind)

function FileScreen() {
  const params = useSearchParams()
  const kind = params.get("kind")
  const path = params.get("path")
  if (path && kind === null) return <DiskFileScreen key={path} path={path} />
  if (!path || !isMobileFileKind(kind)) {
    return (
      <MobileScreen title="File" back={CANVASES_HREF}>
        <p role="alert" className="px-4 py-6 text-center text-sm text-ink-faint">No file to show: the link lacks a valid kind or path</p>
      </MobileScreen>
    )
  }
  return (
    <MobileScreen title={baseName(path)} back={CANVASES_HREF}>
      {kind === "document" && <MarkdownFileView path={path} />}
      {kind === "pdf" && <PdfFileView path={path} />}
      {kind === "architecture" && <ArchitectureFileView path={path} />}
      <FileSurface />
    </MobileScreen>
  )
}

/** Draws nothing: the file views mark their own paint. */
function FileSurface() {
  useShownSurface("document", { isReady: false })
  return null
}

export default function MobileFilePage() {
  return (
    <Suspense>
      <FileScreen />
    </Suspense>
  )
}
