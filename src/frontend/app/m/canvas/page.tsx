// The phone's canvas view `/m/canvas?key=`: one canvas full screen, read-only, by stored key or disk path.
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { CANVASES_HREF } from "@/features/mobile/routes"
import { canvasName } from "@/features/mobile/canvas/CanvasList"
import { CanvasViewer } from "@/features/mobile/canvas/CanvasViewer"
import { isDiskCanvas, useDiskCanvas, useStoredCanvas, type CanvasLoad } from "@/features/mobile/canvas/useCanvasDocument"
import { AlertNote, useFilePainted, useShownSurface } from "@/features/mobile/ui"
import { LoadFailure, LoadingPlaceholder } from "@/components/ui/DocumentLoadState"

export default function MobileCanvasPage() {
  return (
    <Suspense>
      <CanvasScreen />
    </Suspense>
  )
}

function CanvasScreen() {
  const canvasKey = useSearchParams().get("key")
  return (
    <MobileScreen title={canvasKey ? canvasName(canvasKey) : "Canvas"} back={CANVASES_HREF}>
      {canvasKey
        ? <LoadedCanvas key={canvasKey} canvasKey={canvasKey} />
        : <AlertNote>No canvas given</AlertNote>}
    </MobileScreen>
  )
}

function LoadedCanvas({ canvasKey }: { canvasKey: string }) {
  return isDiskCanvas(canvasKey) ? <DiskCanvas canvasKey={canvasKey} /> : <StoredCanvas canvasKey={canvasKey} />
}

function StoredCanvas({ canvasKey }: { canvasKey: string }) {
  return <ShownCanvas canvasKey={canvasKey} {...useStoredCanvas(canvasKey)} />
}

function DiskCanvas({ canvasKey }: { canvasKey: string }) {
  return <ShownCanvas canvasKey={canvasKey} {...useDiskCanvas(canvasKey)} />
}

function ShownCanvas({ canvasKey, document, error, retry }: CanvasLoad & { canvasKey: string }) {
  useShownSurface("canvas", { isReady: false })
  useFilePainted(!!document, !!error)
  if (error) return <LoadFailure message={error} onRetry={retry} />
  if (!document) return <LoadingPlaceholder />
  return <CanvasViewer canvasKey={canvasKey} document={document} />
}
