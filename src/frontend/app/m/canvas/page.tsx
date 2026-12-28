// The phone's canvas view `/m/canvas?key=`: one canvas full screen, read-only, by stored key or disk path.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { CANVASES_HREF } from "@/features/mobile/routes"
import { canvasName } from "@/features/mobile/canvas/CanvasList"
import { CanvasViewer } from "@/features/mobile/canvas/CanvasViewer"
import { useCanvasDocument } from "@/features/mobile/canvas/useCanvasDocument"
import { useFilePainted, useShownSurface } from "@/features/mobile/ui"
import { ErrorText } from "@/components/ui/ErrorText"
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
        : <ErrorText className="p-4">No canvas given: the link names none.</ErrorText>}
    </MobileScreen>
  )
}

function LoadedCanvas({ canvasKey }: { canvasKey: string }) {
  const { document, error, retry } = useCanvasDocument(canvasKey)
  useShownSurface("canvas", { isReady: false })
  useFilePainted(!!document, !!error)
  if (error) return <LoadFailure message={error} onRetry={retry} />
  if (!document) return <LoadingPlaceholder />
  return <CanvasViewer canvasKey={canvasKey} document={document} />
}
