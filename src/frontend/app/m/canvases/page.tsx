// The phone's canvas channel `/m/canvases`: the global and per-project canvases, each opening `/m/canvas`.
"use client"

import { MobileScreen } from "@/features/mobile/MobileScreen"
import { CanvasList } from "@/features/mobile/canvas/CanvasList"

export default function MobileCanvasesPage() {
  return (
    <MobileScreen title="Canvases">
      <CanvasList />
    </MobileScreen>
  )
}
