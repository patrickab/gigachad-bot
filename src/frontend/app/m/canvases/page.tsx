// The phone's list of drawing canvases, `/m/canvases`.
"use client"

import { MobileScreen } from "@/features/mobile/MobileScreen"
import { CANVASES_HREF } from "@/features/mobile/routes"
import { WorkbenchTabs } from "@/features/mobile/workbench/WorkbenchTabs"
import { CanvasList } from "@/features/mobile/canvas/CanvasList"

export default function MobileCanvasesPage() {
  return (
    <MobileScreen title="Workbench">
      <WorkbenchTabs current={CANVASES_HREF} />
      <CanvasList />
    </MobileScreen>
  )
}
