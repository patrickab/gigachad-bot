// The phone's workbench channel `/m/workbench`: each project's Markdown and LaTeX documents, each opening `/m/document`.
"use client"

import { MobileScreen } from "@/features/mobile/MobileScreen"
import { WorkbenchList } from "@/features/mobile/workbench/WorkbenchList"

export default function MobileWorkbenchPage() {
  return (
    <MobileScreen title="Workbench">
      <WorkbenchList />
    </MobileScreen>
  )
}
