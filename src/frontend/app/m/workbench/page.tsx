// The phone's workbench channel `/m/workbench`: each project's Markdown and LaTeX documents, each opening `/m/document`.
"use client"

import { MobileScreen } from "@/features/mobile/MobileScreen"
import { WORKBENCH_HREF } from "@/features/mobile/routes"
import { WorkbenchTabs } from "@/features/mobile/workbench/WorkbenchTabs"
import { WorkbenchList } from "@/features/mobile/workbench/WorkbenchList"

export default function MobileWorkbenchPage() {
  return (
    <MobileScreen title="Workbench">
      <WorkbenchTabs current={WORKBENCH_HREF} />
      <WorkbenchList />
    </MobileScreen>
  )
}
