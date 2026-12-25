// The phone's factory task `/m/task?repo=<path>&id=<task id>` (contract mobile-ui): one task in `TaskScreen`.
// - `useSearchParams` needs a Suspense boundary in the static export
"use client"

import { Suspense } from "react"
import { useSearchParams } from "next/navigation"
import { TaskScreen } from "@/features/mobile/factory/TaskScreen"
import { MobileScreen } from "@/features/mobile/MobileScreen"
import { FACTORY_HREF } from "@/features/mobile/routes"
import { EmptyNote } from "@/features/mobile/ui"

function PageBody() {
  const params = useSearchParams()
  const repo = params.get("repo")
  const id = params.get("id")
  if (!repo || !id) return <MobileScreen title="Task" back={FACTORY_HREF}><EmptyNote>No task given</EmptyNote></MobileScreen>
  return <TaskScreen key={id} repo={repo} taskId={id} />
}

export default function MobileTaskPage() {
  return <Suspense><PageBody /></Suspense>
}
