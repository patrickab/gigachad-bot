// The scheduled tasks as an overview in the left sidebar, and each task as content beside the tab.
"use client"

import dynamic from "next/dynamic"
import { CalendarClock } from "lucide-react"
import { showContent, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { navigateView } from "@/components/ui/snap-view/openViews"
import { useIsToolShown } from "@/components/ui/snap-view/sidebarTools"

const LazyScheduledTasks = dynamic(() => import("./ScheduledTasks").then((m) => ({ default: m.ScheduledTasks })), { ssr: false })
const LazyScheduledTaskPage = dynamic(() => import("./ScheduledTasks").then((m) => ({ default: m.ScheduledTaskPage })), { ssr: false })

function Task({ id, path }: { id: string; path: string }) {
  return <LazyScheduledTaskPage key={path} taskId={path} isShown={useIsContentShown(id)} onCreated={(task) => navigateView(id, { path: task.id, title: task.title })} />
}

/** `path` is the task's id. */
const taskView = defineSnapView({
  kind: "scheduled-task",
  noun: "scheduled task",
  icon: CalendarClock,
  useTitle: ({ title }) => title ?? "Scheduled task",
  render: ({ id, path }) => <Task id={id} path={path} />,
  showsFile: false,
})

function TasksOverview({ id }: { id: string }) {
  return <LazyScheduledTasks isShown={useIsToolShown(id)} shownId={useShownContent(taskView)} onOpen={(taskId, title) => showContent(taskView, { path: taskId, title })} />
}

export const scheduleView = defineSnapView({
  kind: "schedules",
  noun: "scheduled tasks",
  icon: CalendarClock,
  useTitle: () => "Scheduled tasks",
  render: ({ id }) => <TasksOverview id={id} />,
  showsFile: false,
  sidebarTool: { order: 4, scope: "settings", windowSize: { width: 900, height: 680 } },
})
