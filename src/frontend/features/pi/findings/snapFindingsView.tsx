// The findings of the front thread's repository as an overview in the left sidebar, and each finding as content beside the tab.
"use client"

import dynamic from "next/dynamic"
import { ListChecks } from "lucide-react"
import { showContent, useIsContentShown, useShownContent } from "@/components/ui/snap-view/content"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { closeView, navigateView } from "@/components/ui/snap-view/openViews"
import { useIsToolShown } from "@/components/ui/snap-view/sidebarTools"
import { findingPath, parseFindingPath } from "./findingLevels"

const LazyFindingsOverview = dynamic(() => import("./FindingsOverview").then((m) => ({ default: m.FindingsOverview })), { ssr: false })
const LazyFindingPage = dynamic(() => import("./FindingPage").then((m) => ({ default: m.FindingPage })), { ssr: false })

function Finding({ id, path }: { id: string; path: string }) {
  const opened = parseFindingPath(path)
  // The path keeps why a finding is closed, so a reopened one gets a new path but keeps its page
  return (
    <LazyFindingPage key={JSON.stringify([opened.repo, opened.exploration, opened.id])} {...opened} isShown={useIsContentShown(id)} onDismissed={() => closeView(id)}
      onReopened={() => navigateView(id, { path: findingPath(opened.repo, { ...opened, closedReason: "" }) })} />
  )
}

const findingView = defineSnapView({
  kind: "finding",
  noun: "finding",
  icon: ListChecks,
  useTitle: ({ title }) => title ?? "Finding",
  render: ({ id, path }) => <Finding id={id} path={path} />,
  showsFile: false,
})

function Overview({ id, repo }: { id: string; repo: string | null }) {
  return (
    <LazyFindingsOverview
      repo={repo}
      isShown={useIsToolShown(id)}
      shownPath={useShownContent(findingView)}
      onOpen={(repo, finding) => showContent(findingView, { path: findingPath(repo, finding), title: finding.title })}
    />
  )
}

export const findingsView = defineSnapView({
  kind: "findings",
  noun: "findings",
  icon: ListChecks,
  useTitle: () => "Findings",
  render: ({ id, repo = null }) => <Overview id={id} repo={repo} />,
  showsFile: false,
  sidebarTool: { order: 5, scope: "project", altKey: "i", windowSize: { width: 960, height: 720 } },
})
