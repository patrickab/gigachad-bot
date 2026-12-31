// A view filling a tab: `navigateView` changes what the tab shows, `closeView` gives the tab back to its chat.
"use client"

import { useEffect, useEffectEvent } from "react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { useTab, type WorkspaceItem } from "@/contexts/TabContext"
import { snapViewKind, type SnapViewKind } from "./defineSnapView"
import { holdTabView, tabViewId } from "./openViews"

const NO_RECT = { x: 0, y: 0, width: 0, height: 0 }

function ViewInTab({ kind, item }: { kind: SnapViewKind; item: WorkspaceItem }) {
  const { tab, setWorkspaceItem, dropItem } = useTab()
  const id = tabViewId(tab.id)
  const params = { path: item.path, projectSlug: item.projectSlug, title: item.viewTitle, repo: item.viewRepo }
  const name = kind.useTitle(params)
  const navigate = useEffectEvent((change: Partial<typeof params>) => {
    const next = { ...params, ...change }
    setWorkspaceItem({ ...item, path: next.path, projectSlug: next.projectSlug, viewTitle: next.title, viewRepo: next.repo })
  })
  const close = useEffectEvent(() => dropItem())
  useEffect(() => holdTabView(id, { navigate: (change) => navigate(change), close: () => close() }), [id])
  // Stored with the tab, whose lists name it without mounting its view
  const rename = useEffectEvent(() => { if (item.viewName !== name) setWorkspaceItem({ ...item, viewName: name }) })
  useEffect(() => rename(), [name])
  return (
    <div className="mx-auto flex h-full w-full max-w-5xl flex-col overflow-hidden rounded-t-2xl">
      <ErrorBoundary resetLabel="Try again">{kind.render?.({ ...params, id, kind: kind.kind, rect: NO_RECT, dockedIn: tab.id })}</ErrorBoundary>
    </div>
  )
}

export function TabView({ item }: { item: WorkspaceItem }) {
  const kind = snapViewKind(item.view ?? "")
  // Saved by a version that had another kind
  if (!kind) return <p className="py-10 text-center text-xs text-ink-faint">This view no longer exists</p>
  return <ViewInTab key={kind.kind} kind={kind} item={item} />
}
