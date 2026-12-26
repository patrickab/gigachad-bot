// The store: one window for everything that can be browsed and installed, each kind in a tab (contract store-window).
// - The tabs come from the caller (`storeTabs.ts` in the app); what a tab provides is defined in `defineStoreTab.ts`
// - A visited tab stays mounted until the window closes: that keeps its text, sort, selection and a running install
// - Loaded on demand by `LazyStoreWindow`, never statically from the start page
"use client"

import { useId, useState } from "react"
import { Store, X } from "lucide-react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { PillTabs } from "@/components/ui/PillTabs"
import { cn } from "@/lib/utils"
import type { StoreTab } from "./defineStoreTab"
import { StoreTabView } from "./StoreTabView"

export function StoreWindow({ tabs, initialTab, onClose }: { tabs: readonly StoreTab[]; initialTab?: string; onClose: () => void }) {
  const [openedId] = useState(() => tabs.find((tab) => tab.id === initialTab)?.id ?? tabs[0].id)
  const [activeId, setActiveId] = useState(openedId)
  const [visitedIds, setVisitedIds] = useState([openedId])
  const idPrefix = useId()
  const panelId = `${idPrefix}-panel`
  const hasTabBar = tabs.length > 1

  const showTab = (id: string) => {
    setActiveId(id)
    if (!visitedIds.includes(id)) setVisitedIds([...visitedIds, id])
  }

  return (
    <FloatingWindow onClose={onClose} label={hasTabBar ? "Store" : `Store: ${tabs[0].label}`}>
      <div className="flex shrink-0 items-center gap-2 border-b border-divider/50 px-4 py-3">
        <Store className="h-4 w-4 shrink-0 text-ink" aria-hidden="true" />
        <h2 className="text-sm font-medium text-ink">Store</h2>
        <div className="flex min-w-0 flex-1">
          {hasTabBar
            ? <PillTabs
                className="ml-2"
                tabs={{ label: "Store", idPrefix, panelId }}
                value={activeId}
                onChange={showTab}
                options={tabs.map(({ id, label, icon: Icon }) => ({
                  value: id,
                  label: <span className="flex items-center gap-1.5 whitespace-nowrap"><Icon className="h-3 w-3" aria-hidden="true" />{label}</span>,
                }))}
              />
            : <span className="text-sm text-ink-subtle">/ {tabs[0].label}</span>}
        </div>
        <IconButton icon={X} label="Close store" onClick={onClose} />
      </div>
      <div
        className="flex min-h-0 flex-1 flex-col"
        {...hasTabBar && { id: panelId, role: "tabpanel", "aria-labelledby": `${idPrefix}-${activeId}` }}
      >
        {tabs.filter((tab) => visitedIds.includes(tab.id)).map((tab) => (
          <div key={tab.id} className={cn("min-h-0 flex-1 flex-col", tab.id === activeId ? "flex" : "hidden")}>
            <ErrorBoundary resetLabel={`Reload ${tab.label}`}>
              <StoreTabView tab={tab} autoFocus={tab.id === openedId} />
            </ErrorBoundary>
          </div>
        ))}
      </div>
    </FloatingWindow>
  )
}
