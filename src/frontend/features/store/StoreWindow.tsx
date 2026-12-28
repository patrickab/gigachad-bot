// The store: one window for everything that can be browsed and installed, each kind in a tab.
// A visited tab keeps its text, sort, selection and a running install until the window closes.
"use client"

import { useId, useState } from "react"
import { Store } from "lucide-react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { PillTabs } from "@/components/ui/PillTabs"
import { cn } from "@/lib/utils"
import type { StoreTab } from "./defineStoreTab"
import { StoreTabView } from "./StoreTabView"

export function StoreWindow({ tabs, onClose }: { tabs: readonly StoreTab[]; onClose: () => void }) {
  const firstId = tabs[0].id
  const [activeId, setActiveId] = useState(firstId)
  const [visitedIds, setVisitedIds] = useState([firstId])
  const idPrefix = useId()
  const panelId = `${idPrefix}-panel`

  const showTab = (id: string) => {
    setActiveId(id)
    if (!visitedIds.includes(id)) setVisitedIds([...visitedIds, id])
  }

  return (
    <FloatingWindow
      onClose={onClose}
      title="Store"
      icon={Store}
      tabs={<PillTabs
        className="ml-2"
        tabs={{ label: "Store", idPrefix, panelId }}
        value={activeId}
        onChange={showTab}
        options={tabs.map(({ id, label, icon: Icon }) => ({
          value: id,
          label: <span className="flex items-center gap-1.5 whitespace-nowrap"><Icon className="h-3 w-3" aria-hidden="true" />{label}</span>,
        }))}
      />}
    >
      <div id={panelId} role="tabpanel" aria-labelledby={`${idPrefix}-${activeId}`} className="flex min-h-0 flex-1 flex-col">
        {tabs.filter((tab) => visitedIds.includes(tab.id)).map((tab) => (
          <div key={tab.id} className={cn("min-h-0 flex-1 flex-col", tab.id === activeId ? "flex" : "hidden")}>
            <ErrorBoundary resetLabel={`Reload ${tab.label}`}>
              <StoreTabView tab={tab} autoFocus={tab.id === firstId} />
            </ErrorBoundary>
          </div>
        ))}
      </div>
    </FloatingWindow>
  )
}
