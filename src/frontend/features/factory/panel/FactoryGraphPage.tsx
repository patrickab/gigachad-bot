// The graph of a repository's plans with the links between them, opened from the factory overview's head.
// - The first press on a card lights what it is linked to, the next opens it: its page takes the place of this one
// - Local shows the plans of the page's sessions; sessions without a plan see all
"use client"

import { useMemo, useState } from "react"
import { ErrorText } from "@/components/ui/ErrorText"
import { LibraryPageHead } from "@/components/ui/Library"
import { ROW_SWITCH_CLASSES, ViewSwitch } from "@/components/ui/ViewSwitch"
import type { BrainstormRef } from "@/lib/domain/brainstorm"
import { DEVICE_SETTINGS, useDeviceSetting } from "@/lib/settings/deviceSettings"
import { useAgentWindow } from "./agentWindow"
import { isOwnedBy } from "./brainstormOverview"
import { OVERVIEW_TAB, type DocumentTarget } from "./brainstormDocument"
import { LazyPlanGraph } from "./planGraph/LazyPlanGraph"
import { coderHandle, PLAN_SCOPES, usePlanPages } from "./usePlanPages"

export function FactoryGraphPage({ brainstormRef, origin, ownIds, isShown = true, onOpenItem }: {
  brainstormRef: BrainstormRef
  origin: string | null
  /** The ids the page's session owns records as. */
  ownIds: readonly string[]
  isShown?: boolean
  onOpenItem: (target: DocumentTarget, title: string) => void
}) {
  const { brainstorm, answer, cards, factsById, unloadedPlans } = usePlanPages(brainstormRef, origin, isShown)
  const openAgentWindow = useAgentWindow()
  const [scope, setScope] = useDeviceSetting(DEVICE_SETTINGS.factoryPlanScope)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const plans = cards.filter((card) => card.kind === "plan")
  const ownPlans = plans.filter((card) => isOwnedBy(card, new Set(ownIds)))
  const idsAsText = JSON.stringify((scope === "local" && ownPlans.length > 0 ? ownPlans : plans).map(({ id }) => id))
  // The same set until its content changes, as the graph lays out anew for another
  const shownPlanIds = useMemo(() => new Set(JSON.parse(idsAsText) as string[]), [idsAsText])
  return (
    <div className="flex h-full min-h-0 flex-col bg-surface">
      <LibraryPageHead place="All plans" actions={ownPlans.length > 0 && <ViewSwitch label="Plans of" value={scope} onChange={setScope} options={PLAN_SCOPES} {...ROW_SWITCH_CLASSES} />} />
      {brainstorm.readError !== null && <ErrorText className="px-4 py-3">The plans could not be read: {brainstorm.readError}</ErrorText>}
      {answer?.work && factsById && (
        <div className="relative min-h-0 flex-1">
          <LazyPlanGraph work={answer.work} factsById={factsById} shownPlanIds={shownPlanIds} selectedId={selectedId} unloadedPlans={unloadedPlans}
            onClear={() => setSelectedId(null)}
            onOpen={({ id, title }) => {
              if (id !== selectedId) return setSelectedId(id)
              const handle = coderHandle(answer, id)
              if (handle !== null && openAgentWindow !== null) openAgentWindow(handle)
              else onOpenItem({ documentId: id, tab: OVERVIEW_TAB }, title)
            }} />
        </div>
      )}
      {answer !== null && !answer.work && <p className="px-4 py-3 text-xs text-ink-faint">The running factory release is too old to draw its plans as a graph.</p>}
      {answer === null && brainstorm.readError === null && <p className="px-4 py-3 text-xs text-ink-faint">{brainstorm.isMissing ? "This repository has no plans yet." : "Loading…"}</p>}
    </div>
  )
}
