// The running orchestrators of a session: one row per wave, headed by the specification it builds and unfolding to its tasks and texts.
"use client"

import { Bot, Workflow } from "lucide-react"
import { Disclosure } from "@/components/ui/Disclosure"
import { IconButton } from "@/components/ui/IconButton"
import { LIBRARY_ICON_CLASS } from "@/components/ui/Library"
import { openSidebarTool } from "@/components/ui/snap-view/sidebarTools"
import { StatusDot } from "@/components/ui/StatusDot"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import { RefusalNotice, type OverviewActions } from "@/features/factory/panel/BrainstormCards"
import { SpecificationDetails } from "@/features/factory/panel/BrainstormDocument"
import { OVERVIEW_TAB, type DocumentTarget } from "@/features/factory/panel/brainstormDocument"
import type { OverviewCard, PlanCard, SpecificationLine } from "@/features/factory/panel/brainstormOverview"
import { useCardRuns } from "@/features/factory/panel/cardRuns"
import { ConventionalTitle } from "@/features/factory/panel/PlanTree"
import type { BrainstormData } from "@/features/factory/panel/useBrainstorm"
import { isWaveFinal, waveTone } from "@/features/factory/panel/waveTone"
import { waveStageLabel, type FactoryWaveRow } from "@/lib/domain/factory"
import { factoryView } from "../factory/snapFactoryView"

interface Building { plan: PlanCard; line: SpecificationLine }

/** What the wave builds, undefined for one without a plan. */
function buildingOf(waveId: string, cards: readonly OverviewCard[]): Building | undefined {
  for (const plan of cards) {
    if (plan.kind !== "plan") continue
    const line = plan.specifications.find(({ waves }) => waves.some(({ id }) => id === waveId))
    if (line) return { plan, line }
  }
}

export function Orchestrators({ waves, plans, brainstorm, onOpenRecord }: {
  waves: readonly FactoryWaveRow[]
  plans: readonly OverviewCard[]
  brainstorm: BrainstormData
  onOpenRecord: (target: DocumentTarget, title: string, repo?: string) => void
}) {
  const openAgentWindow = useAgentWindow()
  const cardRuns = useCardRuns()
  const running = waves.filter((wave) => !isWaveFinal(wave))
  if (running.length === 0) return null
  const actionsFor = (cardId: string): OverviewActions => ({
    brainstorm,
    run: (action) => cardRuns.run(cardId, action),
    onOpenPlanDetail: (store) => openAgentWindow?.(`architect:${store}`),
    onOpenDocument: (target) => onOpenRecord(target, plans.find(({ id }) => id === target.documentId)?.title ?? ""),
    onShowDecision: (decisionId) => openSidebarTool(factoryView, decisionId),
  })
  return (
    <section aria-label="Orchestrators" className="pt-6">
      <h2 className="pb-1.5 text-xs font-medium text-ink-subtle">Orchestrators</h2>
      <ul>
        {running.map((wave) => {
          const building = buildingOf(wave.id, plans)
          const title = building?.line.specification.title ?? wave.title
          const refusal = building && cardRuns.refusalOf(building.plan.id)
          const openSpecification = () => building
            ? onOpenRecord({ documentId: building.plan.id, tab: building.line.specification.id }, building.plan.title)
            : onOpenRecord({ documentId: wave.id, tab: OVERVIEW_TAB }, title, wave.repo)
          return (
            <li key={wave.id}>
              <Disclosure contentClassName="pb-4 pl-5 pt-1" summary={<>
                <StatusDot tone={waveTone(wave)} label={waveStageLabel(wave)} />
                <span className="min-w-0 flex-1 truncate text-sm text-ink"><ConventionalTitle title={title} /></span>
                <span className="shrink-0 tabular-nums text-ink-faint">{wave.counts.done}/{wave.counts.total}</span>
              </>} actions={<>
                {openAgentWindow && <IconButton icon={Bot} label={`Open the orchestrator of ${title}`} className={LIBRARY_ICON_CLASS} onClick={() => openAgentWindow(`orchestrator:${wave.id}`)} />}
                <IconButton icon={Workflow} label={`Open the plan of ${title}`} className={LIBRARY_ICON_CLASS} onClick={openSpecification} />
              </>}>
                {refusal && <RefusalNotice refusal={refusal} onDismiss={() => cardRuns.dismiss(building.plan.id)} />}
                {building
                  ? <SpecificationDetails line={building.line} actions={actionsFor(building.plan.id)} />
                  : <p className="text-xs text-ink-muted">{waveStageLabel(wave)}</p>}
              </Disclosure>
            </li>
          )
        })}
      </ul>
    </section>
  )
}
