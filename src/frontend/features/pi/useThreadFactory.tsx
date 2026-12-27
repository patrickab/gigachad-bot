// The factory part of a Pi tab's thread (contract thread-tab-parts): the Factory panel and its tab in the file
// panel for `ThreadView`'s `aside`, and the top bar's active agents.
// - The thread's factory work, under every id it may be recorded by, comes from `useThreadWork`
// - `header.cost` is what the factory ran for the thread (under any of these ids) cost, null while no read knows it
// - Shown only under an agent window host; the button always, the panel only while the thread has factory work (brainstorm or waves) or an error
// - `FactorySidebar` loads when it first shows; it takes `revealKey` on mount, so the click that loads it reveals it too
// - Text of a plan, specification or idea in the panel is asked about and commented on with this thread (`PlanDiscussion`)
// - Consumes `useThreadWork`, `FactorySidebar` and `callFactory("brainstorm.open")`
"use client"

import dynamic from "next/dynamic"
import { Factory } from "lucide-react"
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { ErrorBoundary } from "@/components/ui/ErrorBoundary"
import { PanelLauncher, usePanelTabShown } from "@/features/editor/FilePanel"
import { callFactory } from "@/lib/client"
import { cancelInteraction, startInteraction } from "@/lib/perf"
import { useUserSetting } from "@/lib/settings/userSettings"
import type { FactoryAgentRow } from "@/lib/domain/factory"
import { useAgentWindow } from "@/features/factory/panel/agentWindow"
import type { PlanDiscussion } from "@/features/factory/panel/BrainstormDocument"
import { FACTORY_TAB_ID } from "@/features/factory/panel/factoryTab"
import { piDraftKey } from "./composerInput"
import type { PiPanelHeader } from "./PiTopBar"
import { forkOf, ThreadAsk } from "./ThreadAsk"
import { useThreadWork } from "./useThreadWork"
import { describeError } from "@/lib/utils"

const LazyFactorySidebar = dynamic(
  () => import("@/features/factory/panel/FactorySidebar").then((m) => ({ default: m.FactorySidebar })),
  { ssr: false },
)

/** Last of the file panel's lasting tabs, after the preview (2). */
const FACTORY_LAUNCHER_ORDER = 3

export interface ThreadFactory {
  /** The Factory button and panel, null without an agent window host. */
  aside: ReactNode | null
  header: Pick<PiPanelHeader, "activeAgents"> & {
    /** Dollars the factory's agents cost for the thread, null while unknown. */
    cost: number | null
  }
}

/** The Factory panel and top bar fields of thread `threadId`, whose folder is `repo`. */
export function useThreadFactory(threadId: string, repo: string): ThreadFactory {
  const isFactoryShown = useAgentWindow() !== null
  const { origin, otherOwnIds, waves, brainstorm, activeAgents, cost, isRead, error: readError, refresh } = useThreadWork(threadId)

  // Counts the owner's clicks: the panel reveals its tab on each, also when it mounts once the brainstorm exists
  const [factoryRequests, setFactoryRequests] = useState(0)
  const [openError, setOpenError] = useState<string | null>(null)
  const [panelTab] = useUserSetting("factory_panel_tab")
  const isPanelTabShown = usePanelTabShown(FACTORY_TAB_ID)
  // Plans put out of sight while they load would otherwise record the time they were hidden
  useEffect(() => isPanelTabShown ? () => cancelInteraction("open_plans") : undefined, [isPanelTabShown])
  // A thread without a brainstorm gets one first: the panel's brainstorm is where its factory work starts
  const openFactory = useCallback(async () => {
    if (panelTab === "plans" && !isPanelTabShown) startInteraction("open_plans")
    try {
      // Before every id was read, or after a failed read, opening would re-point an existing brainstorm at the thread's folder
      if (!brainstorm && isRead) {
        await callFactory("brainstorm.open", { repo }, { origin })
        refresh()
      }
      setOpenError(null)
    } catch (cause) {
      console.error("brainstorm.open failed", cause)
      cancelInteraction("open_plans")
      setOpenError(`brainstorm.open failed: ${describeError(cause)}`)
    }
    setFactoryRequests((count) => count + 1)
  }, [panelTab, isPanelTabShown, brainstorm, isRead, repo, origin, refresh])

  // Comments on a plan wait above this thread's composer; a question goes to a fork of it, which knows the plan's background
  const discussion = useMemo<PlanDiscussion>(() => ({
    recipient: piDraftKey(threadId),
    renderAsk: (ask) => <ThreadAsk {...ask} open={forkOf(() => Promise.resolve(threadId))} />,
  }), [threadId])

  const error = openError ?? readError
  const hasFactoryWork = brainstorm !== null || waves.length > 0
  const isPanelShown = hasFactoryWork || openError !== null
  const revealKey = factoryRequests > 0 ? String(factoryRequests) : null
  const panel = isPanelShown
    ? <ErrorBoundary resetLabel="Reload factory panel"><LazyFactorySidebar factory={{ brainstorm, waves }} origin={origin} otherOwnIds={otherOwnIds} revealKey={revealKey} error={error} discussion={discussion} /></ErrorBoundary>
    : null
  const aside = isFactoryShown
    ? <><PanelLauncher id={FACTORY_TAB_ID} label="Factory" icon={Factory} order={FACTORY_LAUNCHER_ORDER} onOpen={() => void openFactory()} />{panel}</>
    : null
  return { aside, header: { activeAgents, cost } }
}
