"use client"

import { useEffect, useState } from "react"
import { Layers } from "lucide-react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { Disclosure } from "@/components/ui/Disclosure"
import { ErrorText } from "@/components/ui/ErrorText"
import { PillTabs } from "@/components/ui/PillTabs"
import { SidePanelScroll } from "@/components/ui/SidePanel"
import { PinnedPanel } from "@/features/editor/FilePanel"
import type { FactoryAgentContext, FactoryContextPart } from "@/lib/domain/factory"
import { loadContexts, type ContextTarget } from "./agentContext"
import { categoryColor } from "./ContextUsagePopover"
import { formatCount, formatShare } from "./contextUsage"

/** The file panel's pinned tab after the brainstorm (0) and btw (1). */
const CONTEXT_TAB_ORDER = 2

/** An answer for the `request` it was loaded for; one for an older request reads as loading. */
type Load =
  | { request: number; status: "failed"; message: string }
  | { request: number; status: "loaded"; contexts: FactoryAgentContext[] }

const partColor = (part: FactoryContextPart) => categoryColor(part.stable ? "system" : "user")

function targetLabel(target: ContextTarget): string {
  return target.kind === "agent" ? target.handle : ".docs"
}

function launchLabel(context: FactoryAgentContext): string {
  return `${context.role} ${new Date(context.at).toLocaleString()}`
}

/** The parts as one bar by tokens, with a mark at the cached share when known. */
function PartsBar({ parts, totalTokens, cacheShare }: { parts: FactoryContextPart[]; totalTokens: number; cacheShare: number | null }) {
  return (
    <div aria-hidden="true" className="relative">
      <div className="flex h-3 w-full gap-px overflow-hidden rounded-full bg-hover">
        {parts.map((part, index) => (
          <div
            key={index}
            className="h-full min-w-[2px]"
            style={{ width: `${(part.tokens / Math.max(totalTokens, 1)) * 100}%`, backgroundColor: partColor(part) }}
          />
        ))}
      </div>
      {cacheShare !== null && <div className="absolute -inset-y-0.5 w-px bg-ink-muted" style={{ left: `${cacheShare * 100}%` }} />}
    </div>
  )
}

function PartRow({ part, totalTokens }: { part: FactoryContextPart; totalTokens: number }) {
  const summary = (
    <span className="flex min-w-0 flex-1 items-center gap-2">
      <span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: partColor(part) }} />
      <span className="shrink-0 text-ink">{part.name}</span>
      <span className="min-w-0 flex-1 truncate text-ink-faint">{part.source}</span>
      <span className="shrink-0 tabular-nums">{formatCount(part.tokens)}</span>
      <span className="w-9 shrink-0 text-right tabular-nums">{formatShare(part.tokens, totalTokens)}</span>
    </span>
  )
  return (
    <Disclosure summary={summary}>
      <div className="py-2 text-sm">
        <LaTeXMarkdown content={part.text} />
      </div>
    </Disclosure>
  )
}

function LaunchView({ context }: { context: FactoryAgentContext }) {
  const totalTokens = context.parts.reduce((sum, part) => sum + part.tokens, 0)
  return (
    <div className="flex flex-col gap-2">
      <p className="text-xs text-ink-muted">
        {formatCount(totalTokens)} tokens
        {context.cacheShare !== null && ` · ${formatShare(context.cacheShare, 1)} cached`}
      </p>
      <PartsBar parts={context.parts} totalTokens={totalTokens} cacheShare={context.cacheShare} />
      <div className="flex flex-col">
        {context.parts.map((part, index) => <PartRow key={index} part={part} totalTokens={totalTokens} />)}
      </div>
    </div>
  )
}

function Launches({ contexts }: { contexts: FactoryAgentContext[] }) {
  const [selected, setSelected] = useState(String(contexts.length - 1))
  const context = contexts[Number(selected)] ?? contexts[contexts.length - 1]
  return (
    <div className="flex flex-col gap-3">
      {contexts.length > 1 && (
        <PillTabs
          options={contexts.map((launch, index) => ({ value: String(index), label: launchLabel(launch) }))}
          value={selected}
          onChange={setSelected}
          className="flex-wrap"
        />
      )}
      <LaunchView context={context} />
    </div>
  )
}

/**
 * An agent's recorded first contexts or a repo's `.docs` as a tab of the tab's file panel: the newest launch's parts
 * as a bar and unfolding rows, older launches through a picker. Each new `request` reveals the tab and reloads.
 */
export function ContextPanel({ target, request, onClose }: { target: ContextTarget; request: number; onClose: () => void }) {
  const [answer, setAnswer] = useState<Load | null>(null)

  useEffect(() => {
    let isCurrent = true
    loadContexts(target).then(
      (contexts) => { if (isCurrent) setAnswer({ request, status: "loaded", contexts }) },
      (error: unknown) => { if (isCurrent) setAnswer({ request, status: "failed", message: error instanceof Error ? error.message : String(error) }) },
    )
    return () => { isCurrent = false }
  }, [target, request])

  const load = answer?.request === request ? answer : { status: "loading" as const }

  return (
    <PinnedPanel id="context" label={targetLabel(target)} icon={Layers} order={CONTEXT_TAB_ORDER} onClose={onClose} revealKey={String(request)}>
      <SidePanelScroll className="px-4 pb-3">
        <section aria-label="Context" className="flex flex-col gap-2 text-sm">
          {load.status === "loading" && <p className="text-xs text-ink-faint">Loading</p>}
          {load.status === "failed" && <ErrorText>{load.message}</ErrorText>}
          {load.status === "loaded" && load.contexts.length === 0 && <p className="text-xs text-ink-muted">No context recorded</p>}
          {load.status === "loaded" && load.contexts.length > 0 && <Launches key={request} contexts={load.contexts} />}
        </section>
      </SidePanelScroll>
    </PinnedPanel>
  )
}
