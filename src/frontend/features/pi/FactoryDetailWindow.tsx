// Floats the detail of a factory tree row: an orchestrator from the listed orchestrators, a reviewer via `waves.get`,
// an architect row's plan via `plans.get` (its `id` is the plan's store). Markdown comes from ./factoryDetail.
// - A read happens once per row id; a stale answer for a previous id is dropped
// - A `plans.get` answer passes `parseFactoryAnswer` (contract factory-answer-parser): a rejected one shows as the read's error
"use client"

import { useEffect, useState, type ReactNode } from "react"
import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { callFactory } from "@/lib/backend/api"
import type { FactoryOrchestrator, FactoryPlan, FactoryWaveDetail } from "@/lib/domain/factory"
import { parseFactoryAnswer } from "@/lib/domain/factoryAnswers"
import { orchestratorDetail, planDetail, reviewerDetail } from "./factoryDetail"

/** A row's detail the panel floats; a task row opens the task brief through `onOpenTask` instead. An architect row's `id` is its plan's store. */
export type FactoryDetailTarget = { kind: "orchestrator" | "reviewer" | "architect"; id: string }

const KIND_LABEL: Record<FactoryDetailTarget["kind"], string> = { orchestrator: "Orchestrator", reviewer: "Reviewer", architect: "Plan" }

function DetailFrame({ label, subject, onClose, children }: { label: string; subject: string; onClose: () => void; children: ReactNode }) {
  return (
    <FloatingWindow onClose={onClose} label={label} panelClassName="max-w-3xl">
      <header className="flex items-center gap-3 border-b border-divider/50 px-6 py-3 text-sm">
        <span className="font-medium text-ink">{label}</span>
        <span className="min-w-0 flex-1 truncate text-ink-muted">{subject}</span>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto scrollbar-thin">
        <article className="px-10 py-8 text-sm leading-relaxed text-ink">{children}</article>
      </div>
    </FloatingWindow>
  )
}

type Read<T> = { value: T } | { error: string } | null

/** Reads once per `key`; null while reading. */
function useFactoryRead<T>(key: string, read: () => Promise<T>): Read<T> {
  const [result, setResult] = useState<{ key: string; read: Read<T> }>({ key, read: null })
  useEffect(() => {
    let isCurrent = true
    read().then(
      (value) => { if (isCurrent) setResult({ key, read: { value } }) },
      (error: unknown) => { if (isCurrent) setResult({ key, read: { error: error instanceof Error ? error.message : String(error) } }) },
    )
    return () => { isCurrent = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `key` identifies the read
  }, [key])
  return result.key === key ? result.read : null
}

function ReadBody<T>({ read, render }: { read: Read<T>; render: (value: T) => string }) {
  if (read === null) return <p className="text-ink-muted">Loading…</p>
  if ("error" in read) return <ErrorText>{read.error}</ErrorText>
  return <LaTeXMarkdown content={render(read.value)} />
}

function OrchestratorDetail({ wave, orchestrators, onClose }: { wave: string; orchestrators: readonly FactoryOrchestrator[]; onClose: () => void }) {
  const orchestrator = orchestrators.find((entry) => entry.wave === wave)
  if (!orchestrator) return null
  return (
    <DetailFrame label={KIND_LABEL.orchestrator} subject={orchestrator.tag} onClose={onClose}>
      <LaTeXMarkdown content={orchestratorDetail(orchestrator)} />
    </DetailFrame>
  )
}

function ReviewerDetail({ wave, onClose }: { wave: string; onClose: () => void }) {
  const read = useFactoryRead(wave, () => callFactory<{ wave: FactoryWaveDetail }>("waves.get", { id: wave }))
  const subject = read !== null && "value" in read ? read.value.wave.tag : ""
  return (
    <DetailFrame label={KIND_LABEL.reviewer} subject={subject} onClose={onClose}>
      <ReadBody read={read} render={(answer) => reviewerDetail(answer.wave)} />
    </DetailFrame>
  )
}

/** The plan of `store`; an answer the parser rejects throws its problem line. */
async function readPlan(store: string): Promise<FactoryPlan> {
  const value = await callFactory<unknown>("plans.get", { plan: store })
  const parsed = parseFactoryAnswer("plans.get", value)
  if (parsed.ok) return parsed.answer
  console.error(parsed.problem, value)
  throw new Error(parsed.problem)
}

function PlanDetail({ store, onClose }: { store: string; onClose: () => void }) {
  const read = useFactoryRead(store, () => readPlan(store))
  return (
    <DetailFrame label={KIND_LABEL.architect} subject={store} onClose={onClose}>
      <ReadBody read={read} render={planDetail} />
    </DetailFrame>
  )
}

/** The detail of a tree row in a floating window; Escape and a click on the backdrop call `onClose`. */
export function FactoryDetailWindow({ target, orchestrators, onClose }: { target: FactoryDetailTarget; orchestrators: readonly FactoryOrchestrator[]; onClose: () => void }) {
  switch (target.kind) {
    case "orchestrator": return <OrchestratorDetail wave={target.id} orchestrators={orchestrators} onClose={onClose} />
    case "reviewer": return <ReviewerDetail wave={target.id} onClose={onClose} />
    case "architect": return <PlanDetail store={target.id} onClose={onClose} />
  }
}
