// What a user does with findings, in the overview and on a finding's page: select, fix, dismiss, reopen and clean up.
// A dismissal waits in the app's undo notice under each `findingKey`, so a view hides findings that are pending there.
"use client"

import { createContext, useContext, useState, type ComponentProps } from "react"
import { Check, EyeOff, Minus } from "lucide-react"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { ErrorText } from "@/components/ui/ErrorText"
import { DISMISSAL_WORDING, useUndoDelete } from "@/contexts/UndoDeleteContext"
import { dismissFindings, reopenFindings, startFindingsCleanUp, type FindingRef, type FindingsPanel } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { fixMessage } from "./fixMessage"

/** A finding is only unique within its exploration. */
export const findingKey = ({ exploration, id }: FindingRef) => `${exploration} ${id}`

// A row passes its whole head, a request takes the ref alone
const refOf = ({ exploration, id }: FindingRef): FindingRef => ({ exploration, id })

/** Those of collapsed sections included, which have refs alone. */
export const openFindings = ({ important, medium, explored }: FindingsPanel): FindingRef[] => [...important.refs, ...medium.refs, ...explored.refs]

/** `panel` without the open findings of `keys`. */
export function withoutFindings(panel: FindingsPanel, keys: ReadonlySet<string>): FindingsPanel {
  if (keys.size === 0) return panel
  const isKept = (finding: FindingRef) => !keys.has(findingKey(finding))
  const remaining = ({ refs, findings }: FindingsPanel["important"]) => ({ refs: refs.filter(isKept), findings: findings?.filter(isKept) ?? null })
  return { ...panel, important: remaining(panel.important), medium: remaining(panel.medium), explored: remaining(panel.explored) }
}

const describeFindings = (findings: readonly FindingRef[]) => findings.length === 1 ? findings[0].id.replace("-", " ") : `${findings.length} findings`

interface FindingActions {
  isSelected: (finding: FindingRef) => boolean
  select: (findings: readonly FindingRef[], isSelected: boolean) => void
  /** A Reopen is on its way. */
  isBusy: boolean
  /** A thread is there to take the message. */
  canFix: boolean
  fix: (findings: readonly FindingRef[]) => void
  /** Asks for the reason first. */
  dismiss: (findings: readonly FindingRef[]) => void
  reopen: (finding: FindingRef) => void
}

export const FindingActionsContext = createContext<FindingActions | null>(null)

export function useFindingActionsContext(): FindingActions {
  const actions = useContext(FindingActionsContext)
  if (actions === null) throw new Error("Findings are drawn below a FindingActionsContext")
  return actions
}

function withKeys(keys: ReadonlySet<string>, findings: readonly FindingRef[], isIncluded: boolean): ReadonlySet<string> {
  const changed = new Set(keys)
  for (const finding of findings) {
    if (isIncluded) changed.add(findingKey(finding))
    else changed.delete(findingKey(finding))
  }
  return changed
}

export function useFindingActions({ repo, onFix, onDismissed, onReopened, readAgain }: {
  repo: string
  /** Takes the message that asks for the fix; null while no thread can. */
  onFix: ((message: string) => void) | null
  /** The findings of `keys` are closed: the panel read before still lists them. */
  onDismissed: (keys: ReadonlySet<string>) => void
  onReopened?: () => void
  readAgain: () => void
}) {
  const { schedule } = useUndoDelete()
  const [selectedKeys, setSelectedKeys] = useState<ReadonlySet<string>>(new Set())
  const [dismissing, setDismissing] = useState<readonly FindingRef[] | null>(null)
  const [isBusy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // A refused write can be half done, as the backend writes one exploration after another: read the panel again
  const attempt = async (failure: string, action: () => Promise<void>) => {
    setBusy(true)
    setError(null)
    try {
      await action()
    } catch (cause) {
      setError(`${failure}: ${describeError(cause)}`)
      readAgain()
    } finally {
      setBusy(false)
    }
  }

  const actions: FindingActions = {
    isSelected: (finding) => selectedKeys.has(findingKey(finding)),
    select: (findings, isSelected) => setSelectedKeys((keys) => withKeys(keys, findings, isSelected)),
    isBusy,
    canFix: onFix !== null,
    fix: (findings) => {
      onFix?.(fixMessage(findings))
      setSelectedKeys((keys) => withKeys(keys, findings, false))
    },
    dismiss: setDismissing,
    reopen: (finding) => void attempt(`Could not reopen ${describeFindings([finding])}`, async () => {
      await reopenFindings(repo, [refOf(finding)])
      onReopened?.()
      readAgain()
    }),
  }

  const dismissWithReason = (findings: readonly FindingRef[], reason: string) => {
    const keys = findings.map(findingKey)
    setDismissing(null)
    schedule(keys, describeFindings(findings), async () => {
      await dismissFindings(repo, findings.map(refOf), reason)
      onDismissed(new Set(keys))
    }, undefined, DISMISSAL_WORDING)
  }

  return {
    actions,
    error,
    /** Drops from the selection what `panel`, just read, no longer lists as open. */
    keepOpenSelected: (panel: FindingsPanel) => {
      const openKeys = new Set(openFindings(panel).map(findingKey))
      setSelectedKeys((keys) => new Set([...keys].filter((key) => openKeys.has(key))))
    },
    dialog: (
      <FloatingWindow open={dismissing !== null} variant="dialog" onClose={() => setDismissing(null)} icon={EyeOff} title={`Dismiss ${describeFindings(dismissing ?? [])}`}>
        {dismissing !== null && <DismissForm onCancel={() => setDismissing(null)} onDismiss={(reason) => dismissWithReason(dismissing, reason)} />}
      </FloatingWindow>
    ),
  }
}

function DismissForm({ onCancel, onDismiss }: { onCancel: () => void; onDismiss: (reason: string) => void }) {
  const [reason, setReason] = useState("")
  return (
    <form onSubmit={(event) => { event.preventDefault(); onDismiss(reason.trim()) }} className="flex flex-col gap-3">
      <label className="flex flex-col gap-1 text-xs text-ink-subtle">
        Reason (optional)
        <input
          autoFocus autoComplete="off" value={reason} onChange={(event) => setReason(event.target.value)}
          className="w-full rounded-lg border border-divider px-3 py-2 text-sm text-ink outline-none focus:border-divider-strong"
        />
      </label>
      <div className="flex justify-end gap-1">
        <ActionButton onClick={onCancel}>Cancel</ActionButton>
        <ActionButton type="submit" className="text-ink">Dismiss</ActionButton>
      </div>
    </form>
  )
}

function ActionButton({ className, ...props }: ComponentProps<"button">) {
  return (
    <button
      type="button" {...props}
      className={cn("shrink-0 rounded px-1.5 py-0.5 text-xs text-ink-muted hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-50", className)}
    />
  )
}

export function OpenFindingButtons({ finding }: { finding: FindingRef }) {
  const { isBusy, canFix, fix, dismiss } = useFindingActionsContext()
  const name = describeFindings([finding])
  return <>
    <ActionButton aria-label={`Fix ${name}`} disabled={isBusy || !canFix} title={canFix ? undefined : "Open a chat of this repository to fix it there"} onClick={() => fix([finding])}>Fix</ActionButton>
    <ActionButton aria-label={`Dismiss ${name}`} onClick={() => dismiss([finding])}>Dismiss</ActionButton>
  </>
}

export function ReopenButton({ finding }: { finding: FindingRef }) {
  const { isBusy, reopen } = useFindingActionsContext()
  return <ActionButton aria-label={`Reopen ${describeFindings([finding])}`} disabled={isBusy} onClick={() => reopen(finding)}>Reopen</ActionButton>
}

export function SelectFindings({ findings, label, className }: { findings: readonly FindingRef[]; label: string; className?: string }) {
  const { isSelected, select } = useFindingActionsContext()
  const selectedCount = findings.filter(isSelected).length
  const isEverySelected = findings.length > 0 && selectedCount === findings.length
  const isPartlySelected = selectedCount > 0 && !isEverySelected
  const Mark = isPartlySelected ? Minus : Check
  return (
    <span className={cn("relative h-3.5 w-3.5 shrink-0", className)}>
      <input
        type="checkbox" aria-label={label} checked={isEverySelected} disabled={findings.length === 0}
        ref={(box) => { if (box) box.indeterminate = isPartlySelected }}
        onChange={() => select(findings, !isEverySelected)}
        className="block h-full w-full cursor-pointer appearance-none rounded-[3px] border border-ink-faint hover:border-ink focus-visible:outline-offset-1 disabled:cursor-default disabled:opacity-40"
      />
      {selectedCount > 0 && <Mark aria-hidden strokeWidth={3} className="pointer-events-none absolute inset-0.5 h-2.5 w-2.5 text-ink" />}
    </span>
  )
}

export function SelectionControls({ open }: { open: readonly FindingRef[] }) {
  const { isSelected, isBusy, fix, dismiss } = useFindingActionsContext()
  const selected = open.filter(isSelected)
  return (
    <div role="group" aria-label="Selected findings" className="flex min-h-6 items-center gap-1.5 text-xs text-ink-subtle">
      <SelectFindings findings={open} label="Select all findings" />
      {selected.length === 0 ? <span>All</span> : <>
        <span className="tabular-nums">{`${selected.length} selected`}</span>
        <ActionButton disabled={isBusy} onClick={() => fix(selected)}>Fix</ActionButton>
        <ActionButton onClick={() => dismiss(selected)}>Dismiss</ActionButton>
      </>}
    </div>
  )
}

/** Starts the explainer's run over all open findings; `isReady` says it is known whether one runs. */
export function CleanUpButton({ repo, isReady, isRunning, onAnswered }: {
  repo: string
  isReady: boolean
  isRunning: boolean
  onAnswered: (isStarted: boolean) => void
}) {
  const [isStarting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const start = async () => {
    setStarting(true)
    setError(null)
    try {
      await startFindingsCleanUp(repo)
      onAnswered(true)
    } catch (cause) {
      setError(`Could not start the clean-up: ${describeError(cause)}`)
      onAnswered(false)
    } finally {
      setStarting(false)
    }
  }
  const isBusy = isRunning || isStarting
  return <>
    <ActionButton disabled={!isReady || isBusy} onClick={() => void start()} className="ml-auto">{isBusy ? "Cleaning up…" : "Clean up"}</ActionButton>
    <ErrorText className="order-last basis-full text-right">{error}</ErrorText>
  </>
}
