// What a user does with findings of the Findings panel: select, fix, dismiss and reopen them, and start the explainer's clean-up.
// - `useFindingActions` holds the state for one panel; rows and headings reach it through `FindingActionsContext`
// - Works on refs, as a collapsed section has no more; only Fix reads details, fresh when it is pressed
// - A dismissal waits in `UndoDeleteContext` under each `findingKey`: the panel hides findings while they are pending there
// - The backend writes one exploration after another, so a refused write can be half done: every refusal reads the panel again
"use client"

import { createContext, useContext, useState, type ComponentProps } from "react"
import { Check, EyeOff, Minus } from "lucide-react"
import { Dialog } from "@/components/ui/Dialog"
import { ErrorText } from "@/components/ui/ErrorText"
import { DISMISSAL_WORDING, useUndoDelete } from "@/contexts/UndoDeleteContext"
import { dismissFindings, readFindingDetails, reopenFindings, startFindingsCleanUp, type FindingRef, type FindingsPanel } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { fixMessage } from "./fixMessage"

/** A finding is only unique within its exploration. */
export const findingKey = ({ exploration, id }: FindingRef) => `${exploration} ${id}`

/** What a request names a finding by: a row passes its whole head. */
const refOf = ({ exploration, id }: FindingRef): FindingRef => ({ exploration, id })

/** The panel's open findings, those of collapsed sections included. */
export const openFindings = ({ important, medium, explored }: FindingsPanel): FindingRef[] => [...important.refs, ...medium.refs, ...explored.refs]

/** `panel` without the open findings of `keys`. */
export function withoutFindings(panel: FindingsPanel, keys: ReadonlySet<string>): FindingsPanel {
  if (keys.size === 0) return panel
  const isKept = (finding: FindingRef) => !keys.has(findingKey(finding))
  const remaining = ({ refs, findings }: FindingsPanel["important"]) => ({ refs: refs.filter(isKept), findings: findings?.filter(isKept) ?? null })
  return { ...panel, important: remaining(panel.important), medium: remaining(panel.medium), explored: remaining(panel.explored) }
}

/** "finding 3" for one, "5 findings" for more. */
const describeFindings = (findings: readonly FindingRef[]) => findings.length === 1 ? findings[0].id.replace("-", " ") : `${findings.length} findings`

interface FindingActions {
  isSelected: (finding: FindingRef) => boolean
  select: (findings: readonly FindingRef[], isSelected: boolean) => void
  /** Whether the finding's details are unfolded; kept here so that a finding that moves or comes back stays open. */
  isUnfolded: (finding: FindingRef) => boolean
  setUnfolded: (finding: FindingRef, isUnfolded: boolean) => void
  /** A Fix or Reopen is on its way. */
  isBusy: boolean
  fix: (findings: readonly FindingRef[]) => void
  /** Asks for the reason first. */
  dismiss: (findings: readonly FindingRef[]) => void
  reopen: (finding: FindingRef) => void
}

export const FindingActionsContext = createContext<FindingActions | null>(null)

function useFindingActionsContext(): FindingActions {
  const actions = useContext(FindingActionsContext)
  if (actions === null) throw new Error("Findings are drawn below a FindingActionsContext")
  return actions
}

/** `keys` with those of `findings` added or removed. */
function withKeys(keys: ReadonlySet<string>, findings: readonly FindingRef[], isIncluded: boolean): ReadonlySet<string> {
  const changed = new Set(keys)
  for (const finding of findings) {
    if (isIncluded) changed.add(findingKey(finding))
    else changed.delete(findingKey(finding))
  }
  return changed
}

/** The actions on the findings of repository `repo`, the dialog they ask in and why the last one failed. */
export function useFindingActions({ repo, onFix, onDismissed, readAgain }: {
  repo: string
  /** Takes the message that asks for the fix. */
  onFix: (message: string) => void
  /** The findings of `keys` are closed: the panel read before still lists them. */
  onDismissed: (keys: ReadonlySet<string>) => void
  readAgain: () => void
}) {
  const { schedule } = useUndoDelete()
  const [selectedKeys, setSelectedKeys] = useState<ReadonlySet<string>>(new Set())
  const [unfoldedKeys, setUnfoldedKeys] = useState<ReadonlySet<string>>(new Set())
  const [dismissing, setDismissing] = useState<readonly FindingRef[] | null>(null)
  const [isBusy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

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
    isUnfolded: (finding) => unfoldedKeys.has(findingKey(finding)),
    setUnfolded: (finding, isUnfolded) => setUnfoldedKeys((keys) => withKeys(keys, [finding], isUnfolded)),
    isBusy,
    fix: (findings) => void attempt(`Could not read ${describeFindings(findings)}`, async () => {
      onFix(fixMessage(await readFindingDetails(repo, findings.map(refOf))))
      setSelectedKeys((keys) => withKeys(keys, findings, false))
    }),
    dismiss: setDismissing,
    reopen: (finding) => void attempt(`Could not reopen ${describeFindings([finding])}`, async () => {
      await reopenFindings(repo, [refOf(finding)])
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
      <Dialog open={dismissing !== null} onClose={() => setDismissing(null)} icon={EyeOff} title={`Dismiss ${describeFindings(dismissing ?? [])}`}>
        {dismissing !== null && <DismissForm onCancel={() => setDismissing(null)} onDismiss={(reason) => dismissWithReason(dismissing, reason)} />}
      </Dialog>
    ),
  }
}

function DismissForm({ onCancel, onDismiss }: { onCancel: () => void; onDismiss: (reason: string) => void }) {
  const [reason, setReason] = useState("")
  return (
    <form onSubmit={(event) => { event.preventDefault(); onDismiss(reason.trim()) }} className="flex flex-col gap-3 px-5 pb-5">
      <label className="flex flex-col gap-1 text-xs text-ink-subtle">
        Reason (optional)
        <input
          autoFocus autoComplete="off" value={reason} onChange={(event) => setReason(event.target.value)}
          className="w-full rounded-lg border border-divider bg-surface/60 px-3 py-2 text-sm text-ink outline-none focus:border-ink-muted"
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
      className={cn("shrink-0 rounded px-1.5 py-0.5 text-xs text-ink-muted hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-50", className)}
    />
  )
}

/** Fix and Dismiss of one open finding. */
export function OpenFindingButtons({ finding }: { finding: FindingRef }) {
  const { isBusy, fix, dismiss } = useFindingActionsContext()
  const name = describeFindings([finding])
  return <>
    <ActionButton aria-label={`Fix ${name}`} disabled={isBusy} onClick={() => fix([finding])}>Fix</ActionButton>
    <ActionButton aria-label={`Dismiss ${name}`} onClick={() => dismiss([finding])}>Dismiss</ActionButton>
  </>
}

export function ReopenButton({ finding }: { finding: FindingRef }) {
  const { isBusy, reopen } = useFindingActionsContext()
  return <ActionButton aria-label={`Reopen ${describeFindings([finding])}`} disabled={isBusy} onClick={() => reopen(finding)}>Reopen</ActionButton>
}

/** Whether `finding` starts unfolded, and what records a change. */
export function useUnfolded(finding: FindingRef) {
  const { isUnfolded, setUnfolded } = useFindingActionsContext()
  return { defaultOpen: isUnfolded(finding), onOpenChange: (isOpen: boolean) => setUnfolded(finding, isOpen) }
}

/** Selects all of `findings` at once, half checked while only some are. */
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
        className="block h-full w-full cursor-pointer appearance-none rounded-[3px] border border-ink-faint hover:border-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-offset-1 focus-visible:outline-ink-muted disabled:cursor-default disabled:opacity-40"
      />
      {selectedCount > 0 && <Mark aria-hidden strokeWidth={3} className="pointer-events-none absolute inset-0.5 h-2.5 w-2.5 text-ink" />}
    </span>
  )
}

/** Selects every open finding of the panel, with the number selected and what can be done with those. */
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

/** Starts the explainer's run over all open findings, once `isReady`: whether one runs is known. A refusal takes a line of its own in the wrapping row. */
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
