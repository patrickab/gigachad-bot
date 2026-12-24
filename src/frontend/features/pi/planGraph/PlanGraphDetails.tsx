// The strip of the plan graph's selected card: what the card may shorten in full, its links in both directions, and for a plan
// the changes the factory allows now.
// - Mounted by the graph view, keyed by node id, in a box of any width from 200 px up; it scrolls once it is taller than its box
// - `node.actions` alone decides what is offered, the factory alone judges a change: a refusal is shown as given
// - The shown links are always those of `work`, never a local copy, so a refused change has nothing to undo
// - A change of links sends the whole stored list (contract plan-links), built from `node.after`
// - `work` leaves a link to a deleted plan out, so it has no row to remove; sending the shown links again drops it. A stuck plan
//   offers that whatever holds it, since only `why` names the cause and it is text for the owner
// - Escape closes the innermost open part: the plan picker (by itself), the new link, the strip
// Works with ./planGraphModel (links, candidates, words of a state) and the shared picker (components/ui/CommandPicker).
"use client"

import { useId, useRef, useState, type FormEvent, type KeyboardEvent, type ReactElement, type ReactNode } from "react"
import { Check, Circle, Plus, X } from "lucide-react"
import { CommandPicker, type PickerGroup } from "@/components/ui/CommandPicker"
import { ErrorText } from "@/components/ui/ErrorText"
import { IconButton } from "@/components/ui/IconButton"
import { usePillPopover, type PillPopoverState } from "@/components/ui/PillPopover"
import type { WorkGraph, WorkKind, WorkLink, WorkNode } from "agent-factory/answers"
import { cn, describeError } from "@/lib/utils"
import { linkCandidates, linkLines, relationsOf, stateLook, type GraphRelation } from "./planGraphModel"
import { StateDot } from "./StateDot"

export interface PlanChanges { approved?: "yes" | "no"; after?: string[] }

interface PlanGraphDetailsProps {
  work: WorkGraph
  node: WorkNode
  /** Agents at work, time and cost, as far as known. */
  figures: string[]
  onSelect: (id: string) => void
  onClose: () => void
  /** Settles after the re-read; rejects with the factory's refusal, which the details show as given. */
  changePlan: (planId: string, changes: PlanChanges) => Promise<void>
  /** Opens the existing details of the node; null when it has none to open. */
  openDetails: (() => void) | null
}

const KIND_LABELS: Record<WorkKind, string> = { plan: "Plan", wave: "Wave", task: "Task" }
/** What a node's progress counts; a task has none. */
const PART_LABELS: Record<WorkKind, string> = { plan: "specifications", wave: "tasks", task: "parts" }

const FOCUS_CLASS = "focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted"
const BUTTON_CLASS = cn("h-7 shrink-0 rounded-md px-2 text-ink-muted ring-1 ring-inset ring-ink-muted/40 transition-colors hover:bg-hover hover:text-ink disabled:pointer-events-none disabled:opacity-40", FOCUS_CLASS)
const READABLE_TEXT_CLASS = "max-w-[90ch] whitespace-pre-wrap break-words"

/** The selected node's strip. */
export function PlanGraphDetails({ work, node, figures, onSelect, onClose, changePlan, openDetails }: PlanGraphDetailsProps): ReactElement {
  const [isChanging, setIsChanging] = useState(false)
  const [refusal, setRefusal] = useState<string | null>(null)
  const [newLinkId, setNewLinkId] = useState<string | null>(null)
  const picker = usePillPopover()
  const stripRef = useRef<HTMLElement>(null)
  const { waitsFor, neededBy } = relationsOf(work, node.id)
  const canEditLinks = node.actions.includes("edit_links")
  const mayHoldDeletedLinks = canEditLinks && node.state === "stuck"

  /** Runs one change at a time: true once the factory accepted it, false with its refusal shown. */
  const change = async (changes: PlanChanges): Promise<boolean> => {
    if (isChanging) return false
    // The pressed button is disabled now and would drop the focus, and Escape with it, out of the strip
    if (document.activeElement instanceof HTMLButtonElement) stripRef.current?.focus()
    setIsChanging(true)
    setRefusal(null)
    try {
      await changePlan(node.id, changes)
      return true
    } catch (failure) {
      setRefusal(describeError(failure))
      return false
    } finally {
      setIsChanging(false)
    }
  }
  const changeLinks = (links: Pick<WorkLink, "id" | "reason">[]) => change({ after: linkLines(links) })

  const closeNewLink = () => {
    setNewLinkId(null)
    picker.triggerRef.current?.focus()
  }
  const addLink = async (id: string, reason: string) => {
    if (await changeLinks([...node.after, { id, reason }])) closeNewLink()
  }
  const removeLink = async (id: string) => {
    if (await changeLinks(node.after.filter((link) => link.id !== id))) picker.triggerRef.current?.focus()
  }

  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.key !== "Escape" || picker.open) return
    event.preventDefault()
    event.stopPropagation()
    if (newLinkId !== null) closeNewLink()
    else onClose()
  }

  return (
    // Focusable, so whoever mounts the strip can move the focus into it and Escape arrives here
    <section ref={stripRef} aria-label={node.title} tabIndex={-1} onKeyDown={handleKeyDown}
      className="@container flex max-h-full min-w-0 flex-col gap-2 overflow-y-auto p-2 text-xs text-ink-muted outline-none">
      <div className="flex min-w-0 flex-col gap-1">
        <div className="flex min-w-0 items-start gap-1">
          <NodeFacts node={node} figures={figures} />
          <IconButton icon={X} label="Close" onClick={onClose} />
        </div>
        <h3 className={cn(READABLE_TEXT_CLASS, "font-medium text-ink")}>{node.title}</h3>
      </div>
      <div className="flex min-w-0 flex-wrap items-center gap-1.5 empty:hidden">
        {node.actions.map((action) => (
          <PlanAction key={action} action={action} isDisabled={isChanging} onChange={(changes) => void change(changes)} />
        ))}
        {openDetails && <button type="button" onClick={openDetails} className={BUTTON_CLASS}>Open {KIND_LABELS[node.kind].toLowerCase()}</button>}
      </div>
      {refusal !== null && <div ref={revealOnMount}><ErrorText className={READABLE_TEXT_CLASS}>{refusal}</ErrorText></div>}
      {node.why !== null && <p className={READABLE_TEXT_CLASS}>{node.why}</p>}
      <div className="grid min-w-0 grid-cols-1 gap-x-6 gap-y-2 empty:hidden @xl:grid-cols-2">
        {(waitsFor.length > 0 || canEditLinks) && (
          <Relations label="Waits for" relations={waitsFor} onSelect={onSelect}
            onRemove={canEditLinks ? (id) => void removeLink(id) : null} isDisabled={isChanging}>
            {mayHoldDeletedLinks && (
              <button type="button" disabled={isChanging} onClick={() => void changeLinks(node.after)} className={cn(BUTTON_CLASS, "self-start")}>
                Drop links to deleted plans
              </button>
            )}
            {canEditLinks && (
              <LinkAdder candidates={linkCandidates(work, node.id)} picker={picker} pickedId={newLinkId} onPick={setNewLinkId}
                onAdd={(id, reason) => void addLink(id, reason)} onCancel={closeNewLink} isDisabled={isChanging} />
            )}
          </Relations>
        )}
        {neededBy.length > 0 && <Relations label="Needed by" relations={neededBy} onSelect={onSelect} />}
      </div>
    </section>
  )
}

/** Brings what a control caused into view: in a long strip it can lie outside the scrolled part. */
function revealOnMount(element: HTMLElement | null) {
  element?.scrollIntoView?.({ block: "nearest" })
}

/** The node's kind, state, progress and figures in words. */
function NodeFacts({ node, figures }: { node: WorkNode; figures: string[] }) {
  const { label, tone } = stateLook(node.state)
  return (
    <div className="flex min-w-0 flex-1 flex-wrap items-center gap-x-2 py-1.5">
      <span className="text-ink-subtle">{KIND_LABELS[node.kind]}</span>
      <span className="flex min-w-0 items-center gap-1.5">
        <StateDot tone={tone} />
        <span className="min-w-0 break-words">{label}</span>
      </span>
      {node.progress && (
        <span className="tabular-nums text-ink-subtle">{node.progress.done} of {node.progress.total} {PART_LABELS[node.kind]}</span>
      )}
      {figures.length > 0 && <span className="tabular-nums text-ink-subtle">{figures.join(" · ")}</span>}
    </div>
  )
}

/** One entry of the plan's `actions`; `edit_links` has its controls at the links, an action of a newer factory is only named. */
function PlanAction({ action, isDisabled, onChange }: { action: string; isDisabled: boolean; onChange: (changes: PlanChanges) => void }) {
  switch (action) {
    case "approve":
      return <button type="button" disabled={isDisabled} onClick={() => onChange({ approved: "yes" })} className={BUTTON_CLASS}>Approve</button>
    case "withdraw":
      return <button type="button" disabled={isDisabled} onClick={() => onChange({ approved: "no" })} className={BUTTON_CLASS}>Withdraw approval</button>
    case "edit_links":
      return null
    default:
      return <span className="min-w-0 break-words text-ink-subtle">{action}</span>
  }
}

/** One direction of the node's links; `children` follow the list. */
function Relations({ label, relations, onSelect, onRemove = null, isDisabled = false, children }: {
  label: string
  relations: GraphRelation[]
  onSelect: (id: string) => void
  /** null: the links cannot be changed here. */
  onRemove?: ((id: string) => void) | null
  isDisabled?: boolean
  children?: ReactNode
}) {
  const headingId = useId()
  return (
    <div className="flex min-w-0 flex-col gap-0.5">
      <h4 id={headingId} className="text-[11px] text-ink-subtle">{label}</h4>
      {relations.length > 0 && (
        <ul aria-labelledby={headingId} className="flex min-w-0 flex-col">
          {relations.map(({ node, reason, fulfilled }) => (
            <li key={node.id} className="flex min-w-0 items-start gap-1.5">
              <FulfilmentMark isFulfilled={fulfilled} />
              <div className="min-w-0 flex-1 py-1.5">
                <button type="button" onClick={() => onSelect(node.id)}
                  className={cn("max-w-full break-words rounded text-left underline-offset-2 hover:text-ink hover:underline", FOCUS_CLASS)}>
                  {node.title}
                </button>
                {reason !== null && <p className="break-words text-ink-subtle">{reason}</p>}
              </div>
              {onRemove && <IconButton icon={X} label={`Remove link to ${node.title}`} disabled={isDisabled} onClick={() => onRemove(node.id)} />}
            </li>
          ))}
        </ul>
      )}
      {children}
    </div>
  )
}

function FulfilmentMark({ isFulfilled }: { isFulfilled: boolean }) {
  const Icon = isFulfilled ? Check : Circle
  return (
    <span role="img" aria-label={isFulfilled ? "Fulfilled" : "Not fulfilled"} className="flex h-7 w-3 shrink-0 items-center justify-center">
      <Icon aria-hidden className={isFulfilled ? "h-3 w-3 text-diff-added" : "h-2 w-2 text-ink-faint"} />
    </span>
  )
}

/** The plans not finished first: a link to a finished one holds nothing back, and most plans are finished. */
function candidateGroups(candidates: WorkNode[]): PickerGroup<WorkNode>[] {
  const isFinished = (plan: WorkNode) => plan.state === "done"
  return [
    { key: "unfinished", label: "Not finished", items: candidates.filter((plan) => !isFinished(plan)) },
    { key: "finished", label: "Finished", items: candidates.filter(isFinished) },
  ]
}

/** Picks one of the possible plans, then takes an optional reason for the link to it. */
function LinkAdder({ candidates, picker, pickedId, onPick, onAdd, onCancel, isDisabled }: {
  candidates: WorkNode[]
  picker: PillPopoverState
  pickedId: string | null
  onPick: (id: string) => void
  onAdd: (id: string, reason: string) => void
  onCancel: () => void
  isDisabled: boolean
}) {
  const [placement, setPlacement] = useState<"above" | "below">("above")
  /** Opens the list on the trigger's roomier side: the trigger scrolls with the strip to any height of the window. */
  const show = () => {
    const triggerTop = picker.triggerRef.current?.getBoundingClientRect().top ?? 0
    setPlacement(triggerTop > window.innerHeight / 2 ? "above" : "below")
    picker.show()
  }
  // A re-read can take the picked plan out of the possible ones
  const picked = candidates.find((plan) => plan.id === pickedId)
  return (
    <div className="flex min-w-0 flex-col items-start gap-1.5">
      <CommandPicker<WorkNode>
        popover={{ ...picker, show }}
        placement={placement}
        triggerLabel="Add link"
        triggerContent={<><Plus aria-hidden className="h-3 w-3 shrink-0" />Add link</>}
        triggerClassName={cn("-ml-0.5 rounded-md px-1", FOCUS_CLASS)}
        label="Plans"
        groups={candidateGroups(candidates)}
        itemKey={(plan) => plan.id}
        searchPlaceholder="Search plans"
        searchText={(plan) => plan.title}
        renderItem={(plan) => <span className="min-w-0 flex-1 break-words">{plan.title}</span>}
        emptyText="No plan to link"
        onPick={(plan) => { onPick(plan.id); return true }}
        // From the trigger to the window's edge at most: the strip can be a narrow panel at the right
        panelClassName="right-2 max-h-[40vh] w-auto max-w-96"
      />
      {picked && <NewLink key={picked.id} plan={picked} onAdd={(reason) => onAdd(picked.id, reason)} onCancel={onCancel} isDisabled={isDisabled} />}
    </div>
  )
}

function NewLink({ plan, onAdd, onCancel, isDisabled }: {
  plan: WorkNode
  onAdd: (reason: string) => void
  onCancel: () => void
  isDisabled: boolean
}) {
  const [reason, setReason] = useState("")
  const submit = (event: FormEvent) => {
    event.preventDefault()
    onAdd(reason)
  }
  return (
    <form ref={revealOnMount} aria-label="New link" onSubmit={submit} className="flex w-full min-w-0 flex-col gap-1.5">
      <p className="break-words text-ink">{plan.title}</p>
      <input autoFocus aria-label="Reason" placeholder="Reason" value={reason} readOnly={isDisabled}
        onChange={(event) => setReason(event.target.value)}
        className="h-7 w-full min-w-0 rounded-md bg-surface-elevated px-2 text-ink outline-none ring-1 ring-inset ring-ink-muted/40 placeholder:text-ink-faint focus:ring-ink-muted/70" />
      <div className="flex gap-1.5">
        <button type="submit" disabled={isDisabled} className={BUTTON_CLASS}>Add</button>
        <button type="button" disabled={isDisabled} onClick={onCancel} className={BUTTON_CLASS}>Cancel</button>
      </div>
    </form>
  )
}
