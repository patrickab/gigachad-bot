// A task's timeline, kept current, and its entries grouped by round.
import { useRef, useState } from "react"
import { RUNNING_FALLBACK_MS, useFactoryNotices } from "@/hooks/useFactoryNotices"
import { callFactory } from "@/lib/client"
import type { FactoryRoundTrigger, FactoryTimeline, FactoryTimelineData, FactoryTimelineEntry, FactoryUsage } from "@/lib/domain/factory"
import { errorMessage } from "@/lib/utils"

/** What ran in a round: a hook or gate, the review, the merge. */
export type TimelineStep = Extract<FactoryTimelineEntry, { kind: "gate" | "review" | "merge" }>

/** A message of a round's conversation; a `question` is the coder's to the user. */
export type TimelineMessage = Extract<FactoryTimelineEntry, { kind: "coder" | "user" | "question" }>

export interface TimelineRound {
  round: number
  /** What opened the round, null when its `round` entry was not read. */
  trigger: FactoryRoundTrigger | null
  steps: TimelineStep[]
  messages: TimelineMessage[]
  /** The newest one recorded in the round. */
  state: FactoryTimelineData["state"] | null
}

export interface Timeline {
  rounds: TimelineRound[]
  /** The sum of all reviews. */
  review: Pick<FactoryUsage, "input" | "output" | "cost">
}

/** Groups timeline entries in append order by round; an entry that names no round joins the newest one. */
export function groupTimeline(entries: readonly FactoryTimelineEntry[]): Timeline {
  const rounds: TimelineRound[] = []
  const roundOf = (round: number): TimelineRound => {
    let group = rounds.find((candidate) => candidate.round === round)
    if (!group) {
      group = { round, trigger: null, steps: [], messages: [], state: null }
      rounds.push(group)
    }
    return group
  }
  const review: Timeline["review"] = { input: 0, output: 0, cost: 0 }
  for (const entry of entries) {
    switch (entry.kind) {
      case "coder":
      case "user":
      case "question":
        roundOf(rounds.at(-1)?.round ?? 1).messages.push(entry)
        break
      case "round":
        roundOf(entry.data.round).trigger = entry.data.trigger
        break
      case "gate":
        roundOf(entry.data.round).steps.push(entry)
        break
      case "review":
        roundOf(entry.data.round).steps.push(entry)
        review.input += entry.data.usage.input
        review.output += entry.data.usage.output
        review.cost += entry.data.usage.cost
        break
      case "merge":
        roundOf(rounds.at(-1)?.round ?? 0).steps.push(entry)
        break
      case "state":
        roundOf(entry.data.round).state = entry.data
        break
    }
  }
  return { rounds, review }
}

/**
 * The timeline of task `taskId`, in append order; key the owner by the task.
 *
 * - Read again on each news of the task's session, while the page is visible and the app tab in front
 * - `sessionId` may be empty while it is not known yet
 * - A failed read keeps the entries
 */
export function useTaskTimeline(taskId: string, sessionId: string, running: boolean): { entries: FactoryTimelineEntry[]; error: string } {
  const [entries, setEntries] = useState<FactoryTimelineEntry[]>([])
  const [error, setError] = useState("")
  const cursorRef = useRef(0)

  // Two reads at once would append the same entries twice: `useFactoryNotices` runs one at a time
  const readOn = async () => {
    try {
      const answer = await callFactory<FactoryTimeline>("tasks.timeline", { id: taskId, since: cursorRef.current })
      cursorRef.current = answer.next
      if (answer.entries.length > 0) setEntries((known) => [...known, ...answer.entries])
      setError("")
    } catch (cause) {
      setError(errorMessage(cause, "Could not load the timeline"))
    }
  }
  useFactoryNotices(readOn, {
    topics: sessionId === "" ? [] : [`session:${sessionId}`],
    fallbackMs: running ? RUNNING_FALLBACK_MS : null,
  })

  return { entries, error }
}
