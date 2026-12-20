// The Pi tab's subagent roster on a thread (contracts thread-tab-parts, pi-tab-threads): rows of `useThreadSubagents.ts`,
// the roster state of `SubagentRoster.tsx`, and inspect through the engine.
// - A harness child (a `subagent` item with `childThreadId`) is inspected by reading its own thread's items
// - A background `delegate_task` child is inspected by the thread command `/subagents-inspect-rpc`; its reply arrives as a
//   `widget/subagent-inspect` item of this thread, which the roster's hold on the thread receives
"use client"

import { useCallback, useMemo, type ReactNode } from "react"
import { fetchThreadItems } from "@/lib/backend/api"
import { liveThread } from "@/features/threads/liveThread"
import { loadThreadState } from "@/features/threads/transcript"
import type { ThreadItem, ThreadStatus } from "@/features/threads/types"
import { useThreadActions, useThreadSelector } from "@/features/threads/useThread"
import { SubagentRoster, useRoster } from "./SubagentRoster"
import {
  INSPECT_COMMAND, inspectCommandArgs, inspectReplyFromThreadItems, inspectReplyInItems, type InspectReply, type SubagentRow,
} from "./subagents"
import { useThreadSubagents } from "./useThreadSubagents"

const INSPECT_TIMEOUT_MS = 15_000

const isTurnInProgress = (status: ThreadStatus) => status === "running" || status === "waiting"

const messageOf = (reason: unknown) => reason instanceof Error ? reason.message : String(reason)

/** Every child thread id the thread's `subagent` items name. */
function childThreadIdsOf(items: readonly ThreadItem[]): ReadonlySet<string> {
  return new Set(items.flatMap((item) => item.kind === "subagent" && item.childThreadId ? [item.childThreadId] : []))
}

/** A harness child's detail, read whole from its own thread. */
async function inspectChildThread(childThreadId: string): Promise<InspectReply> {
  try {
    const wireItems = await fetchThreadItems(childThreadId)
    const { transcript } = loadThreadState(childThreadId, wireItems, "idle")
    return inspectReplyFromThreadItems(childThreadId, transcript.items)
  } catch (reason) {
    return { requestId: childThreadId, error: { code: "unavailable", message: messageOf(reason) } }
  }
}

/** A background child's detail: run the inspect command on `threadId` (held live by the caller) and wait for its reply item. */
async function inspectBackgroundChild(
  threadId: string, target: NonNullable<SubagentRow["inspect"]>, runCommand: (name: string, args: string) => Promise<void>,
): Promise<InspectReply> {
  const requestId = `roster-${crypto.randomUUID()}`
  const failed = (message: string): InspectReply => ({ requestId, error: { code: "unavailable", message } })
  const { store } = liveThread(threadId)
  const { promise, resolve } = Promise.withResolvers<InspectReply>()
  const resolveOnReply = () => {
    const reply = inspectReplyInItems(store.get().thread.transcript.items, requestId)
    if (reply) resolve(reply)
  }
  const unsubscribe = store.subscribe(resolveOnReply)
  const timer = setTimeout(() => resolve(failed("No answer from the subagent extension")), INSPECT_TIMEOUT_MS)
  runCommand(INSPECT_COMMAND, inspectCommandArgs(requestId, target)).catch((reason: unknown) => resolve(failed(messageOf(reason))))
  const reply = await promise
  clearTimeout(timer)
  unsubscribe()
  return reply
}

/** Hold `threadId` live and answer its subagent roster, undefined while it shows no subagent. */
export function useThreadRoster(threadId: string): ReactNode | undefined {
  const current = useThreadSubagents(threadId)
  const isRunning = useThreadSelector(threadId, (state) => isTurnInProgress(state.thread.transcript.status))
  const items = useThreadSelector(threadId, (state) => state.thread.transcript.items)
  const childThreadIds = useMemo(() => childThreadIdsOf(items), [items])
  const { command } = useThreadActions(threadId)
  const roster = useRoster(current, isRunning)

  const canInspect = useCallback((row: SubagentRow) => row.inspect !== undefined || childThreadIds.has(row.id), [childThreadIds])
  const inspect = useCallback((row: SubagentRow): Promise<InspectReply> => {
    if (row.inspect) return inspectBackgroundChild(threadId, row.inspect, command)
    return inspectChildThread(row.id)
  }, [threadId, command])

  if (roster.rows.length === 0) return undefined
  return <SubagentRoster rows={roster.rows} onDismiss={roster.dismiss} onClear={roster.clear} inspect={inspect} canInspect={canInspect} />
}
