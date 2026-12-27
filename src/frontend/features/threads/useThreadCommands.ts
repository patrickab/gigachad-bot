// The slash commands one agent thread offers, read only when asked for: reading them starts the thread's harness process.
import { useCallback, useRef, useState } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchThreadCommands } from "@/lib/client"
import type { ThreadCommand, ThreadId } from "@/lib/domain/threads"

const NO_COMMANDS: ThreadCommand[] = []

interface CommandsRequest {
  threadId: ThreadId
  commands: Promise<ThreadCommand[]>
  hasFailed: boolean
}

const commandsOf = (request: CommandsRequest) => request.commands

export interface ThreadCommands {
  /** Empty until read. */
  commands: ThreadCommand[]
  isLoading: boolean
  /** Reads the commands once. */
  requestCommands: () => void
  /** The commands of the one read, or of a new one after it failed. */
  awaitCommands: () => Promise<ThreadCommand[]>
}

export function useThreadCommands(threadId: ThreadId): ThreadCommands {
  const latestRequest = useRef<CommandsRequest | null>(null)
  const [request, setRequest] = useState<CommandsRequest | null>(null)

  const read = useCallback(() => {
    const next: CommandsRequest = { threadId, commands: fetchThreadCommands(threadId), hasFailed: false }
    next.commands.catch(() => { next.hasFailed = true })
    latestRequest.current = next
    setRequest(next)
    return next.commands
  }, [threadId])
  const requestCommands = useCallback(() => {
    if (latestRequest.current?.threadId !== threadId) void read()
  }, [threadId, read])
  const awaitCommands = useCallback(() => {
    const latest = latestRequest.current
    const isReusable = latest?.threadId === threadId && !latest.hasFailed
    return isReusable ? latest.commands : read()
  }, [threadId, read])

  const currentRequest = request?.threadId === threadId ? request : null
  const { value, error } = useLoaded(currentRequest, commandsOf)
  const isLoading = currentRequest !== null && value === undefined && !error
  return { commands: value ?? NO_COMMANDS, isLoading, requestCommands, awaitCommands }
}
