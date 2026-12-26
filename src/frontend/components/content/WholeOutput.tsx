// The whole text of a tool output, for the opened part of a tool row (desktop and phone).
// - A thread's items carry a long output shortened to its beginning and end (`ToolResult.shortened`): most rows are never
//   opened. The whole one is read when this mounts, so render it only inside the opened part
// - Until it arrives, and when the read fails, the shortened text shows; it names how much it leaves out
"use client"

import { type ReactNode } from "react"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchToolOutput } from "@/lib/client"
import type { ShortenedOutput } from "@/lib/domain/threads"

export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
}) {
  const key = shortened ? `${shortened.threadId} ${shortened.callId}` : null
  const { value } = useLoaded(key, readOutput)
  return children(value ?? text)
}

function readOutput(key: string): Promise<string> {
  const separator = key.indexOf(" ")
  return fetchToolOutput(key.slice(0, separator), key.slice(separator + 1))
}
