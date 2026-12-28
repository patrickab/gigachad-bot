// Hands the whole text of a shortened tool output to its children, and the shortened one until it arrives or when the read fails.
// It reads the output when it mounts, so render it only once the user opened the row.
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
