// The user's skill library as the composer's `$<name>` calls, next to what the session itself offers. The backend
// expands a call at send, so the commands work before a session exists.
"use client"

import { useCallback, useMemo } from "react"
import type { CompleteDraft } from "@/features/conversation/composer/CompletionMenu"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchSkills } from "@/lib/client"
import { commandNames, isCommandQuery, piCompletions, withSkills } from "./composerInput"
import type { PiCommand } from "./types"

const LOADING_NOTE = "Loading the thread's commands…"

const loadSkills = () => fetchSkills()

export interface ComposerCommands {
  complete: CompleteDraft
  commandNames: readonly string[]
  /** Says under `/` and `$` suggestions that the session's commands are still loading. */
  completionNote: (text: string) => string | undefined
}

/** What `/`, `$` and `@` offer in a composer: `sessionCommands` with the skill library, and `files`. Without a library until it is read, or when that fails. */
export function useSkillCommands(sessionCommands: readonly PiCommand[], files: readonly string[], areSessionCommandsLoading: boolean): ComposerCommands {
  const skills = useLoaded("library", loadSkills).value
  const commands = useMemo(() => withSkills(sessionCommands, skills ?? []), [sessionCommands, skills])
  const complete = useMemo(() => piCompletions(commands, files), [commands, files])
  const names = useMemo(() => commandNames(commands), [commands])
  const completionNote = useCallback(
    (text: string) => areSessionCommandsLoading && isCommandQuery(text) ? LOADING_NOTE : undefined,
    [areSessionCommandsLoading],
  )
  return { complete, commandNames: names, completionNote }
}
