// What `/`, `$` and `@` offer in a coding agent's composer: the session's commands, the user's skill library and files.
"use client"

import { useCallback, useMemo } from "react"
import type { CompleteDraft } from "@/features/conversation/composer/CompletionMenu"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchSkills } from "@/lib/client"
import { commandNames, isCommandQuery, piCompletions, withSkills } from "./composerInput"
import type { ThreadCommand } from "@/lib/domain/threads"

const LOADING_NOTE = "Loading the thread's commands…"

const loadSkills = () => fetchSkills()

export interface ComposerCommands {
  complete: CompleteDraft
  commandNames: readonly string[]
  /** Says under `/` and `$` suggestions that the session's commands are still loading. */
  completionNote: (text: string) => string | undefined
}

/** The skill library is missing until it is read, and when that fails. */
export function useSkillCommands(sessionCommands: readonly ThreadCommand[], files: readonly string[], areSessionCommandsLoading: boolean): ComposerCommands {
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
