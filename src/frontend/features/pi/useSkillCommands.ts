// The user's skill library as the composer's `/skill:<name>` commands, next to what the session itself offers. The backend
// expands a call at send, so the commands work before a session exists.
"use client"

import { useMemo } from "react"
import type { CompleteDraft } from "@/features/chat/composer/CompletionMenu"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchSkills } from "@/lib/client"
import { commandNames, piCompletions, withSkills } from "./composerInput"
import type { PiCommand } from "./types"

const loadSkills = () => fetchSkills()

export interface ComposerCommands {
  complete: CompleteDraft
  commandNames: readonly string[]
}

/** What `/` and `@` offer in a composer: `sessionCommands` with the skill library, and `files`. Without a library until it is read, or when that fails. */
export function useSkillCommands(sessionCommands: readonly PiCommand[], files: readonly string[]): ComposerCommands {
  const skills = useLoaded("library", loadSkills).value
  const commands = useMemo(() => withSkills(sessionCommands, skills ?? []), [sessionCommands, skills])
  const complete = useMemo(() => piCompletions(commands, files), [commands, files])
  const names = useMemo(() => commandNames(commands), [commands])
  return { complete, commandNames: names }
}
