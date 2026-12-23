// The user's skill library as the composer's `/skill:<name>` commands, next to what the session itself offers. The backend
// expands a call at send, so the commands work before a session exists: in `PiComposer` and in an empty chat whose first
// message starts a session (`app/_components/TabContent.tsx`).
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

const NO_COMMANDS: readonly PiCommand[] = []

/** What `/` and `@` offer in a composer: `sessionCommands` (null before a session exists: no builtins either) with the skill library, and `files`. Without a library until it is read, or when that fails. */
export function useSkillCommands(sessionCommands: readonly PiCommand[] | null, files: readonly string[], enabled = true): ComposerCommands {
  const skills = useLoaded(enabled ? "library" : null, loadSkills).value
  const commands = useMemo(() => withSkills(sessionCommands ?? NO_COMMANDS, skills ?? []), [sessionCommands, skills])
  const hasSession = sessionCommands !== null
  const complete = useMemo(() => piCompletions(commands, files, hasSession), [commands, files, hasSession])
  const names = useMemo(() => commandNames(commands, hasSession), [commands, hasSession])
  return { complete, commandNames: names }
}
