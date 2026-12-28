// The plain chat's own skills as the composer's `$<name>` suggestions, not the skill library of agent sessions.
import { useMemo } from "react"
import { Sparkles } from "lucide-react"
import type { CompleteDraft } from "@/features/conversation/composer/CompletionMenu"
import { useLoaded } from "@/hooks/useLoaded"
import { fetchChatSkills } from "@/lib/client"

const loadSkills = () => fetchChatSkills()

/** Nothing until the skills are read, or when that fails. */
export function useChatSkills(): { complete: CompleteDraft; commandNames: readonly string[] } {
  const skills = useLoaded("chat-skills", loadSkills).value
  return useMemo(() => {
    const offered = skills ?? []
    const complete: CompleteDraft = async (text) => {
      const query = /^\$(\S*)$/.exec(text)?.[1].toLowerCase()
      if (query === undefined) return []
      return offered.filter((skill) => skill.name.includes(query)).map((skill) => {
        const insert = `$${skill.name} `
        return { label: `$${skill.name}`, detail: skill.description, icon: Sparkles, from: 0, to: text.length, insert, caretOffset: insert.length }
      })
    }
    return { complete, commandNames: offered.map((skill) => `skill:${skill.name}`) }
  }, [skills])
}
