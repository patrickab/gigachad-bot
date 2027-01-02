// The suggestions while a message to a coding agent is typed (commands, skills, files), and the keys its draft is kept under.
import { MessageSquareText, Puzzle, Shrink, Sparkles, type LucideIcon } from "lucide-react"
import type { CompleteDraft, ComposerCompletion } from "@/features/conversation/composer/CompletionMenu"
import { fuzzyPathScore, fuzzyScore, rankByScore } from "@/lib/fuzzy"
import type { SkillSummary, ThreadCommand } from "@/lib/domain/threads"

/** The composer's draft key of session `sessionKey`. */
export function piDraftKey(sessionKey: string): string {
  return `pi:${sessionKey}`
}

/** Commands the composer runs itself, listed with Pi's own in `/` suggestions. */
const BUILTIN_COMMANDS: { name: string; description: string; icon: LucideIcon }[] = [
  { name: "compact", description: "Compact the context, optionally steered by instructions", icon: Shrink },
]
const COMMAND_ICONS: Record<ThreadCommand["source"], LucideIcon> = { builtin: Puzzle, extension: Puzzle, prompt: MessageSquareText, skill: Sparkles }
const MAX_FILE_COMPLETIONS = 50
/** Shown as a command in the draft though `/` does not offer it. */
const HIGHLIGHT_ONLY_COMMANDS = ["reload"]

/** `commands` and the user's skill library as `skill:<name>`; a skill the session itself offers stays the session's. */
export function withSkills(commands: readonly ThreadCommand[], skills: readonly SkillSummary[]): ThreadCommand[] {
  const offered = new Set(commands.map((command) => command.name))
  const called = skills.map(({ name, description }): ThreadCommand => ({ name: `skill:${name}`, description: description ?? "", source: "skill" }))
  return [...commands, ...called.filter((skill) => !offered.has(skill.name))]
}

/** The names a `/` or `$` token is highlighted for, skills as `skill:<name>`. */
export function commandNames(commands: readonly ThreadCommand[]): string[] {
  return [...BUILTIN_COMMANDS.map((command) => command.name), ...commands.map((command) => command.name), ...HIGHLIGHT_ONLY_COMMANDS]
}

function callCompletion(call: string, detail: string | undefined, icon: LucideIcon, text: string): ComposerCompletion {
  const insert = `${call} `
  return { label: call, detail, icon, from: 0, to: text.length, insert, caretOffset: insert.length }
}

/** The commands for a draft `/word`, the skills for a draft `$word`, best match first. */
function callCompletions(text: string, commands: readonly ThreadCommand[]): ComposerCompletion[] {
  const query = text.slice(1).toLowerCase()
  const isSkillQuery = text.startsWith("$")
  const offered = commands.filter((command) => (command.source === "skill") === isSkillQuery)
    .map(({ name, description, source }) => ({ name: isSkillQuery ? name.replace(/^skill:/, "") : name, description, icon: COMMAND_ICONS[source] }))
  const entries = [...(isSkillQuery ? [] : BUILTIN_COMMANDS), ...offered]
    .map(({ name, description, icon }) => ({ name, completion: callCompletion(`${text[0]}${name}`, description, icon, text) }))
  return entries
    .map((entry) => ({ entry, score: query ? fuzzyScore(entry.name, query) : 0 }))
    .filter((ranked): ranked is { entry: (typeof entries)[number]; score: number } => ranked.score !== null)
    .sort((left, right) => right.score - left.score || left.entry.name.localeCompare(right.entry.name))
    .map(({ entry }) => entry.completion)
}

/** The `files` for the `@` word ending at `caret`, best match first. */
export function fileCompletions(text: string, caret: number, files: readonly string[]): ComposerCompletion[] {
  const match = /(?:^|\s)@([^\s@]*)$/.exec(text.slice(0, caret))
  if (!match) return []
  const query = match[1]
  const from = caret - query.length - 1
  const ranked = query ? rankByScore(files, (path) => fuzzyPathScore(path, query)) : files
  return ranked.slice(0, MAX_FILE_COMPLETIONS).map((path) => {
    const insert = `@${path} `
    return { label: path, mono: true, from, to: caret, insert, caretOffset: insert.length }
  })
}

/** Whether `text` is a `/word` or `$word` still being typed, which commands or skills complete. */
export function isCommandQuery(text: string): boolean {
  return /^[/$]\S*$/.test(text)
}

/** Suggests commands for a lone `/word`, skills for a lone `$word`, else files after `@`. */
export function piCompletions(commands: readonly ThreadCommand[], files: readonly string[]): CompleteDraft {
  return async (text, caret) => {
    if (isCommandQuery(text)) return callCompletions(text, commands)
    return fileCompletions(text, caret, files)
  }
}

export function newThreadSessionKey(repo: string): string {
  return `new:${repo}`
}
