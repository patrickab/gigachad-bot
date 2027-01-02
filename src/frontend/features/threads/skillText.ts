// Tells what the user typed in a sent message from what the app added: the skill text it opens with and notices to the agent,
// such as the output of `!` commands.

export interface SkillBlock {
  name: string
  body: string
  /** The whole block as sent: an edit sends it again before the new text. */
  raw: string
}

const SKILL_BLOCK = /^(<skill name="([^"]*)"[^>]*>\n([\s\S]*?)\n<\/skill>)(?:\n\n([\s\S]*))?$/

/** As `with_context` of the backend's `thread_shell.py` writes it; the engine may join several messages, each with its own. */
const AGENT_NOTICES = /^<agent-notice parts="([^"]*)">\n[\s\S]*?\n<\/agent-notice \1>(?:\n\n)?/gm

interface SplitPrompt {
  skill?: SkillBlock
  /** The notices to the agent as sent, empty without any: an edit sends them again before the new text. */
  notices: string
  text: string
}

export function splitPrompt(sent: string): SplitPrompt {
  const notices = (sent.match(AGENT_NOTICES) ?? []).join("").trimEnd()
  const text = sent.replace(AGENT_NOTICES, "").trimEnd()
  const match = SKILL_BLOCK.exec(text)
  if (!match) return { notices, text }
  return { skill: { raw: match[1], name: match[2], body: match[3] }, notices, text: match[4] ?? "" }
}

/** `sent` with `text` in place of what the user typed. */
export function editedPrompt(sent: string, text: string): string {
  const { skill, notices } = splitPrompt(sent)
  return [skill?.raw, notices, text].filter(Boolean).join("\n\n")
}

/** A sent prompt as the user typed it, a loaded skill as `$name`. */
export function typedPrompt(sent: string): string {
  const { skill, text } = splitPrompt(sent)
  return skill ? `$${skill.name} ${text}`.trimEnd() : text
}

/** A message that comes back to the message box unsent: as typed, with its notices last, as no other copy would reach the agent. */
export function returnedPrompt(sent: string): string {
  return [typedPrompt(sent), splitPrompt(sent).notices].filter(Boolean).join("\n\n")
}
