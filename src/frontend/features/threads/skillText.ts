// Splits off the skill text a sent message opens with, to show the message as the user typed it.

export interface SkillBlock {
  name: string
  body: string
  /** The whole block as sent: an edit sends it again before the new text. */
  raw: string
}

const SKILL_BLOCK = /^(<skill name="([^"]*)"[^>]*>\n([\s\S]*?)\n<\/skill>)(?:\n\n([\s\S]*))?$/

export function splitSkill(text: string): { skill?: SkillBlock; text: string } {
  const match = SKILL_BLOCK.exec(text)
  return match ? { skill: { raw: match[1], name: match[2], body: match[3] }, text: match[4] ?? "" } : { text }
}

/** A sent prompt as the user typed it, a loaded skill as `$name`. */
export function typedPrompt(sent: string): string {
  const { skill, text } = splitSkill(sent)
  return skill ? `$${skill.name} ${text}`.trimEnd() : text
}
