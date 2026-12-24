// The skill block a sent message opens with (`thread_sends._expanded_skill`), split off and shown as the call the user typed.

/** A skill file a prompt loaded, as the harness expanded it at the prompt's start. */
export interface SkillBlock {
  name: string
  body: string
  /** The block as sent, what an edit sends again before the new text. */
  raw: string
}

const SKILL_BLOCK = /^(<skill name="([^"]*)"[^>]*>\n([\s\S]*?)\n<\/skill>)(?:\n\n([\s\S]*))?$/

/** A prompt's text split into the skill block it opens with, if any, and the text after it. */
export function splitSkill(text: string): { skill?: SkillBlock; text: string } {
  const match = SKILL_BLOCK.exec(text)
  return match ? { skill: { raw: match[1], name: match[2], body: match[3] }, text: match[4] ?? "" } : { text }
}

/** A prompt as the user typed it: a skill it loaded as its call. */
export function typedPrompt(sent: string): string {
  const { skill, text } = splitSkill(sent)
  return skill ? `/skill:${skill.name} ${text}`.trimEnd() : text
}
