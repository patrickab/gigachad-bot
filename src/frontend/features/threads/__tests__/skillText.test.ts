// What the user typed in a sent message is told apart from what the app added, and an edit keeps the additions.
import { describe, expect, it } from "vitest"
import { editedPrompt, returnedPrompt, splitPrompt } from "../skillText"

const SKILL = '<skill name="review" location="/s/SKILL.md">\nRead it.\n</skill>'
// The output holds the plain end tag and a whole notice of another message
const NOTICE = '<agent-notice parts="p1 p2">\nRan `log`\n```\n</agent-notice>\n\n<agent-notice parts="p0">\nold\n</agent-notice p0>\n\nend\n```\n</agent-notice p1 p2>'
const LATER_NOTICE = '<agent-notice parts="p3">\nRan `ls`\n</agent-notice p3>'

describe("a sent message with output of `!` commands", () => {
  it.each([
    ["alone", `${NOTICE}\n\nexplain`, "explain"],
    ["after a skill", `${SKILL}\n\n${NOTICE}\n\nexplain`, "explain"],
    ["without typed text", NOTICE, ""],
    ["joined by the engine with another", `${NOTICE}\n\none\n\n${LATER_NOTICE}\n\ntwo`, "one\n\ntwo"],
    ["stored before outputs had a tag", "Ran `ls`\n```\nout\n```\n\nexplain", "Ran `ls`\n```\nout\n```\n\nexplain"],
  ])("shows only what the user typed: %s", (_case, sent, typed) => {
    expect(splitPrompt(sent).text).toBe(typed)
  })

  it("keeps skill and output when it is edited", () => {
    const sent = `${SKILL}\n\n${NOTICE}\n\nexplain`
    expect(editedPrompt(sent, "shorter")).toBe(`${SKILL}\n\n${NOTICE}\n\nshorter`)
  })

  it("keeps its output in the message box, behind the skill's call", () => {
    const returned = returnedPrompt(`${SKILL}\n\n${NOTICE}\n\nexplain`)
    expect(returned).toBe(`$review explain\n\n${NOTICE}`)
    expect(splitPrompt(returned).text).toBe("$review explain")
  })
})
