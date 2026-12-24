// The lines that tell a document chat's agent which file it is about, and when a message still owes them.
// @vitest-environment node
import { describe, expect, it } from "vitest"
import type { OpenedWorkbenchChat } from "@/lib/client"
import type { ThreadSummary } from "@/lib/domain/threads"
import { fileLead, isLeadOwed, projectLead, withLead, workbenchLead } from "@/lib/workbenchLead"

const THREAD_ID = "thread-1"

function openedChat(overrides: Partial<OpenedWorkbenchChat>): OpenedWorkbenchChat {
  return {
    thread: { threadId: THREAD_ID } as ThreadSummary,
    hasUserMessage: false,
    link: { active: THREAD_ID, sessionIds: [THREAD_ID], moved: [] },
    kind: "markdown",
    cwd: "/work/notes",
    pdfText: null,
    templates: null,
    ...overrides,
  }
}

describe("workbench lead text", () => {
  const latexChat = openedChat({ kind: "latex", cwd: "/work/talk", templates: "/app/templates/latex" })

  it.each([
    ["a Markdown file inside the cwd", workbenchLead(fileLead("/work/notes/plan.md", "/work/notes"), openedChat({})), "File: plan.md"],
    ["a Markdown file outside the cwd", workbenchLead(fileLead("/elsewhere/plan.md", "/work/notes"), openedChat({})), "File: /elsewhere/plan.md"],
    [
      "a LaTeX project with root and templates",
      workbenchLead(projectLead("/work/talk", "/work/talk/main.tex", "/work/talk"), latexChat),
      "Project: /work/talk, root: main.tex\nTemplates: /app/templates/latex",
    ],
    [
      "a LaTeX project without root",
      workbenchLead(projectLead("/work/talk", null, "/work"), openedChat({ kind: "latex", cwd: "/work" })),
      "Project: talk",
    ],
  ])("names %s as the desktop did", (_case, lead, expected) => {
    expect(lead).toBe(expected)
  })

  it("leads a prompt with a blank line between lead and text", () => {
    expect(withLead("Fix the intro", "File: plan.md")).toBe("File: plan.md\n\nFix the intro")
  })

  it.each([["/compact"], ["  /review now"]])("skips the lead for the command %j", (command) => {
    expect(withLead(command, "File: plan.md")).toBe(command)
  })
})

describe("whether the lead is owed", () => {
  it.each([
    ["a thread without user message", openedChat({ hasUserMessage: false }), true],
    ["a thread with a user message", openedChat({ hasUserMessage: true }), false],
    [
      "a thread the file moved away from",
      openedChat({ hasUserMessage: true, link: { active: THREAD_ID, sessionIds: [THREAD_ID], moved: [THREAD_ID] } }),
      true,
    ],
    [
      "a thread when only another thread was moved from",
      openedChat({ hasUserMessage: true, link: { active: THREAD_ID, sessionIds: [THREAD_ID, "other"], moved: ["other"] } }),
      false,
    ],
  ])("%s", (_case, chat, expected) => {
    expect(isLeadOwed(chat)).toBe(expected)
  })
})
