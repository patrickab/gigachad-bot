// @vitest-environment node
import { describe, expect, it } from "vitest"
import { loadThreadState, type OpenedWorkbenchChat } from "@/lib/client"
import type { ThreadItem, ThreadSummary, TranscriptItem } from "@/lib/domain/threads"
import { fileLead, holdsUserMessage, isLeadOwed, projectLead, withLead, withoutFileLead, workbenchLead } from "@/lib/workbenchLead"

const THREAD_ID = "thread-1"

function openedChat(overrides: Partial<OpenedWorkbenchChat>): OpenedWorkbenchChat {
  return {
    thread: { threadId: THREAD_ID } as ThreadSummary,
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

  it.each([["/compact"], ["  /review now"], ["$review it"]])("skips the lead for the command %j", (command) => {
    expect(withLead(command, "File: plan.md")).toBe(command)
  })
})

describe("withoutFileLead", () => {
  it.each([
    ["a led message", "File: a.pdf\nText: a.md\nTemplates: /t\n\nSummarize", "Summarize"],
    ["a title that is the naming line", "Project: talk, root: main.tex", ""],
    ["a title cut off inside the lead", "File: a.pdf\nText: /docs/atten", ""],
  ])("takes the lead from %s", (_case, text, request) => {
    expect(withoutFileLead(text)).toBe(request)
  })

  it.each([
    ["a `Text:` line", "Text: make this shorter"],
    ["a `Templates:` line", "Templates: which ones exist?\n\nList them"],
    ["a `File:` line that runs on", "File: is broken\nplease fix"],
  ])("keeps a user's own %s", (_case, text) => {
    expect(withoutFileLead(text)).toBe(text)
  })
})

describe("whether the lead is owed", () => {
  const at = "2026-01-01T00:00:00Z"
  const userItem: TranscriptItem = { id: "u1", turn: "turn-1", at, type: "user", content: [{ type: "text", text: "hi" }] }
  const assistantItem: TranscriptItem = { id: "a1", turn: "turn-1", at, type: "assistant", text: "hello" }
  const importedUserItem: ThreadItem = { kind: "user", itemId: "history:u1", text: "hi", images: [], contextLabels: [] }
  const movedFrom = (threadId: string) => openedChat({ link: { active: THREAD_ID, sessionIds: [THREAD_ID, "other"], moved: [threadId] } })

  it.each<[string, TranscriptItem[], ThreadItem[], OpenedWorkbenchChat, boolean]>([
    ["a thread without user message", [assistantItem], [], openedChat({}), true],
    ["a thread with a user message", [userItem], [], openedChat({}), false],
    ["an imported thread with a user message in its history", [], [importedUserItem], openedChat({}), false],
    ["a thread the file moved away from", [userItem], [], movedFrom(THREAD_ID), true],
    ["a thread when only another thread was moved from", [userItem], [], movedFrom("other"), false],
  ])("%s", (_case, items, history, chat, expected) => {
    const transcript = loadThreadState(THREAD_ID, items, "idle", [], history).transcript
    expect(isLeadOwed(chat, holdsUserMessage(transcript.items))).toBe(expected)
  })
})
