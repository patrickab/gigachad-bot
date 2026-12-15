import { markdown, markdownLanguage } from "@codemirror/lang-markdown"
import { ensureSyntaxTree } from "@codemirror/language"
import { Compartment, EditorState, type Extension } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { afterEach, describe, expect, it } from "vitest"

import { composerCommandNames, composerHighlighting } from "../composerHighlighting"

const views: EditorView[] = []

afterEach(() => {
  for (const view of views.splice(0)) view.destroy()
})

function createView(doc: string, extensions: Extension = []): EditorView {
  const state = EditorState.create({ doc, extensions: [markdown({ base: markdownLanguage }), composerHighlighting(), extensions] })
  const view = new EditorView({ state, parent: document.body })
  ensureSyntaxTree(view.state, view.state.doc.length, 5000)
  views.push(view)
  return view
}

function tokens(view: EditorView, kind: "skill" | "command" | "mention"): string[] {
  return Array.from(view.contentDOM.querySelectorAll(`.cm-composer-${kind}`), (element) => element.textContent ?? "")
}

describe("composerHighlighting tokens", () => {
  it.each([
    ["/skill:review the diff", ["/skill:review"]],
    ["run /skill:any-name now", ["/skill:any-name"]],
    ["path/skill:inner", []],
    ["/skill: empty name", []],
  ])("skill tokens in %j", (doc, expected) => {
    const view = createView(doc)
    expect(tokens(view, "skill")).toEqual(expected)
    expect(view.contentDOM.querySelectorAll(".cm-composer-skill-icon svg").length).toBe(expected.length)
  })

  it.each([
    ["see @src/app.ts please", ["@src/app.ts"]],
    ["@a.ts and @b.ts", ["@a.ts", "@b.ts"]],
    ["@one@two", ["@one"]],
    ["mail me@example.com", []],
    ["a lone @ here", []],
  ])("mention tokens in %j", (doc, expected) => {
    expect(tokens(createView(doc), "mention")).toEqual(expected)
  })

  it("marks only commands named by the facet, at the start or after whitespace", () => {
    const view = createView("/compact then /reload, a/compact and /unknown", composerCommandNames.of(["compact", "reload"]))
    expect(tokens(view, "command")).toEqual(["/compact", "/reload"])
  })

  it("combines facet inputs and has no commands without input", () => {
    expect(tokens(createView("/compact /reload"), "command")).toEqual([])
    const combined = createView("/compact /reload", [composerCommandNames.of(["compact"]), composerCommandNames.of(["reload"])])
    expect(tokens(combined, "command")).toEqual(["/compact", "/reload"])
  })

  it("recomputes command tokens when the names are reconfigured", () => {
    const names = new Compartment()
    const view = createView("/deploy now", names.of(composerCommandNames.of([])))
    expect(tokens(view, "command")).toEqual([])
    view.dispatch({ effects: names.reconfigure(composerCommandNames.of(["deploy"])) })
    expect(tokens(view, "command")).toEqual(["/deploy"])
  })

  it.each([
    ["inline code", "`/skill:x @file /compact` /skill:y"],
    ["code fence", "```\n/skill:x @file /compact\n```\n/skill:y"],
  ])("leaves tokens inside %s untouched", (_, doc) => {
    const view = createView(doc, composerCommandNames.of(["compact"]))
    expect(tokens(view, "skill")).toEqual(["/skill:y"])
    expect(tokens(view, "mention")).toEqual([])
    expect(tokens(view, "command")).toEqual([])
  })
})
