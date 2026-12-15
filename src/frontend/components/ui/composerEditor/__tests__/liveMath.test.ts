// liveMath(): which `$`/`$$` spans render as KaTeX, source shown under the cursor or a selection, document untouched.
import { afterEach, describe, expect, it } from "vitest"
import { markdown } from "@codemirror/lang-markdown"
import { EditorSelection, EditorState } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { liveMath } from "../liveMath"

let view: EditorView | undefined

afterEach(() => {
  view?.destroy()
  view = undefined
})

function editor(doc: string, selection: EditorSelection = EditorSelection.single(doc.length)): EditorView {
  const state = EditorState.create({ doc, selection, extensions: [markdown(), liveMath()] })
  view = new EditorView({ state, parent: document.body })
  return view
}

/** TeX sources of the rendered math, from KaTeX's annotation, in document order. */
function renderedTex(editorView: EditorView): string[] {
  return [...editorView.contentDOM.querySelectorAll(".cm-liveMath")].map(
    (element) => element.querySelector("annotation")?.textContent ?? "",
  )
}

describe("liveMath", () => {
  it.each([
    ["inline math", "see $x^2$ here", ["x^2"]],
    ["display math across lines", "$$\na+b\n$$\n", ["\na+b\n"]],
    ["whitespace after the opening $", "costs $ 5 and $x$", ["x"]],
    ["digit after the closing $", "costs $5 and $10 now", []],
    ["whitespace before the closing $", "$a $ b", []],
    ["blank line ends the search", "$a\n\nb$", []],
    ["inline math over one line break", "$a\nb$", ["a\nb"]],
    ["escaped dollar", "a \\$x$ b", []],
    ["inline code span", "`$x$` and $y$", ["y"]],
    ["code fence", "```\n$x$\n```\n$y$", ["y"]],
  ])("%s", (_case, doc, expected) => {
    // The trailing text keeps the cursor, at the end, off every math range.
    const editorView = editor(`${doc} .`)
    expect(renderedTex(editorView)).toEqual(expected)
  })

  it("shows the source while the cursor is inside the math", () => {
    const doc = "a $x$ b"
    const editorView = editor(doc, EditorSelection.single(3))
    expect(renderedTex(editorView)).toEqual([])
    expect(editorView.contentDOM.textContent).toContain("$x$")
    editorView.dispatch({ selection: { anchor: doc.length } })
    expect(renderedTex(editorView)).toEqual(["x"])
  })

  it("shows the source while a selection touches the math", () => {
    const editorView = editor("a $x$ b", EditorSelection.single(0, 3))
    expect(renderedTex(editorView)).toEqual([])
  })

  it("leaves the document text unchanged when rendering", () => {
    const doc = "a $x$ and $$y$$ b"
    const editorView = editor(doc)
    expect(renderedTex(editorView)).toEqual(["x", "y"])
    expect(editorView.state.doc.toString()).toBe(doc)
  })
})
