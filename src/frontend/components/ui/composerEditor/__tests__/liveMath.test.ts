// Tests which formulas of a draft are rendered and which show their source.
import { afterEach, beforeAll, describe, expect, it } from "vitest"
import { markdown } from "@codemirror/lang-markdown"
import { EditorSelection, EditorState } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { liveMath } from "../liveMath"
import { loadKatex } from "@/components/content/markdown/katex"

// Drawn at once in these tests: KaTeX otherwise loads with the first formula
beforeAll(async () => { await loadKatex() })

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

/** TeX sources of the rendered formulas, in document order. */
function renderedTex(editorView: EditorView): string[] {
  return [...editorView.contentDOM.querySelectorAll(".cm-liveMath")].map(
    (element) => element.querySelector("annotation")?.textContent ?? "",
  )
}

describe("liveMath", () => {
  it.each([
    ["display math across lines", "$$\na+b\n$$\n", ["\na+b\n"]],
    ["whitespace before the closing $", "$a $ b", []],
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

  it("colours the LaTeX of the formula the cursor is in", () => {
    const { contentDOM } = editor("$\\frac{a}{2} % half$ and $y$", EditorSelection.single(3))
    const parts = [...contentDOM.querySelectorAll(".cm-tex")].map((part) => [part.className.replace("cm-tex cm-tex-", ""), part.textContent])
    expect(parts).toEqual([
      ["delimiter", "$"], ["command", "\\frac"], ["sign", "{"], ["text", "a"], ["sign", "}"], ["sign", "{"], ["number", "2"], ["sign", "}"],
      ["text", " "], ["comment", "% half"], ["delimiter", "$"],
    ])
  })

  it("shows the source while a selection touches the math", () => {
    const editorView = editor("a $x$ b", EditorSelection.single(0, 3))
    expect(renderedTex(editorView)).toEqual([])
  })
})
