// The draft fields' markdown: grammars that load on use, and links pasted over a selection.
import { ensureSyntaxTree, syntaxTree } from "@codemirror/language"
import { EditorState } from "@codemirror/state"
import { EditorView } from "@codemirror/view"
import { expect, it, vi } from "vitest"
import { MARKDOWN_DRAFT } from "../markdownDraft"

/** The names of the node at the first `text` and of those around it, embedded languages included. */
function nodesAt(state: EditorState, text: string): string[] {
  const names: string[] = []
  const tree = ensureSyntaxTree(state, state.doc.length, 1000)
  for (let node = tree?.resolveInner(state.doc.toString().indexOf(text), 1) ?? null; node; node = node.parent) names.push(node.name)
  return names
}

it("highlights a fence and an HTML tag once their grammars arrived", async () => {
  const view = new EditorView({ doc: "**a** <b>x</b>\n\n```js\nlet a = 1\n```\n", extensions: MARKDOWN_DRAFT, parent: document.body })
  expect(nodesAt(view.state, "a**")).toContain("StrongEmphasis")
  await vi.waitFor(() => {
    expect(nodesAt(view.state, "let a")).toContain("VariableDeclaration")
    expect(nodesAt(view.state, "<b>")).toContain("OpenTag")
  }, { timeout: 5000 })
  view.destroy()
})

it.each([
  ["plain words", "see the docs here", [8, 12], "see the [docs](https://a.b) here"],
  ["part of a bold text", "**bold** x", [4, 10], "**bold** x"],
  ["text inside a link", "[text](u)", [2, 4], "[text](u)"],
])("pasting a link over %s", (_, doc, [anchor, head], expected) => {
  const view = new EditorView({ doc, selection: { anchor, head }, extensions: MARKDOWN_DRAFT, parent: document.body })
  expect(syntaxTree(view.state).length).toBeGreaterThan(0)
  const event = new Event("paste", { bubbles: true, cancelable: true })
  Object.assign(event, { clipboardData: { getData: () => "https://a.b", files: [], items: [] } })
  view.contentDOM.dispatchEvent(event)
  if (expected === doc) expect(view.state.doc.toString()).not.toContain("](https://a.b)")
  else expect(view.state.doc.toString()).toBe(expected)
  view.destroy()
})
