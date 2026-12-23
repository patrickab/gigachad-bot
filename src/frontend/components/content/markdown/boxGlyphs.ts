// Box characters models type for tasks (☐ ☑ ⬜ ✅) shown as the checkboxes `- [ ]` gives.
// - ☐ ☑ ☒ always mean a box; ⬜ 🔲 only at the start of a list item, ✅ ✔ ✓ only there and beside an open box: alone they mark a pro or a result
// - These boxes never take input: no `[ ]` in the source stands behind them. `readonly` tells them from task items (the sanitizer drops aria-label)
// - Code is untouched: only text nodes are read

interface MdNode {
  type: string
  value?: string
  children?: MdNode[]
  data?: { hName?: string; hProperties?: Record<string, unknown> }
}

const BALLOT = /([☐☑☒])\uFE0F?/u
const LEADING_BOX = /^\s*([☐☑☒⬜🔲✅✔✓])\uFE0F?\s*/u
const LEADING_OPEN = /^\s*[☐⬜🔲]/u
const OPEN = new Set(["☐", "⬜", "🔲"])
const AMBIGUOUS = new Set(["✅", "✔", "✓"])

/** Selects task checkboxes, which have a `[ ]` in the source. */
export const TASK_CHECKBOX = "input[type=checkbox]:not([readonly])"

function box(glyph: string): MdNode {
  const checked = !OPEN.has(glyph)
  return {
    type: "boxGlyph",
    data: { hName: "input", hProperties: { type: "checkbox", disabled: true, checked, readOnly: true } },
  }
}

function addClass(node: MdNode, className: string) {
  node.data = { ...node.data, hProperties: { ...node.data?.hProperties, className: [className] } }
}

function convertList(list: MdNode) {
  const items = (list.children ?? []).flatMap((item) => {
    const paragraph = item.children?.[0]
    const text = paragraph?.type === "paragraph" ? paragraph.children?.[0] : undefined
    return paragraph?.children && text?.type === "text" ? [{ item, paragraph, text }] : []
  })
  const hasOpen = items.some(({ text }) => LEADING_OPEN.test(text.value ?? ""))
  for (const { item, paragraph, text } of items) {
    const match = LEADING_BOX.exec(text.value ?? "")
    if (!match || (AMBIGUOUS.has(match[1]) && !hasOpen)) continue
    text.value = text.value!.slice(match[0].length)
    paragraph.children!.unshift(box(match[1]))
    addClass(item, "task-list-item")
    addClass(list, "contains-task-list")
  }
}

function convert(node: MdNode) {
  if (!node.children) return
  if (node.type === "list") convertList(node)
  node.children = node.children.flatMap((child) => {
    if (child.type !== "text" || !BALLOT.test(child.value ?? "")) {
      convert(child)
      return [child]
    }
    // The capture group keeps the glyphs: odd parts are boxes.
    return child.value!.split(BALLOT).flatMap((part, index) => {
      if (index % 2) return [box(part)]
      const value = index ? part.trimStart() : part
      return value ? [{ type: "text", value }] : []
    })
  })
}

/** Remark plugin: box characters become read-only checkboxes. */
export function remarkBoxGlyphs() {
  return (tree: unknown) => convert(tree as MdNode)
}
