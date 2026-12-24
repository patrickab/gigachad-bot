// The rendered markdown tree (hast) as the app's own steps read it: the fields they use, and the text of a node.
// - Read by formulas.tsx, addresses.ts and SortableTable.tsx; Streamdown hands the same nodes to components as `node`

export interface HastNode {
  type: string
  tagName?: string
  value?: string
  children?: HastNode[]
  properties?: Record<string, unknown>
}

export function textOf(node: HastNode | undefined): string {
  if (!node) return ""
  if (node.type === "text") return node.value ?? ""
  return (node.children ?? []).map(textOf).join("")
}
