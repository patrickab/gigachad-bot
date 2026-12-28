// Which element or component draws each markdown element: plain elements for `markdown.css`, the app's own renderers for fenced code and tables.
// Fenced code shows as a diagram when its language says so, or its text while it is untagged or `text`, else as a code block.

import type { ComponentType } from "react"
import type { Components } from "streamdown"
import type { CodeBlockProps } from "@gigachad/chat-ui"
import { SORTABLE_TABLE_COMPONENTS } from "@/components/content/markdown/SortableTable"

export interface CodeRenderers {
  code: ComponentType<CodeBlockProps>
  mermaid: ComponentType<{ code: string }>
  markmap: ComponentType<{ code: string }>
}

function isMermaidCode(code: string): boolean {
  return /^\s*(graph|flowchart|sequenceDiagram|classDiagram|stateDiagram|erDiagram|gantt|pie|gitGraph|journey|requirementDiagram|mindmap|timeline|sankey|xychart|block-beta|packet-beta|architecture-beta)\b/i.test(code)
}

function containsAsciiTableArt(code: string): boolean {
  const boxChars = (code.match(/[─-╿▀-▟]/g) || []).length
  const lines = code.split("\n").length
  return boxChars >= 8 && lines >= 3
}

/** Table elements of an editable document: focusable cells and the strips that add a row or a column. */
export const EDITABLE_TABLE_COMPONENTS: Components = {
  table: ({ children, node: _node, ...props }) => (
    <div className="gc-markdown-table-frame gc-markdown-table-editable">
      <div className="gc-markdown-table-wrap">
        <table {...props}>{children}</table>
      </div>
      <button type="button" data-table-add="column" aria-label="Add column" />
      <button type="button" data-table-add="row" aria-label="Add row" />
    </div>
  ),
  tbody: "tbody",
  th: ({ node: _node, ...props }) => <th tabIndex={0} {...props} />,
  td: ({ node: _node, ...props }) => <td tabIndex={0} {...props} />,
}

/** Plain elements for everything but links, images and formulas, with fenced code drawn by `renderers`. */
export function proseComponents(renderers: CodeRenderers): Components {
  const { code: Code, mermaid: Mermaid, markmap: Markmap } = renderers
  return {
    h1: "h1",
    h2: "h2",
    h3: "h3",
    h4: "h4",
    h5: "h5",
    h6: "h6",
    p: "p",
    ul: "ul",
    ol: "ol",
    li: "li",
    blockquote: "blockquote",
    hr: "hr",
    strong: "strong",
    em: "em",
    del: "del",
    ...SORTABLE_TABLE_COMPONENTS,
    thead: "thead",
    tr: "tr",
    td: "td",
    // Not split through Streamdown's `inlineCode`: that wraps `code` anew with every new component map, and each code block and diagram would mount anew
    code: (props) => {
      const isFenced = "data-block" in props
      if (!isFenced) return <code {...props} />
      const { className, children } = props
      // Names such as `c++` and `c#` count, attribute syntax such as `{python}` does not
      const match = /language-([\w+#.-]+)/.exec(className || "")
      const codeString = String(children).replace(/\n$/, "")
      if (match?.[1] === "markmap" || className?.includes("markmap")) {
        return <Markmap code={codeString} />
      }
      const isMermaid = match?.[1].toLowerCase() === "mermaid"
      const isPlainText = match?.[1] === "text" || !/language-\S/.test(className || "")
      if (isMermaid || (isPlainText && isMermaidCode(codeString))) {
        return <Mermaid code={codeString} />
      }
      if (!match && containsAsciiTableArt(codeString)) {
        return <Code codeString={codeString} language="text" plain />
      }
      return <Code codeString={codeString} language={match?.[1] || "text"} />
    },
  }
}
