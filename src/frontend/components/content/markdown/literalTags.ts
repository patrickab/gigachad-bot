// Raw HTML tags the markdown renderer shows as text: tags its sanitizer would drop, and allowed tags left unpaired.
// - Without it `<skill>` vanishes (the sanitizer strips unknown elements) and a lone `<b>` bolds the rest of a paragraph
// - A `<details>` with its summary may stay open: its end is still streaming in, the browser closes it
// - Tags pair across the sibling `html` nodes of one markdown parent: remark splits `<b>x</b>` into two inline nodes
// - Only the `<` is escaped, as `&lt;`: rehype-raw (Streamdown's default chain) turns it back into text
// - LaTeXMarkdown.tsx passes the tag names of Streamdown's sanitize schema, so both agree on what is allowed

const TAG = /<(\/?)([a-zA-Z][\w-]*)(?:\s[^<>]*)?>/g
const VOID_TAGS = new Set(["area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"])

interface TagToken {
  valueIndex: number
  start: number
  name: string
  isClosing: boolean
}

interface MarkdownNode {
  type: string
  value?: string
  children?: MarkdownNode[]
}

function tagsOf(value: string, valueIndex: number): TagToken[] {
  return [...value.matchAll(TAG)].map((match) => ({
    valueIndex,
    start: match.index,
    name: match[2].toLowerCase(),
    isClosing: match[1] === "/",
  }))
}

/** Tags that must show as text: not allowed, or allowed but without their partner. */
function literalTagsOf(tags: TagToken[], allowedTags: ReadonlySet<string>): Set<TagToken> {
  const literal = new Set<TagToken>()
  const open: TagToken[] = []
  for (const tag of tags) {
    if (!allowedTags.has(tag.name)) {
      literal.add(tag)
      continue
    }
    if (VOID_TAGS.has(tag.name)) continue
    if (!tag.isClosing) {
      open.push(tag)
      continue
    }
    const openerIndex = open.map((opener) => opener.name).lastIndexOf(tag.name)
    if (openerIndex === -1) {
      literal.add(tag)
      continue
    }
    const unclosedInside = open.splice(openerIndex).slice(1)
    unclosedInside.forEach((unclosed) => literal.add(unclosed))
  }
  open.forEach((unclosed) => {
    const next = tags[tags.indexOf(unclosed) + 1]
    const isOpenToggle = unclosed.name === "details" && next?.name === "summary" && !literal.has(next) && !open.includes(next)
    if (!isOpenToggle) literal.add(unclosed)
  })
  return literal
}

function escapeAt(value: string, tagStarts: number[]): string {
  let escaped = value
  for (const start of [...tagStarts].sort((a, b) => b - a)) {
    escaped = `${escaped.slice(0, start)}&lt;${escaped.slice(start + 1)}`
  }
  return escaped
}

/** `htmlValues`, one markdown parent's raw HTML in order, with every tag that must show as text escaped. */
export function escapeLiteralTags(htmlValues: string[], allowedTags: ReadonlySet<string>): string[] {
  const tags = htmlValues.flatMap(tagsOf)
  const literal = literalTagsOf(tags, allowedTags)
  return htmlValues.map((value, valueIndex) => {
    const literalStarts = tags.filter((tag) => tag.valueIndex === valueIndex && literal.has(tag)).map((tag) => tag.start)
    return escapeAt(value, literalStarts)
  })
}

/** Remark plugin: raw HTML tags outside `allowedTags`, and unpaired allowed ones, render as literal text. */
export function remarkLiteralTags(allowedTags: string[]) {
  const allowed = new Set(allowedTags)
  const escapeChildren = (parent: MarkdownNode): void => {
    const children = parent.children ?? []
    const htmlNodes = children.filter((child) => child.type === "html")
    const escaped = escapeLiteralTags(htmlNodes.map((node) => node.value ?? ""), allowed)
    htmlNodes.forEach((node, index) => { node.value = escaped[index] })
    children.forEach(escapeChildren)
  }
  return escapeChildren
}
