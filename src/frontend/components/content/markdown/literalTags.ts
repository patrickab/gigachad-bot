// Shows raw HTML tags as text that would otherwise vanish (`<skill>`) or format the rest of a paragraph (a lone `<b>`).
import type { Nodes } from "mdast"

const TAG = /<(\/?)([a-zA-Z][\w-]*)(?:\s[^<>]*)?>/g
/** Void tags the sanitizer does not allow, so they always show as text. */
export const VOID_TAGS_SHOWN_AS_TEXT: ReadonlySet<string> = new Set(["area", "base", "col", "embed", "link", "meta", "track", "wbr"])
export const VOID_TAGS: ReadonlySet<string> = new Set([...VOID_TAGS_SHOWN_AS_TEXT, "br", "hr", "img", "input", "source"])

interface TagToken {
  valueIndex: number
  start: number
  name: string
  isClosing: boolean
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
    // Its end may still be streaming in, the browser closes it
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

/**
 * `htmlValues` with every tag that must show as text escaped.
 * They are all raw HTML of one markdown parent, in order: remark splits `<b>x</b>` into two of them.
 */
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
  const escapeChildren = (parent: Nodes): void => {
    if (!("children" in parent)) return
    const children: Nodes[] = parent.children
    const htmlNodes = children.filter((child) => child.type === "html")
    const escaped = escapeLiteralTags(htmlNodes.map((node) => node.value), allowed)
    htmlNodes.forEach((node, index) => { node.value = escaped[index] })
    children.forEach(escapeChildren)
  }
  return escapeChildren
}
