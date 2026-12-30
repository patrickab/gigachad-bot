// Where a block that is inserted into a Markdown source goes.

const HEADER = /^---\r?\n[\s\S]*?\n---[ \t]*(?:\r?\n|$)/

/** `source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which must stay first. */
export function withBlockBelow(source: string, cursor: number | null, block: string): string {
  const headerEnd = HEADER.exec(source)?.[0].length ?? 0
  const lineEnd = cursor === null || cursor < headerEnd ? -1 : source.indexOf("\n", cursor)
  if (lineEnd === -1) return `${source.trimEnd()}\n\n${block}\n`
  return `${source.slice(0, lineEnd)}\n\n${block}\n${source.slice(lineEnd)}`
}
