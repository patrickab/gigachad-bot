// Planners that delete elements and connections, or clean up after a hand edit that did, taking every
// use of a removed element along. A reference that never named one (a typo) stays, as an error to report.
import { AstUtils, type AstNode, type ReferenceInfo } from 'langium'
import { isElementName, isExtend, isRelation, isView, writtenName, type ElementNameNode, type ViewNode } from '../ast.ts'
import { isWithin } from '../fqn.ts'
import { Workspace, type Sources } from '../workspace.ts'
import { cst, type PlanContext } from './context.ts'
import { OperationError, type Op, type Plan } from './operation.ts'
import { dropEntries, predicates } from './plan-views.ts'
import type { Span, TextEdit } from './text.ts'

/**
 * Removes whole-line `spans` (one inside another goes with it) and applies the
 * entry `edits` that do not fall inside a removed span.
 */
function cut(c: PlanContext, spans: Span[], edits: TextEdit[]): Plan {
  const outermost = spans.filter((span) => !spans.some((other) => other !== span && other.file === span.file
    && other.start <= span.start && other.end >= span.end && (other.start !== span.start || other.end !== span.end)))
  const removals = outermost.filter((span, index) => outermost.findIndex((other) => other.file === span.file && other.start === span.start) === index)
    .map((span) => c.remove(span.file, span.start, span.end))
  const rest = edits.filter((edit) => !removals.some((gone) => gone.file === edit.file && gone.start <= edit.start && gone.end >= edit.end))
  return { edits: [...removals, ...rest] }
}

const inside = (node: AstNode, ancestor: AstNode | undefined) => {
  for (let cursor: AstNode | undefined = node; cursor; cursor = cursor.$container) if (cursor === ancestor) return true
  return false
}

/**
 * Everything holding a reference that `namesGone`: connections, a `view x of gone`,
 * an `extend gone` block (cut whole) and `include`/`exclude` entries (dropped from their rules).
 */
function uses(c: PlanContext, namesGone: (info: ReferenceInfo) => boolean): { spans: Span[], edits: TextEdit[] } {
  const dangling: AstNode[] = []
  const views: ViewNode[] = []
  for (const { document } of c.ws.documents()) {
    for (const node of AstUtils.streamAllContents(document.parseResult.value)) {
      if (isView(node)) views.push(node)
      for (const info of AstUtils.streamReferences(node)) {
        if (namesGone(info)) dangling.push(info.container)
      }
    }
  }
  const spans = new Map<AstNode, Span>()
  for (const node of dangling) {
    for (let cursor: AstNode | undefined = node; cursor; cursor = cursor.$container) {
      if (isRelation(cursor) || (isView(cursor) && inside(node, cursor.viewOf)) || (isExtend(cursor) && inside(node, cursor.element))) {
        spans.set(cursor, { file: c.ws.documentPath(cursor), start: cst(cursor).offset, end: cst(cursor).end })
        break
      }
    }
  }
  const edits: TextEdit[] = []
  for (const view of views) {
    const doomed = new Set(predicates(c, view).flatMap((rule) => rule.entries)
      .filter((entry) => dangling.some((node) => inside(node, entry.node))).map((entry) => entry.node))
    if (doomed.size > 0) edits.push(...dropEntries(c, view, doomed))
  }
  return { spans: [...spans.values()], edits }
}

/**
 * Deleting takes every use of the deleted elements along: their connections and the
 * view entries, views and `extend` blocks naming them.
 */
export function deleteElements(c: PlanContext, op: Op<'delete'>): Plan {
  const selected = [...op.elements.map((fqn) => c.element(fqn)), ...op.relations.map((id) => c.relation(id))]
    .map((node) => ({ file: c.ws.documentPath(node), start: cst(node).offset, end: cst(node).end }))
  if (selected.length === 0) throw new OperationError('Nothing selected to delete')
  const { spans, edits } = uses(c, ({ reference }) => {
    const target = c.ws.fqnOf(reference.ref)
    return target !== undefined && op.elements.some((fqn) => isWithin(target, fqn))
  })
  return cut(c, [...selected, ...spans], edits)
}

/** What the sources before a hand edit declared, and which elements their references named. */
interface Former {
  ids: Set<string>
  /** `<file> <name as written>` -> the elements it named; a short name means different ones in different places. */
  named: Map<string, Set<string>>
}

const useKey = (ws: Workspace, node: ElementNameNode) => `${ws.documentPath(node)} ${writtenName(node)}`

async function readFormer(sources: Sources): Promise<Former> {
  const ws = await Workspace.open(sources)
  try {
    const named: Former['named'] = new Map()
    for (const { document } of ws.documents()) {
      for (const node of AstUtils.streamAllContents(document.parseResult.value)) {
        if (!isElementName(node)) continue
        const target = ws.fqnOf((node.value ?? node.el)?.ref)
        if (target === undefined) continue
        const key = useKey(ws, node)
        named.set(key, (named.get(key) ?? new Set()).add(target))
      }
    }
    return { ids: new Set(await ws.elementIds()), named }
  } finally {
    await ws.dispose()
  }
}

/**
 * Takes the uses of the elements a hand edit removed along, as deleting them in the diagram does.
 * An unresolved reference is such a use when it is written as the full id of a removed element,
 * or when the same name in the same file named only removed ones before.
 * An element whose id changed counts as removed.
 */
export async function pruneDangling(c: PlanContext, op: Op<'pruneDangling'>): Promise<Plan> {
  if (c.ws.errors.length === 0) return { edits: [] }
  const former = await readFormer(op.before)
  const left = new Set(await c.ws.elementIds())
  const isRemoved = (fqn: string) => former.ids.has(fqn) && !left.has(fqn)
  const { spans, edits } = uses(c, ({ container, reference }) => {
    if (reference.ref || !isElementName(container)) return false
    const targets = former.named.get(useKey(c.ws, container))
    return isRemoved(writtenName(container)) || (targets !== undefined && [...targets].every(isRemoved))
  })
  return cut(c, spans, edits)
}
