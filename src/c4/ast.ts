// Types and readers for the LikeC4 syntax tree. Its grammar's `$type` strings and node
// shapes are kept here, so that a grammar change breaks in one place.
import type { LikeC4 } from '@likec4/language-services/node'
import type { AstNode, LangiumDocument, Reference } from 'langium'

/** Like `title 'Shop'` in an element body. */
export interface PropertyNode extends AstNode {
  key?: string
  value?: AstNode
}

/** The grammar orders properties first, then tags, then nested elements. */
export interface ElementBody extends AstNode {
  props?: PropertyNode[]
  tags?: AstNode
}

export interface ElementNode extends AstNode {
  readonly $type: 'Element'
  body?: ElementBody
}

export interface RelationNode extends AstNode {
  readonly $type: 'Relation'
  target?: AstNode
}

/** `extend <element> { }`, adding children to an element declared elsewhere. */
export interface ExtendNode extends AstNode {
  readonly $type: 'ExtendElement'
  element?: AstNode
}

/** `view <name> of <viewOf> { <rules> }` */
export interface ViewNode extends AstNode {
  readonly $type: 'ElementView'
  name?: string
  extends?: unknown
  viewOf?: AstNode
  body?: AstNode & { rules?: AstNode[] }
}

/** An `include` or `exclude` rule. */
export interface PredicateNode extends AstNode {
  readonly $type: 'ViewRulePredicate'
  isInclude?: boolean
  exprs?: ExpressionsNode
}

/** A comma list, linked from its last entry backwards. */
export interface ExpressionsNode extends AstNode {
  value?: AstNode
  prev?: ExpressionsNode
}

/** An element reference in a predicate; `selector` is the `.*`, `.**` or `._` suffix. */
export interface FqnRefNode extends AstNode {
  readonly $type: 'FqnRefExpr'
  ref?: { value?: { ref?: AstNode } }
  selector?: string
}

/** One name of a dotted element reference; `parent` is the name before it, like `shop` in `shop.api`. */
export interface ElementNameNode extends AstNode {
  readonly $type: 'FqnRef' | 'StrictFqnElementRef'
  parent?: ElementNameNode
  /** The reference of a `FqnRef`. */
  value?: Reference
  /** The reference of a `StrictFqnElementRef`. */
  el?: Reference
}

interface DocumentRoot extends AstNode {
  models?: AstNode[]
}

const isType = <T extends AstNode>(type: T['$type']) => (node: AstNode | undefined): node is T => node?.$type === type

export const isElement = isType<ElementNode>('Element')
export const isRelation = isType<RelationNode>('Relation')
export const isExtend = isType<ExtendNode>('ExtendElement')
export const isView = isType<ViewNode>('ElementView')
export const isPredicate = isType<PredicateNode>('ViewRulePredicate')
export const isFqnRef = isType<FqnRefNode>('FqnRefExpr')
export const isElementName = (node: AstNode | undefined): node is ElementNameNode =>
  node?.$type === 'FqnRef' || node?.$type === 'StrictFqnElementRef'
/** The dotted name as written up to `node`, like `shop.api`. */
export const writtenName = (node: ElementNameNode): string => {
  const name = (node.value ?? node.el)?.$refText ?? ''
  return node.parent ? `${writtenName(node.parent)}.${name}` : name
}
export const isAutoLayoutRule = (node: AstNode) => node.$type === 'ViewRuleAutoLayout'

/** `*` and element references, optionally with `.*`, `.**` or `._`. */
export const isEditableExpression = (node: AstNode) => node.$type === 'WildcardExpression' || isFqnRef(node)

/** In source order. */
export function expressionEntries(exprs: ExpressionsNode | undefined): AstNode[] {
  const entries: AstNode[] = []
  for (let cursor = exprs; cursor; cursor = cursor.prev) if (cursor.value) entries.unshift(cursor.value)
  return entries
}

export const bodyProperty = (element: ElementNode, key: string): PropertyNode | undefined =>
  element.body?.props?.find((prop) => prop.key === key)

/** The first one, if the document has several. */
export const modelBlockOf = (document: LangiumDocument): AstNode | undefined =>
  (document.parseResult.value as DocumentRoot).models?.[0]

export function langiumDocuments(lc: LikeC4): LangiumDocument[] {
  // `langium` is TypeScript-protected on LikeC4, not runtime-private; the
  // public API stops at the model, but surgical edits need the syntax tree.
  const { langium } = lc as unknown as { langium: { shared: { workspace: { LangiumDocuments: { all: { toArray(): LangiumDocument[] } } } } } }
  return langium.shared.workspace.LangiumDocuments.all.toArray()
}
