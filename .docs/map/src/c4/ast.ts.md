# `src/c4/ast.ts`

Node types and checks of LikeC4's syntax tree, for the code that edits diagram source text.

LikeC4 is the architecture diagram language whose source files this service edits. Its public API stops at the finished model, but precise text edits need the parsed syntax tree. Keeping the node types here makes a renamed node type in LikeC4's grammar break in one place; names of node properties are also written out in the planners under `ops/`, which look up source positions by them.

Consumes:
- LikeC4's grammar: node type names and property shapes, restated here by hand
- LikeC4's `langium` member, protected in TypeScript but reachable at runtime, reached through a cast

Provides:
- Type guards and narrow node types for elements, connections, extends, views and view rules
- The definition of which view expressions the UI may edit: the wildcard and element references, with or without a selector

Invariants:
- Every grammar type string used by the service lives in this file

Facts:
- The compiler cannot check these shapes against LikeC4: a version bump of the package needs them verified by hand or test
- A predicate's comma list is linked from its last entry backwards, so it is reversed to get source order
- A dotted reference is a chain of name nodes linked from the last name to its parent

## Directory

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/ops/context.ts`](ops/context.ts.md)
- [`src/c4/ops/plan-delete.ts`](ops/plan-delete.ts.md)
- [`src/c4/ops/plan-elements.ts`](ops/plan-elements.ts.md)
- [`src/c4/ops/plan-views.ts`](ops/plan-views.ts.md)
- [`src/c4/workspace.ts`](workspace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ElementNode`](#interface-ElementNode) | interface | ×3 | ×5 |  | `src/c4/ast.ts:18-21` |
| [`ViewNode`](#interface-ViewNode) | interface | ×3 | ×8 | `view &lt;name> of &lt;viewOf> { &lt;rules> }` | `src/c4/ast.ts:35-41` |
| [`RelationNode`](#interface-RelationNode) | interface | ×2 | ×2 |  | `src/c4/ast.ts:23-26` |
| [`expressionEntries`](#interface-expressionEntries) | function | ×2 | ×2 | In source order. | `src/c4/ast.ts:98-102` |
| [`isPredicate`](#interface-isPredicate) | constant | ×2 | ×2 |  | `src/c4/ast.ts:83` |
| [`isRelation`](#interface-isRelation) | constant | ×2 | ×2 |  | `src/c4/ast.ts:80` |
| [`isView`](#interface-isView) | constant | ×2 | ×3 |  | `src/c4/ast.ts:82` |
| [`ElementNameNode`](#interface-ElementNameNode) | interface | ×1 | ×1 | One name of a dotted element reference; `parent` is the name before it, like `shop` in `shop.api`. | `src/c4/ast.ts:64-71` |
| [`bodyProperty`](#interface-bodyProperty) | constant | ×1 | ×2 |  | `src/c4/ast.ts:104-105` |
| [`isAutoLayoutRule`](#interface-isAutoLayoutRule) | constant | ×1 | ×1 |  | `src/c4/ast.ts:92` |
| [`isEditableExpression`](#interface-isEditableExpression) | constant | ×1 | ×1 | `*` and element references, optionally with `.*`, `.**` or `._`. | `src/c4/ast.ts:95` |
| [`isElement`](#interface-isElement) | constant | ×1 | ×1 |  | `src/c4/ast.ts:79` |
| [`isElementName`](#interface-isElementName) | constant | ×1 | ×2 |  | `src/c4/ast.ts:85-86` |
| [`isExtend`](#interface-isExtend) | constant | ×1 | ×1 |  | `src/c4/ast.ts:81` |
| [`isFqnRef`](#interface-isFqnRef) | constant | ×1 | ×1 |  | `src/c4/ast.ts:84` |
| [`langiumDocuments`](#interface-langiumDocuments) | function | ×1 | ×1 |  | `src/c4/ast.ts:111-116` |
| [`modelBlockOf`](#interface-modelBlockOf) | constant | ×1 | ×1 | The first one, if the document has several. | `src/c4/ast.ts:108-109` |
| [`writtenName`](#interface-writtenName) | constant | ×1 | ×2 | The dotted name as written up to `node`, like `shop.api`. | `src/c4/ast.ts:88-91` |
| [`ElementBody`](#interface-ElementBody) | interface | ×0 | ×0 | The grammar orders properties first, then tags, then nested elements. | `src/c4/ast.ts:13-16` |
| [`ExpressionsNode`](#interface-ExpressionsNode) | interface | ×0 | ×0 | A comma list, linked from its last entry backwards. | `src/c4/ast.ts:51-54` |
| [`ExtendNode`](#interface-ExtendNode) | interface | ×0 | ×0 | `extend &lt;element> { }`, adding children to an element declared elsewhere. | `src/c4/ast.ts:29-32` |
| [`FqnRefNode`](#interface-FqnRefNode) | interface | ×0 | ×0 | An element reference in a predicate; `selector` is the `.*`, `.**` or `._` suffix. | `src/c4/ast.ts:57-61` |
| [`PredicateNode`](#interface-PredicateNode) | interface | ×0 | ×0 | An `include` or `exclude` rule. | `src/c4/ast.ts:44-48` |
| [`PropertyNode`](#interface-PropertyNode) | interface | ×0 | ×0 | Like `title 'Shop'` in an element body. | `src/c4/ast.ts:7-10` |

<a id="interface-ElementNode"></a>

**`ElementNode`** · `src/c4/ast.ts:18-21` · interface · ×3 files · ×5 uses

```ts
export interface ElementNode extends AstNode
```

<a id="interface-ViewNode"></a>

**`ViewNode`** · `src/c4/ast.ts:35-41` · interface · ×3 files · ×8 uses

```ts
export interface ViewNode extends AstNode
```

`view <name> of <viewOf> { <rules> }`

<a id="interface-RelationNode"></a>

**`RelationNode`** · `src/c4/ast.ts:23-26` · interface · ×2 files · ×2 uses

```ts
export interface RelationNode extends AstNode
```

<a id="interface-expressionEntries"></a>

**`expressionEntries`** · `src/c4/ast.ts:98-102` · function · ×2 files · ×2 uses

```ts
export function expressionEntries(exprs: ExpressionsNode | undefined): AstNode[]
```

In source order.

<a id="interface-isPredicate"></a>

**`isPredicate`** · `src/c4/ast.ts:83` · constant · ×2 files · ×2 uses

```ts
export const isPredicate
```

<a id="interface-isRelation"></a>

**`isRelation`** · `src/c4/ast.ts:80` · constant · ×2 files · ×2 uses

```ts
export const isRelation
```

<a id="interface-isView"></a>

**`isView`** · `src/c4/ast.ts:82` · constant · ×2 files · ×3 uses

```ts
export const isView
```

<a id="interface-ElementNameNode"></a>

**`ElementNameNode`** · `src/c4/ast.ts:64-71` · interface · ×1 files · ×1 uses

```ts
export interface ElementNameNode extends AstNode
```

One name of a dotted element reference; `parent` is the name before it, like `shop` in `shop.api`.

<a id="interface-bodyProperty"></a>

**`bodyProperty`** · `src/c4/ast.ts:104-105` · constant · ×1 files · ×2 uses

```ts
export const bodyProperty
```

<a id="interface-isAutoLayoutRule"></a>

**`isAutoLayoutRule`** · `src/c4/ast.ts:92` · constant · ×1 files · ×1 uses

```ts
export const isAutoLayoutRule
```

<a id="interface-isEditableExpression"></a>

**`isEditableExpression`** · `src/c4/ast.ts:95` · constant · ×1 files · ×1 uses

```ts
export const isEditableExpression
```

`*` and element references, optionally with `.*`, `.**` or `._`.

<a id="interface-isElement"></a>

**`isElement`** · `src/c4/ast.ts:79` · constant · ×1 files · ×1 uses

```ts
export const isElement
```

<a id="interface-isElementName"></a>

**`isElementName`** · `src/c4/ast.ts:85-86` · constant · ×1 files · ×2 uses

```ts
export const isElementName
```

<a id="interface-isExtend"></a>

**`isExtend`** · `src/c4/ast.ts:81` · constant · ×1 files · ×1 uses

```ts
export const isExtend
```

<a id="interface-isFqnRef"></a>

**`isFqnRef`** · `src/c4/ast.ts:84` · constant · ×1 files · ×1 uses

```ts
export const isFqnRef
```

<a id="interface-langiumDocuments"></a>

**`langiumDocuments`** · `src/c4/ast.ts:111-116` · function · ×1 files · ×1 uses

```ts
export function langiumDocuments(lc: LikeC4): LangiumDocument[]
```

<a id="interface-modelBlockOf"></a>

**`modelBlockOf`** · `src/c4/ast.ts:108-109` · constant · ×1 files · ×1 uses

```ts
export const modelBlockOf
```

The first one, if the document has several.

<a id="interface-writtenName"></a>

**`writtenName`** · `src/c4/ast.ts:88-91` · constant · ×1 files · ×2 uses

```ts
export const writtenName
```

The dotted name as written up to `node`, like `shop.api`.

<a id="interface-ElementBody"></a>

**`ElementBody`** · `src/c4/ast.ts:13-16` · interface · ×0 files · ×0 uses

```ts
export interface ElementBody extends AstNode
```

The grammar orders properties first, then tags, then nested elements.

<a id="interface-ExpressionsNode"></a>

**`ExpressionsNode`** · `src/c4/ast.ts:51-54` · interface · ×0 files · ×0 uses

```ts
export interface ExpressionsNode extends AstNode
```

A comma list, linked from its last entry backwards.

<a id="interface-ExtendNode"></a>

**`ExtendNode`** · `src/c4/ast.ts:29-32` · interface · ×0 files · ×0 uses

```ts
export interface ExtendNode extends AstNode
```

`extend <element> { }`, adding children to an element declared elsewhere.

<a id="interface-FqnRefNode"></a>

**`FqnRefNode`** · `src/c4/ast.ts:57-61` · interface · ×0 files · ×0 uses

```ts
export interface FqnRefNode extends AstNode
```

An element reference in a predicate; `selector` is the `.*`, `.**` or `._` suffix.

<a id="interface-PredicateNode"></a>

**`PredicateNode`** · `src/c4/ast.ts:44-48` · interface · ×0 files · ×0 uses

```ts
export interface PredicateNode extends AstNode
```

An `include` or `exclude` rule.

<a id="interface-PropertyNode"></a>

**`PropertyNode`** · `src/c4/ast.ts:7-10` · interface · ×0 files · ×0 uses

```ts
export interface PropertyNode extends AstNode
```

Like `title 'Shop'` in an element body.
