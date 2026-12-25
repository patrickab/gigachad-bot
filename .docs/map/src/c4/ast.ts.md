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
| [`ElementNode`](#interface-ElementNode) | interface | ×3 | ×5 |  | `src/c4/ast.ts:19-22` |
| [`ViewNode`](#interface-ViewNode) | interface | ×3 | ×8 | `view &lt;name> of &lt;viewOf> { &lt;rules> }`. | `src/c4/ast.ts:36-42` |
| [`RelationNode`](#interface-RelationNode) | interface | ×2 | ×2 |  | `src/c4/ast.ts:24-27` |
| [`expressionEntries`](#interface-expressionEntries) | function | ×2 | ×2 | Entries of a predicate's comma list, in source order. | `src/c4/ast.ts:99-103` |
| [`isPredicate`](#interface-isPredicate) | constant | ×2 | ×2 |  | `src/c4/ast.ts:84` |
| [`isRelation`](#interface-isRelation) | constant | ×2 | ×2 |  | `src/c4/ast.ts:81` |
| [`isView`](#interface-isView) | constant | ×2 | ×3 |  | `src/c4/ast.ts:83` |
| [`ElementNameNode`](#interface-ElementNameNode) | interface | ×1 | ×1 | One name of a dotted element reference; `parent` is the name before it, like `shop` in `shop.api`. | `src/c4/ast.ts:65-72` |
| [`bodyProperty`](#interface-bodyProperty) | constant | ×1 | ×2 | The body property named `key`, like an element's `title` or `description`. | `src/c4/ast.ts:106-107` |
| [`isAutoLayoutRule`](#interface-isAutoLayoutRule) | constant | ×1 | ×1 |  | `src/c4/ast.ts:93` |
| [`isEditableExpression`](#interface-isEditableExpression) | constant | ×1 | ×1 | Predicates an editable view may use: `*` and element references, optionally with `.*`, `.**`, `._`. | `src/c4/ast.ts:96` |
| [`isElement`](#interface-isElement) | constant | ×1 | ×1 |  | `src/c4/ast.ts:80` |
| [`isElementName`](#interface-isElementName) | constant | ×1 | ×2 |  | `src/c4/ast.ts:86-87` |
| [`isExtend`](#interface-isExtend) | constant | ×1 | ×1 |  | `src/c4/ast.ts:82` |
| [`isFqnRef`](#interface-isFqnRef) | constant | ×1 | ×1 |  | `src/c4/ast.ts:85` |
| [`langiumDocuments`](#interface-langiumDocuments) | function | ×1 | ×1 | Every Langium document LikeC4 loaded. | `src/c4/ast.ts:114-119` |
| [`modelBlockOf`](#interface-modelBlockOf) | constant | ×1 | ×1 | The first `model { }` block of a document. | `src/c4/ast.ts:110-111` |
| [`writtenName`](#interface-writtenName) | constant | ×1 | ×2 | The dotted name written up to `node`, like `shop.api`. | `src/c4/ast.ts:89-92` |
| [`ElementBody`](#interface-ElementBody) | interface | ×0 | ×0 | An element's `{ }` body: properties first, then tags, then nested elements. | `src/c4/ast.ts:14-17` |
| [`ExpressionsNode`](#interface-ExpressionsNode) | interface | ×0 | ×0 | A predicate's comma list, linked from its last entry backwards. | `src/c4/ast.ts:52-55` |
| [`ExtendNode`](#interface-ExtendNode) | interface | ×0 | ×0 | `extend &lt;element> { }`, adding children to an element declared elsewhere. | `src/c4/ast.ts:30-33` |
| [`FqnRefNode`](#interface-FqnRefNode) | interface | ×0 | ×0 | An element reference in a predicate; `selector` is the `.*`, `.**` or `._` suffix. | `src/c4/ast.ts:58-62` |
| [`PredicateNode`](#interface-PredicateNode) | interface | ×0 | ×0 | An `include` or `exclude` rule. | `src/c4/ast.ts:45-49` |
| [`PropertyNode`](#interface-PropertyNode) | interface | ×0 | ×0 | A `key value` property in an element body, like `title 'Shop'`. | `src/c4/ast.ts:8-11` |

<a id="interface-ElementNode"></a>

**`ElementNode`** · `src/c4/ast.ts:19-22` · interface · ×3 files · ×5 uses

```ts
export interface ElementNode extends AstNode
```

<a id="interface-ViewNode"></a>

**`ViewNode`** · `src/c4/ast.ts:36-42` · interface · ×3 files · ×8 uses

```ts
export interface ViewNode extends AstNode
```

`view <name> of <viewOf> { <rules> }`.

<a id="interface-RelationNode"></a>

**`RelationNode`** · `src/c4/ast.ts:24-27` · interface · ×2 files · ×2 uses

```ts
export interface RelationNode extends AstNode
```

<a id="interface-expressionEntries"></a>

**`expressionEntries`** · `src/c4/ast.ts:99-103` · function · ×2 files · ×2 uses

```ts
export function expressionEntries(exprs: ExpressionsNode | undefined): AstNode[]
```

Entries of a predicate's comma list, in source order.

<a id="interface-isPredicate"></a>

**`isPredicate`** · `src/c4/ast.ts:84` · constant · ×2 files · ×2 uses

```ts
export const isPredicate
```

<a id="interface-isRelation"></a>

**`isRelation`** · `src/c4/ast.ts:81` · constant · ×2 files · ×2 uses

```ts
export const isRelation
```

<a id="interface-isView"></a>

**`isView`** · `src/c4/ast.ts:83` · constant · ×2 files · ×3 uses

```ts
export const isView
```

<a id="interface-ElementNameNode"></a>

**`ElementNameNode`** · `src/c4/ast.ts:65-72` · interface · ×1 files · ×1 uses

```ts
export interface ElementNameNode extends AstNode
```

One name of a dotted element reference; `parent` is the name before it, like `shop` in `shop.api`.

<a id="interface-bodyProperty"></a>

**`bodyProperty`** · `src/c4/ast.ts:106-107` · constant · ×1 files · ×2 uses

```ts
export const bodyProperty
```

The body property named `key`, like an element's `title` or `description`.

<a id="interface-isAutoLayoutRule"></a>

**`isAutoLayoutRule`** · `src/c4/ast.ts:93` · constant · ×1 files · ×1 uses

```ts
export const isAutoLayoutRule
```

<a id="interface-isEditableExpression"></a>

**`isEditableExpression`** · `src/c4/ast.ts:96` · constant · ×1 files · ×1 uses

```ts
export const isEditableExpression
```

Predicates an editable view may use: `*` and element references, optionally with `.*`, `.**`, `._`.

<a id="interface-isElement"></a>

**`isElement`** · `src/c4/ast.ts:80` · constant · ×1 files · ×1 uses

```ts
export const isElement
```

<a id="interface-isElementName"></a>

**`isElementName`** · `src/c4/ast.ts:86-87` · constant · ×1 files · ×2 uses

```ts
export const isElementName
```

<a id="interface-isExtend"></a>

**`isExtend`** · `src/c4/ast.ts:82` · constant · ×1 files · ×1 uses

```ts
export const isExtend
```

<a id="interface-isFqnRef"></a>

**`isFqnRef`** · `src/c4/ast.ts:85` · constant · ×1 files · ×1 uses

```ts
export const isFqnRef
```

<a id="interface-langiumDocuments"></a>

**`langiumDocuments`** · `src/c4/ast.ts:114-119` · function · ×1 files · ×1 uses

```ts
export function langiumDocuments(lc: LikeC4): LangiumDocument[]
```

Every Langium document LikeC4 loaded.

<a id="interface-modelBlockOf"></a>

**`modelBlockOf`** · `src/c4/ast.ts:110-111` · constant · ×1 files · ×1 uses

```ts
export const modelBlockOf
```

The first `model { }` block of a document.

<a id="interface-writtenName"></a>

**`writtenName`** · `src/c4/ast.ts:89-92` · constant · ×1 files · ×2 uses

```ts
export const writtenName
```

The dotted name written up to `node`, like `shop.api`.

<a id="interface-ElementBody"></a>

**`ElementBody`** · `src/c4/ast.ts:14-17` · interface · ×0 files · ×0 uses

```ts
export interface ElementBody extends AstNode
```

An element's `{ }` body: properties first, then tags, then nested elements.

<a id="interface-ExpressionsNode"></a>

**`ExpressionsNode`** · `src/c4/ast.ts:52-55` · interface · ×0 files · ×0 uses

```ts
export interface ExpressionsNode extends AstNode
```

A predicate's comma list, linked from its last entry backwards.

<a id="interface-ExtendNode"></a>

**`ExtendNode`** · `src/c4/ast.ts:30-33` · interface · ×0 files · ×0 uses

```ts
export interface ExtendNode extends AstNode
```

`extend <element> { }`, adding children to an element declared elsewhere.

<a id="interface-FqnRefNode"></a>

**`FqnRefNode`** · `src/c4/ast.ts:58-62` · interface · ×0 files · ×0 uses

```ts
export interface FqnRefNode extends AstNode
```

An element reference in a predicate; `selector` is the `.*`, `.**` or `._` suffix.

<a id="interface-PredicateNode"></a>

**`PredicateNode`** · `src/c4/ast.ts:45-49` · interface · ×0 files · ×0 uses

```ts
export interface PredicateNode extends AstNode
```

An `include` or `exclude` rule.

<a id="interface-PropertyNode"></a>

**`PropertyNode`** · `src/c4/ast.ts:8-11` · interface · ×0 files · ×0 uses

```ts
export interface PropertyNode extends AstNode
```

A `key value` property in an element body, like `title 'Shop'`.
