// Formulas in rendered markdown: KaTeX's own markup, drawn once per formula however often the text around it is parsed again.
// - The rehype step puts one `gc-formula` element per formula into the tree, holding its TeX as text (SortableTable.tsx sorts by it); `Formula` draws it
// - The step runs after the sanitizer, which drops a `gc-formula` written as raw HTML: only KaTeX's output is set as HTML
// - KaTeX loads with the first formula (katex.ts), which shows as its source until then
// - The markup's root element is React's own, without a wrapper: display formulas are blocks of the text (BlockLayer.tsx, `markdown.css`)
"use client"

import { useMemo, type ReactElement } from "react"
import type { Components } from "streamdown"
import { textOf, type HastNode } from "@/components/content/markdown/hast"
import { formulaSource, useKatex } from "@/components/content/markdown/katex"

type Katex = NonNullable<ReturnType<typeof useKatex>>

const FORMULA_TAG = "gc-formula"
const MAX_CACHED_FORMULAS = 500
const ERROR_COLOR = "var(--color-muted-foreground)"
/** KaTeX's root element, which carries only a class unless the whole formula is an error. */
const KATEX_ROOT = /^<span class="([^"]*)">([\s\S]*)<\/span>$/

/** Drawn formulas, the least recently used first. */
const drawnFormulas = new Map<string, ReactElement>()

function isMathCode(node: HastNode): boolean {
  const classNames = node.properties?.className
  return node.tagName === "code" && Array.isArray(classNames) && classNames.includes("language-math")
}

/** Replaces math code by formula elements: `<pre><code>` is a display formula, `<code>` alone an inline one. */
function replaceMathCode(parent: HastNode): void {
  parent.children?.forEach((child, index, siblings) => {
    const isDisplay = child.tagName === "pre" && !!child.children?.some(isMathCode)
    if (!isDisplay && !isMathCode(child)) return replaceMathCode(child)
    siblings[index] = {
      type: "element",
      tagName: FORMULA_TAG,
      properties: { display: isDisplay },
      children: [{ type: "text", value: textOf(child) }],
    }
  })
}

/** Rehype plugin: marks every formula for `FORMULA_COMPONENTS` to draw. */
export function rehypeFormulas() {
  return replaceMathCode
}

/** KaTeX's element for the formula, null when it draws the whole of it as an error. */
function katexElement(katex: Katex, tex: string, displayMode: boolean, throwOnError: boolean): ReactElement | null {
  const markup = katex.renderToString(tex, { displayMode, throwOnError, strict: "ignore", errorColor: ERROR_COLOR })
  const root = KATEX_ROOT.exec(markup)
  return root && <span className={root[1]} dangerouslySetInnerHTML={{ __html: root[2] }} />
}

function drawFormula(katex: Katex, tex: string, isDisplay: boolean): ReactElement {
  try {
    // Without `throwOnError` only an unknown command shows as an error, the rest as usual. With it KaTeX names why it rejects the whole.
    const drawn = katexElement(katex, tex, isDisplay, false) ?? katexElement(katex, tex, isDisplay, true)
    if (!drawn) throw new Error("KaTeX's markup has an unknown root element")
    return drawn
  } catch (error) {
    return <span className="katex-error" title={String(error)} style={{ color: ERROR_COLOR }}>{tex}</span>
  }
}

function cachedFormula(katex: Katex, tex: string, isDisplay: boolean): ReactElement {
  const key = `${isDisplay}:${tex}`
  const drawn = drawnFormulas.get(key) ?? drawFormula(katex, tex, isDisplay)
  drawnFormulas.delete(key)
  drawnFormulas.set(key, drawn)
  if (drawnFormulas.size > MAX_CACHED_FORMULAS) drawnFormulas.delete(drawnFormulas.keys().next().value!)
  return drawn
}

function Formula({ children, display }: Record<string, unknown>) {
  const katex = useKatex()
  const tex = String(children ?? "")
  // Beside the cache: a text with more formulas than it holds must not draw them all on every parse
  return useMemo(() => katex ? cachedFormula(katex, tex, !!display) : <span>{formulaSource(tex, !!display)}</span>, [katex, tex, display])
}

export const FORMULA_COMPONENTS: Components = { [FORMULA_TAG]: Formula }
