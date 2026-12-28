// @vitest-environment node
import { readFileSync } from "node:fs"
import { describe, expect, it } from "vitest"

type Theme = "dark" | "light"
type Variables = Record<string, string>

const palette = readFileSync("packages/chat-ui/src/palette.css", "utf8")
const explorerStyles = readFileSync("../../packages/memory-store/ts/repo_map/visualize/styles.css", "utf8")

/** The variables that the first rule of `selector` declares. */
function variablesOf(css: string, selector: string): Variables {
  const withoutComments = css.replace(/\/\*[\s\S]*?\*\//g, "")
  const start = withoutComments.indexOf(`${selector} {`)
  if (start === -1) throw new Error(`No rule for ${selector}`)
  const rule = withoutComments.slice(start, withoutComments.indexOf("}", start))
  return Object.fromEntries([...rule.matchAll(/(--[\w-]+):\s*([^;]+);/g)].map(([, name, value]) => [name, value]))
}

function calculate(expression: string): string {
  const result: number = new Function(`return ${expression.replaceAll("%", "")}`)()
  return `${Number(result.toFixed(4))}%`
}

/** The value of `name` with its variables and percentage sums worked out and its numbers and spaces written one way. */
function valueOf(variables: Variables, name: string): string {
  const declared = variables[name]
  if (declared === undefined) throw new Error(`${name} is not declared`)
  return declared
    .replace(/var\((--[\w-]+)\)/g, (_, inner: string) => valueOf(variables, inner))
    .replace(/calc(\([-+*/().%\d\s]+\))(?= )/g, (_, expression: string) => calculate(expression))
    .replace(/\d+(\.\d+)?/g, (digits) => String(Number(digits)))
    .replace(/\s+/g, " ")
}

/** Lightness, chroma and hue of the first color in `value`. */
const firstColor = (value: string) => value.match(/\d+(\.\d+)?/g)?.slice(0, 3)

const paletteVariables = variablesOf(palette, ":root")
const explorerDark = variablesOf(explorerStyles, ":root")
const explorerVariables: Record<Theme, Variables> = {
  dark: explorerDark,
  light: { ...explorerDark, ...variablesOf(explorerStyles, '[data-theme="light"]') },
}

/** The explorer's variables with the palette's role each one copies. */
const COPIED_ROLES = {
  "--ink": "ink",
  "--ink-muted": "ink-muted",
  "--ink-subtle": "ink-subtle",
  "--ink-faint": "ink-faint",
  "--paper": "paper",
  "--surface": "surface",
  "--surface-elevated": "surface-elevated",
  "--shadow-color": "shadow-color",
  "--inner-highlight": "inner-highlight",
  "--parse-error-text": "danger",
}
/** The explorer's light theme has edges and shadows of its own strength. */
const COPIED_IN_DARK_ONLY = { "--edge": "divider", "--edge-strong": "divider-strong", "--shadow": "shadow-md" }

/** The explorer's variables that spell out a color of its own, some with an opacity or in a mix. */
const REPEATED_COLORS = {
  "--graph-bg": "--paper",
  "--node-label": "--ink-muted",
  "--cluster-fill": "--ink",
  "--imports-edge": "--ink-muted",
  "--selected-ring": "--ink",
  "--parse-error-bg": "--parse-error-text",
}

describe.each<Theme>(["dark", "light"])("map explorer colors, %s", (theme) => {
  const explorer = explorerVariables[theme]
  const copiedRoles = theme === "dark" ? { ...COPIED_ROLES, ...COPIED_IN_DARK_ONLY } : COPIED_ROLES

  it.each(Object.entries(copiedRoles))("%s has the value of the palette's %s", (variable, role) => {
    expect(valueOf(explorer, variable)).toBe(valueOf(paletteVariables, `--gc-${theme}-${role}`))
  })

  it.each(Object.entries(REPEATED_COLORS))("%s repeats %s", (variable, repeated) => {
    expect(firstColor(valueOf(explorer, variable))).toEqual(firstColor(valueOf(explorer, repeated)))
  })
})
