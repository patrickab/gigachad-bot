// Shiki theme of the code blocks: TextMate scopes on the color scheme's syntax roles (`--nb-syn-*`), the ones Neovim and the notebook use.
// The colors are CSS variables (`scheme.css`, live from `/api/theme.css`), so this one theme serves dark and light.
import type { ThemeRegistration } from "shiki/core"

export const SCHEME_THEME = "scheme"

const SCOPES_BY_ROLE: Record<string, string[]> = {
  punctuation: ["punctuation", "meta.brace", "constant.character.format.placeholder", "keyword.operator.type.annotation", "keyword.operator.optional"],
  keyword: ["keyword", "storage", "support.type.python", "support.type.primitive", "punctuation.separator.annotation.result", "punctuation.separator.statement.and", "punctuation.separator.statement.or", "keyword.operator", "entity.name.tag", "markup.heading", "entity.name.section", "punctuation.definition.heading"],
  boolean: ["constant.language.boolean", "constant.character.escape", "constant.language.true", "constant.language.false"],
  constant: ["constant", "variable.language", "variable.parameter.function.language.special.self", "support.constant", "markup.underline.link"],
  function: ["entity.name.function", "support.function", "meta.function-call.generic", "variable.function", "entity.name.command"],
  type: ["entity.name.type", "new.expr entity.name.function", "entity.name.class", "support.type", "support.class", "entity.other.inherited-class", "storage.type.primitive", "support.type.property-name", "markup.inline.raw"],
  string: ["string", "punctuation.definition.string", "storage.type.string", "punctuation.definition.decorator", "entity.name.function.decorator", "meta.function.decorator"],
  attribute: ["entity.other.attribute-name", "variable.parameter.function.keyword"],
  quote: ["markup.quote"],
  comment: ["comment", "punctuation.definition.comment"],
}

export const schemeTheme: ThemeRegistration = {
  name: SCHEME_THEME,
  type: "dark",
  colors: { "editor.foreground": "var(--ink)", "editor.background": "var(--surface)" },
  settings: [
    { settings: { foreground: "var(--ink)", background: "var(--surface)" } },
    ...Object.entries(SCOPES_BY_ROLE).map(([role, scope]) => ({ scope, settings: { foreground: `var(--nb-syn-${role}, var(--ink))` } })),
    // Plain inside a string or a command line: interpolated names, arguments and flags
    { scope: ["string variable.other", "string.unquoted.argument", "constant.other.option"], settings: { foreground: "var(--ink)" } },
    // A diff keeps its meaning in the shell's own diff colors
    { scope: ["markup.inserted", "punctuation.definition.inserted"], settings: { foreground: "var(--diff-added, var(--ink))" } },
    { scope: ["markup.deleted", "punctuation.definition.deleted"], settings: { foreground: "var(--diff-removed, var(--ink))" } },
  ],
}
