/**
 * Shiki's core, the theme and the table of grammars code blocks can use: the chunk `syntaxHighlighting` loads on the first highlight.
 *
 * - Import it only dynamically: it stays out of the page bundle
 * - Each grammar is a chunk of its own, loaded by its `load` when a code block needs it
 */
import type { LanguageRegistration } from "shiki/core"
export { createHighlighterCore, hastToHtml } from "shiki/core"
export { createJavaScriptRegexEngine } from "shiki/engine/javascript"
import { schemeTheme } from "./schemeTheme.ts"

export const themes = [schemeTheme]

export interface GrammarSource {
  /** The fence languages the grammar colours. The first is the name Shiki registers it under. */
  names: [string, ...string[]]
  load: () => Promise<{ default: LanguageRegistration[] }>
}

/**
 * Shiki ships no LikeC4 grammar: this is the VS Code extension's TextMate grammar,
 * vendored unchanged from likec4/likec4@v1.59.4 packages/vscode (MIT, (c) Denis Davydkov),
 * pinned to the LikeC4 version gigachad-bot's src/c4 parses with. The import attribute lets Node load it from the package.
 */
async function loadLikeC4() {
  const { default: grammar } = await import("./grammars/likec4.tmLanguage.json", { with: { type: "json" } })
  // SAFETY: a TextMate grammar as JSON, the shape Shiki registers; the JSON import types `patterns` too loosely for `LanguageRegistration`
  return { default: [grammar as unknown as LanguageRegistration] }
}

export const grammarSources: GrammarSource[] = [
  { names: ["javascript", "js", "cjs", "mjs"], load: () => import("shiki/langs/javascript.mjs") },
  { names: ["typescript", "ts", "cts", "mts"], load: () => import("shiki/langs/typescript.mjs") },
  { names: ["tsx"], load: () => import("shiki/langs/tsx.mjs") },
  { names: ["jsx"], load: () => import("shiki/langs/jsx.mjs") },
  { names: ["python", "py"], load: () => import("shiki/langs/python.mjs") },
  { names: ["shellscript", "bash", "sh", "shell", "zsh"], load: () => import("shiki/langs/shellscript.mjs") },
  { names: ["sql"], load: () => import("shiki/langs/sql.mjs") },
  { names: ["json"], load: () => import("shiki/langs/json.mjs") },
  { names: ["html"], load: () => import("shiki/langs/html.mjs") },
  { names: ["css"], load: () => import("shiki/langs/css.mjs") },
  { names: ["yaml", "yml"], load: () => import("shiki/langs/yaml.mjs") },
  { names: ["markdown", "md"], load: () => import("shiki/langs/markdown.mjs") },
  { names: ["java"], load: () => import("shiki/langs/java.mjs") },
  { names: ["c"], load: () => import("shiki/langs/c.mjs") },
  { names: ["cpp", "c++"], load: () => import("shiki/langs/cpp.mjs") },
  { names: ["cpp-macro"], load: () => import("shiki/langs/cpp-macro.mjs") },
  { names: ["glsl"], load: () => import("shiki/langs/glsl.mjs") },
  { names: ["go"], load: () => import("shiki/langs/go.mjs") },
  { names: ["rust", "rs"], load: () => import("shiki/langs/rust.mjs") },
  { names: ["ruby", "rb"], load: () => import("shiki/langs/ruby.mjs") },
  { names: ["haml"], load: () => import("shiki/langs/haml.mjs") },
  { names: ["lua"], load: () => import("shiki/langs/lua.mjs") },
  { names: ["graphql", "gql"], load: () => import("shiki/langs/graphql.mjs") },
  { names: ["php"], load: () => import("shiki/langs/php.mjs") },
  { names: ["swift"], load: () => import("shiki/langs/swift.mjs") },
  { names: ["kotlin", "kt", "kts"], load: () => import("shiki/langs/kotlin.mjs") },
  { names: ["r"], load: () => import("shiki/langs/r.mjs") },
  { names: ["latex"], load: () => import("shiki/langs/latex.mjs") },
  { names: ["tex"], load: () => import("shiki/langs/tex.mjs") },
  { names: ["xml"], load: () => import("shiki/langs/xml.mjs") },
  { names: ["docker", "dockerfile"], load: () => import("shiki/langs/docker.mjs") },
  { names: ["toml"], load: () => import("shiki/langs/toml.mjs") },
  { names: ["ini", "properties"], load: () => import("shiki/langs/ini.mjs") },
  { names: ["diff"], load: () => import("shiki/langs/diff.mjs") },
  { names: ["regexp", "regex"], load: () => import("shiki/langs/regexp.mjs") },
  { names: ["likec4", "c4"], load: loadLikeC4 },
]
