// The markdown editing every CodeMirror markdown field shares: a composer's draft (ComposerEditor.tsx) and an open block of a rendered text (components/content/markdown/BlockLayer.tsx).
// - List and pair editing (`markdownEditing`, `Prec.high`: a host's own keys go to `Prec.highest`), highlighting, live math, undo
// - Code fences highlight the languages of `CODE_LANGUAGES`, each package loaded on its first fence
import { defaultKeymap, history, historyKeymap } from "@codemirror/commands"
import { markdown, markdownLanguage } from "@codemirror/lang-markdown"
import { LanguageDescription, type LanguageSupport } from "@codemirror/language"
import type { Extension } from "@codemirror/state"
import { EditorView, keymap } from "@codemirror/view"
import { composerHighlighting } from "./composerHighlighting"
import { liveMath } from "./liveMath"
import { markdownEditing } from "./markdownEditing"

/** A code-fence language, matched by its name, an alias or a file extension, its package loaded on first use. */
function codeLanguage(name: string, alias: string[], extensions: string[], load: () => Promise<LanguageSupport>): LanguageDescription {
  return LanguageDescription.of({ name, alias, extensions, load })
}

const CODE_LANGUAGES: LanguageDescription[] = [
  codeLanguage("JavaScript", ["js", "javascript", "node"], ["js", "mjs", "cjs"], () => import("@codemirror/lang-javascript").then((module) => module.javascript())),
  codeLanguage("TypeScript", ["ts", "typescript"], ["ts", "mts", "cts"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ typescript: true }))),
  codeLanguage("JSX", ["jsx"], ["jsx"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ jsx: true }))),
  codeLanguage("TSX", ["tsx"], ["tsx"], () => import("@codemirror/lang-javascript").then((module) => module.javascript({ jsx: true, typescript: true }))),
  codeLanguage("Python", ["py", "python"], ["py", "pyi"], () => import("@codemirror/lang-python").then((module) => module.python())),
  codeLanguage("JSON", ["json"], ["json"], () => import("@codemirror/lang-json").then((module) => module.json())),
  codeLanguage("HTML", ["html", "htm"], ["html", "htm"], () => import("@codemirror/lang-html").then((module) => module.html())),
  codeLanguage("CSS", ["css"], ["css"], () => import("@codemirror/lang-css").then((module) => module.css())),
  codeLanguage("SQL", ["sql"], ["sql"], () => import("@codemirror/lang-sql").then((module) => module.sql())),
  codeLanguage("XML", ["xml", "svg"], ["xml", "svg"], () => import("@codemirror/lang-xml").then((module) => module.xml())),
  codeLanguage("Rust", ["rust", "rs"], ["rs"], () => import("@codemirror/lang-rust").then((module) => module.rust())),
  codeLanguage("Java", ["java"], ["java"], () => import("@codemirror/lang-java").then((module) => module.java())),
  codeLanguage("C++", ["c", "cpp", "c++", "h", "hpp"], ["c", "h", "cpp", "cc", "hpp"], () => import("@codemirror/lang-cpp").then((module) => module.cpp())),
  codeLanguage("PHP", ["php"], ["php"], () => import("@codemirror/lang-php").then((module) => module.php())),
]

export const MARKDOWN_DRAFT: Extension[] = [
  // Without its keymap: `markdownEditing()` owns the keys in lists
  markdown({ base: markdownLanguage, codeLanguages: CODE_LANGUAGES, addKeymap: false }),
  // Grammarly rewrites the editor's DOM behind CodeMirror's back
  EditorView.contentAttributes.of({ "data-gramm": "false", "data-gramm_editor": "false", "data-enable-grammarly": "false" }),
  history(),
  markdownEditing(),
  composerHighlighting(),
  liveMath(),
  keymap.of([...defaultKeymap, ...historyKeymap]),
  EditorView.lineWrapping,
]
