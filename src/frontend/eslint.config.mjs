// Next's recommended React, hooks, a11y and TypeScript rules, plus folder boundaries: features own their domain, shared layers never reach into features or app,
// the data layer `lib/client` is reached only through `@/lib/client` and stays UI-free, and panels loaded on demand are never imported statically.
import { defineConfig, globalIgnores } from "eslint/config"
import nextVitals from "eslint-config-next/core-web-vitals"
import nextTypescript from "eslint-config-next/typescript"
import boundaries from "eslint-plugin-boundaries"

// A feature's public API: files at its root or at a sub-feature root, never inside concept folders.
const publicEntry = ["*", "*/*"]

const TAURI_MESSAGE = "Only lib/platform may reach Tauri."
const TAURI_IMPORTS = { group: ["@tauri-apps/*"], message: TAURI_MESSAGE }
const TAURI_GLOBALS = ["__TAURI__", "__TAURI_INTERNALS__"].map((name) => ({ name, message: TAURI_MESSAGE }))
const TAURI_PROPERTIES = TAURI_GLOBALS.map(({ name, message }) => ({ property: name, message }))

// A later block replaces a rule's options for the files both match, so every import restriction is built here, with Tauri's.
const restrictImports = (...patterns) => ({
  "@typescript-eslint/no-restricted-imports": ["error", { patterns: [TAURI_IMPORTS, ...patterns] }],
})

const CLIENT_INTERNALS = { group: ["@/lib/client/*", "**/client/*"], message: "Import the data layer through @/lib/client only." }
const LAYER_ONLY = "The data layer stays UI-free: platform needs come in through configureClient."

// Panels loaded through `next/dynamic`: one static import puts a panel back into the start page's bundle
const ON_DEMAND_PANELS = [
  "components/content/PdfViewer",
  "components/content/pdf/PdfPages",
  "features/conversation/composer/DrawingCanvas",
  "features/conversation/preview/NeovimAttachment",
  "features/editor/DocumentEditor",
  "features/editor/OCRPanel",
  "features/editor/RootFileView",
  "features/editor/architecture/ArchitectureWindow",
  "features/editor/canvas/CanvasDocumentEditor",
  "features/editor/canvas/CompanionCanvas",
  "features/editor/canvas/FileCanvasEditor",
  "features/editor/canvas/SharedCanvas",
  "features/editor/diff/DiffSurface",
  "features/editor/diff/DiffViewer",
  "features/editor/pdf/AnnotatedPdfViewer",
  "features/editor/pdf/PdfAssistant",
  "features/factory/AgentPage",
  "features/factory/ChangelogView",
  "features/factory/FactorySurface",
  "features/factory/panel/FactorySidebar",
  "features/factory/panel/planGraph/PlanGraph",
  "features/latex/LatexWorkbench",
  "features/latex/present/PresentationWindow",
  "features/memory/MemoryLibrary",
  "features/navigation/UsageDashboard",
  "features/notebook/NotebookEditor",
  "features/pi/factory/FactoryOverview",
  "features/pi/factory/ThreadAnalytics",
  "features/pi/factory/ThreadItemPage",
  "features/pi/findings/FindingPage",
  "features/pi/findings/FindingsOverview",
  "features/plugins/PluginTab",
  "features/projects/ProjectDashboard",
  "features/schedules/ScheduledTasks",
  "features/settings/ModelSettingsPanel",
  "features/settings/PromptEditor",
  "features/store/StoreWindow",
  "features/store/storeTabs",
  "features/workbench/FileChat",
  "features/workbench/MarkdownWorkbench",
  "features/workbench/NotebookWorkbench",
  "features/zettelkasten/Note",
  "features/zettelkasten/Zettelkasten",
]
const ON_DEMAND_IMPORTS = {
  regex: `/(${ON_DEMAND_PANELS.map((panel) => panel.split("/").at(-1)).join("|")})$`,
  caseSensitive: true,
  allowTypeImports: true,
  message: "Loaded on demand: use its Lazy* component or next/dynamic, a static import puts it into the start page's bundle.",
}

const crossFeature = (from, to) => ({
  from: { element: { type: "feature", captured: { feature: from } } },
  allow: { to: { element: { type: "feature", captured: { feature: to }, fileInternalPath: publicEntry } } },
})

// The factory's session panel is an element of its own inside `features/factory`: `features/pi` and `features/threads` may import it, not the rest.
const FACTORY_PANEL = { type: "factory-panel" }
const importsFactoryPanel = (from) => ({ from: { element: from }, allow: { to: { element: { ...FACTORY_PANEL, fileInternalPath: publicEntry } } } })

export default defineConfig([
  ...nextVitals,
  ...nextTypescript,
  // `lib/client/generated/` is written by `npm run openapi:generate`, never by hand.
  globalIgnores([".next/**", "out/**", "build/**", "public/**", "next-env.d.ts", "lib/factory-answers/**", "lib/client/generated/**"]),
  {
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    plugins: { boundaries },
    settings: {
      "import/resolver": { typescript: { alwaysTryTypes: true } },
      "boundaries/elements": [
        { type: "app", pattern: "app", partialMatch: false },
        { type: "factory-panel", pattern: "features/factory/panel", partialMatch: false },
        { type: "feature", pattern: "features/*", capture: ["feature"], partialMatch: false },
        { type: "shared", pattern: "{components,contexts,hooks,lib}", partialMatch: false },
        { type: "package", pattern: "packages/*", partialMatch: false },
      ],
    },
    rules: {
      "boundaries/dependencies": [2, {
        default: "disallow",
        message: "{{from.element.type}} {{from.element.captured.feature}} may not import {{to.element.path}}/{{to.element.fileInternalPath}}",
        policies: [
          { allow: { to: { module: { origin: ["external", "core"] } } } },
          { allow: { dependency: { relationship: { to: "internal" } } } },
          { from: { element: { type: ["app", "feature", "factory-panel", "shared"] } }, allow: { to: { element: { type: ["shared", "package"] } } } },
          { from: { element: { type: "app" } }, allow: { to: { element: { type: "feature", fileInternalPath: publicEntry } } } },
          crossFeature("conversation", "editor"),
          crossFeature("editor", "notebook"),
          crossFeature("factory", "editor"),
          importsFactoryPanel({ type: "app" }),
          importsFactoryPanel({ type: "feature", captured: { feature: "factory" } }),
          importsFactoryPanel({ type: "feature", captured: { feature: "pi" } }),
          importsFactoryPanel({ type: "feature", captured: { feature: "threads" } }),
          { from: { element: FACTORY_PANEL }, allow: { to: { element: { type: "feature", captured: { feature: "editor" }, fileInternalPath: publicEntry } } } },
          crossFeature("navigation", "conversation"),
          crossFeature("navigation", "factory"),
          crossFeature("latex", "workbench"),
          crossFeature("navigation", "pi"),
          crossFeature("navigation", "sign-in"),
          crossFeature("navigation", "threads"),
          crossFeature("settings", "sign-in"),
          crossFeature("workbench", "editor"),
          crossFeature("workbench", "notebook"),
          crossFeature("workbench", "pi"),
          crossFeature("workbench", "threads"),
          crossFeature("factory", "pi"),
          crossFeature("pi", "editor"),
          crossFeature("pi", "settings"),
          crossFeature("pi", "sign-in"),
          crossFeature("pi", "conversation"),
          crossFeature("pi", "threads"),
          crossFeature("pi", "zettelkasten"),
          crossFeature("chat", "conversation"),
          crossFeature("schedules", "threads"),
          crossFeature("settings", "store"),
          crossFeature("store", "sign-in"),
          // What the phone shares with `features/pi` lives in `features/threads`.
          crossFeature("mobile", "threads"),
          crossFeature("mobile", "factory"),
          crossFeature("mobile", "sign-in"),
          crossFeature("mobile", "editor"),
          crossFeature("mobile", "chat"),
          crossFeature("mobile", "settings"),
          crossFeature("mobile", "workbench"),
          crossFeature("zettelkasten", "editor"),
        ],
      }],
    },
  },
  {
    // The Jupyter libraries own the notebook protocol and model (`.docs/architecture.md`, "Jupyter notebooks").
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    ignores: ["features/notebook/**"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [{ group: ["@datalayer/*", "@jupyterlab/*", "@jupyter/*", "@lumino/*"], message: "Only features/notebook may import the Jupyter libraries." }] }],
    },
  },
  {
    files: ["packages/**/*.{ts,tsx}"],
    ignores: ["packages/**/__tests__/**"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [{ group: ["@/*"], message: "A package must not import the app it ships from." }] }],
    },
  },
  {
    // The desktop app and the browser share all code outside `lib/platform`.
    files: ["**/*.{ts,tsx,mjs}"],
    ignores: ["lib/platform/**"],
    rules: {
      ...restrictImports(),
      "no-restricted-properties": ["error", ...TAURI_PROPERTIES],
      "no-restricted-globals": ["error", ...TAURI_GLOBALS],
    },
  },
  {
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    ignores: ["lib/client/**", "lib/platform/**", "lib/domain/**"],
    rules: restrictImports(CLIENT_INTERNALS),
  },
  {
    // Tests and code that itself loads on demand may import a panel.
    files: ["{app,components,contexts,features,hooks}/**/*.{ts,tsx}"],
    ignores: ["**/__tests__/**", ...ON_DEMAND_PANELS.map((panel) => `${panel}.tsx`), "features/factory/TaskView.tsx"],
    rules: restrictImports(CLIENT_INTERNALS, ON_DEMAND_IMPORTS),
  },
  {
    // `lib/domain` names wire shapes after the generated schema.
    files: ["lib/domain/**/*.{ts,tsx}"],
    rules: restrictImports(
      { regex: "^(@/lib/|(\\.\\./)+)client(?!/generated/openapi$)", message: "lib/domain may import only the generated schema types of the data layer." },
      { group: ["@/lib/client/generated/openapi"], allowTypeImports: true, message: "lib/domain imports the generated schema with `import type` only." },
    ),
  },
  {
    // The data layer's tests may render hooks over it.
    files: ["lib/client/**/*.{ts,tsx}"],
    ignores: ["lib/client/**/__tests__/**"],
    rules: {
      ...restrictImports(
        { group: ["react", "react/*", "react-dom", "react-dom/*"], message: LAYER_ONLY },
        { regex: "^@/(?!lib/(domain/|store$|paths$))", message: `${LAYER_ONLY} Its own files import each other by relative path; of the app only lib/domain, lib/store and lib/paths.` },
      ),
      "no-restricted-globals": ["error",
        ...TAURI_GLOBALS,
        ...["window", "document", "localStorage", "sessionStorage", "navigator", "requestAnimationFrame", "cancelAnimationFrame"]
          .map((name) => ({ name, message: LAYER_ONLY })),
      ],
    },
  },
  {
    // Screen readers and the agents' browser tool find a button by its name only.
    // The rule passes a component or expression child, so it misses some icon buttons without `aria-label`.
    files: ["{app,components,contexts,features,hooks}/**/*.tsx"],
    ignores: ["**/__tests__/**"],
    rules: {
      "jsx-a11y/control-has-associated-label": ["error", {
        labelAttributes: ["aria-label", "title", "label"],
        ignoreElements: ["a", "audio", "canvas", "div", "embed", "input", "li", "option", "select", "span", "td", "textarea", "th", "tr", "video"],
        depth: 5,
      }],
    },
  },
  {
    // A raw read of the tab's context gets null in the app's chrome.
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    ignores: ["contexts/TabContext.tsx"],
    rules: {
      "no-restricted-syntax": ["error", { selector: "CallExpression[callee.name=/^(use|useContext)$/][arguments.0.name=/^(Chrome)?TabContext$/]", message: "Read the tab through useTabValue, useTab or useTabId." }],
    },
  },
])
