// Next's recommended React, hooks, a11y and TypeScript rules, plus folder boundaries: features own their domain, shared layers never reach into features or app.
import { defineConfig, globalIgnores } from "eslint/config"
import nextVitals from "eslint-config-next/core-web-vitals"
import nextTypescript from "eslint-config-next/typescript"
import boundaries from "eslint-plugin-boundaries"

// A feature's public API: files at its root or at a sub-feature root, never inside concept folders.
const publicEntry = ["*", "*/*"]

// Package files any module may import: all but the learn embed protocol, which only `features/learn` may (`packages/chat-ui/src/learn-protocol.ts`).
const PACKAGE_FILES_BESIDES_PROTOCOL = "src/!(learn-protocol).*"

const crossFeature = (from, to) => ({
  from: { element: { type: "feature", captured: { feature: from } } },
  allow: { to: { element: { type: "feature", captured: { feature: to }, fileInternalPath: publicEntry } } },
})


export default defineConfig([
  ...nextVitals,
  ...nextTypescript,
  globalIgnores([".next/**", "out/**", "build/**", "public/**", "next-env.d.ts", "lib/factory-answers/**"]),
  {
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    plugins: { boundaries },
    settings: {
      "import/resolver": { typescript: { alwaysTryTypes: true } },
      "boundaries/elements": [
        { type: "app", pattern: "app", partialMatch: false },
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
          { from: { element: { type: ["app", "feature", "shared"] } }, allow: { to: { element: { type: "shared" } } } },
          // The learn embed protocol is the package file the shell keeps behind its learn adapter.
          { from: { element: { type: ["app", "feature", "shared"] } }, allow: { to: { element: { type: "package", fileInternalPath: PACKAGE_FILES_BESIDES_PROTOCOL } } } },
          { from: { element: { type: "app" } }, allow: { to: { element: { type: "feature", fileInternalPath: publicEntry } } } },
          { from: { element: { type: "feature", captured: { feature: "learn" } } }, allow: { to: { element: { type: "package", fileInternalPath: "src/learn-protocol.*" } } } },
          crossFeature("conversation", "navigation"),
          crossFeature("chat", "editor"),
          crossFeature("chat", "learn"),
          crossFeature("editor", "navigation"),
          crossFeature("editor", "notebook"),
          crossFeature("editor", "sharing"),
          crossFeature("factory", "navigation"),
          crossFeature("factory", "editor"),
          crossFeature("navigation", "factory"),
          crossFeature("navigation", "learn"),
          crossFeature("notebook", "navigation"),
          crossFeature("learn", "settings"),
          crossFeature("latex", "workbench"),
          crossFeature("navigation", "memory"),
          crossFeature("navigation", "pi"),
          crossFeature("workbench", "editor"),
          crossFeature("workbench", "navigation"),
          crossFeature("workbench", "notebook"),
          crossFeature("workbench", "pi"),
          crossFeature("factory", "pi"),
          crossFeature("pi", "chat"),
          crossFeature("pi", "editor"),
          crossFeature("pi", "settings"),
          crossFeature("pi", "conversation"),
          crossFeature("pi", "threads"),
          crossFeature("chat", "conversation"),
        ],
      }],
    },
  },
  {
    // JupyterLab and Datalayer's notebook libraries speak the Jupyter protocol and own the notebook model: `features/notebook/` is the one place that knows them (`.docs/architecture.md`, "Jupyter notebooks").
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    ignores: ["features/notebook/**"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [{ group: ["@datalayer/*", "@jupyterlab/*", "@jupyter/*", "@lumino/*"], message: "Only features/notebook may import the Jupyter libraries." }] }],
    },
  },
  {
    // packages/chat-ui ships to LearnHarness's overlay in part (`package.json` `exports`), nothing in it reaches this app's `@/` modules.
    files: ["packages/**/*.{ts,tsx}"],
    ignores: ["packages/**/__tests__/**"],
    rules: {
      "no-restricted-imports": ["error", { patterns: [{ group: ["@/*"], message: "A package must not import the app it ships from." }] }],
    },
  },
  {
    // Tauri stays behind the platform seam (contract desktop-app): the desktop app and the browser share every other line.
    // Rules no other block sets, so they add to the Jupyter and package import restrictions instead of replacing them.
    files: ["**/*.{ts,tsx,mjs}"],
    ignores: ["lib/platform/**"],
    rules: {
      "@typescript-eslint/no-restricted-imports": ["error", { patterns: [{ group: ["@tauri-apps/*"], message: "Only lib/platform may reach Tauri." }] }],
      "no-restricted-properties": ["error",
        { property: "__TAURI__", message: "Only lib/platform may reach Tauri." },
        { property: "__TAURI_INTERNALS__", message: "Only lib/platform may reach Tauri." },
      ],
      "no-restricted-globals": ["error",
        { name: "__TAURI__", message: "Only lib/platform may reach Tauri." },
        { name: "__TAURI_INTERNALS__", message: "Only lib/platform may reach Tauri." },
      ],
    },
  },
  {
    // A reader of the tab goes through `useTabValue`/`useTab`/`useTabId`: a raw read of the tab's context gets null in the app's chrome.
    files: ["{app,components,contexts,features,hooks,lib}/**/*.{ts,tsx}"],
    ignores: ["contexts/TabContext.tsx"],
    rules: {
      "no-restricted-syntax": ["error", { selector: "CallExpression[callee.name=/^(use|useContext)$/][arguments.0.name=/^(Chrome)?TabContext$/]", message: "Read the tab through useTabValue, useTab or useTabId." }],
    },
  },
])
