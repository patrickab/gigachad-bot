// Next.js config of the frontend: a build is a static export to `out/` for the browser deployment and the desktop app,
// `next dev` serves the same app with hot reload.
import { execFileSync } from "node:child_process";
import { cpSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";
import addresses from "../../deploy/addresses.json" with { type: "json" };

const frontendDir = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

// Files the browser loads by URL, copied into public/ (git-ignored) as the config loads: the factory preview starts Next
// directly, where an npm pre-script would not run.
// The PDF worker must have the version react-pdf uses, wherever npm put it.
const nodeModules = path.join(frontendDir, "node_modules");
const requireFromReactPdf = createRequire(path.join(nodeModules, "react-pdf/package.json"));
const pdfjsDir = path.dirname(requireFromReactPdf.resolve("pdfjs-dist/package.json"));
const PUBLIC_RUNTIME_FILES = {
  "pdf.worker.min.mjs": path.join(pdfjsDir, "build/pdf.worker.min.mjs"),
  // pdf.js decodes JPEG 2000 and JBIG2 images (scans) with these; without them such images stay blank
  "pdfjs-wasm": path.join(pdfjsDir, "wasm"),
  "libavoid.wasm": path.join(nodeModules, "libavoid-js/dist/libavoid.wasm"),
};
for (const [name, source] of Object.entries(PUBLIC_RUNTIME_FILES)) {
  cpSync(source, path.join(frontendDir, "public", name), { recursive: true });
}

// Set by .github/workflows/desktop.yml: caches the build.
const isAppReleaseBuild = process.env.APP_RELEASE_BUILD === "1";
const localBackend = addresses.development.backend;

// This machine's tailnet, through which Tailscale Serve reaches the dev stack. Needs bun, which the hosted build lacks.
function tailnetDevOrigins() {
  const machineSettings = path.join(frontendDir, "../../scripts/machine-settings.sh");
  const tailnet = execFileSync(machineSettings, ["get", "tailnet"], { encoding: "utf8" }).trim();
  // `*` matches one label
  return tailnet ? [`*.${tailnet}`] : [];
}

const jupyterLoader = (name) => require.resolve(`./features/notebook/turbopack/${name}`);

/** @type {import('next').NextConfig} */
const nextConfig = {
  // No Node server: Next refuses rewrites, route handlers and cookies, in `next dev` as well.
  output: "export",
  // Automatic memoization at build time; a file opts out with the directive "use no memo".
  reactCompiler: true,
  // Compiles inside Turbopack, not in Node helper processes. A page failing with a ReferenceError on a class name: vercel/next.js#100376.
  experimental: { turbopackRustReactCompiler: true, turbopackFileSystemCacheForBuild: isAppReleaseBuild },
  // The gates' `types` step is the only type check: Next would repeat it with TypeScript 5.9, which refuses code 7 accepts.
  typescript: { ignoreBuildErrors: true },
  // A factory preview is served under a path of the preview gate (factory.yaml sets it), `appPath` reads the same variable.
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  // Inlined, because deploy/addresses.json lies outside Turbopack's root.
  env: { LOCAL_BACKEND_API_BASE: `http://${localBackend.host}:${localBackend.port}/api` },
  // The notebook editor is client-only (`features/notebook`), these are the build seams `@datalayer/jupyter-react` needs
  // (see its `examples/next-js/next.config.mjs`, written for webpack).
  transpilePackages: ["@jupyterlab/settingregistry", "@jupyterlite/settings"],
  // Turbopack bundles builds and `next dev` alike, so a library fix goes into this block.
  turbopack: {
    root: frontendDir,
    resolveAlias: {
      json5: "json5/lib/index.js",
      // Else the notebook bundles its own older Plotly from source, a second copy beside the one of the chat's plots.
      "plotly.js": "plotly.js-dist-min",
      // Stylesheets of the Jupyter packages name files in node_modules with webpack's `~`.
      "~*": "*",
    },
    rules: {
      // Each loader is for Jupyter packages only.
      "*.css": [
        // JupyterLab's toast and splash styles: an embedded notebook does not use them.
        { condition: { path: /@jupyterlab\/apputils-extension\/style\/base\.css$/ }, loaders: [jupyterLoader("emptyStylesheetLoader.cjs")], type: "css" },
        { condition: { all: ["foreign", { query: "?raw" }] }, loaders: [jupyterLoader("stylesheetLoader.cjs")], as: "*.js" },
      ],
      "*.svg": { condition: { path: /node_modules\/@(jupyterlab|jupyter|jupyter-widgets|lumino|datalayer)\// }, loaders: [jupyterLoader("svgMarkupLoader.cjs")], as: "*.js" },
    },
  },
};

// `next dev` renders in the browser only, so that it does not compile the app a second time for a server render.
const devEntry = { "@/app/_components/AppEntry": "./app/_components/AppEntry.dev.tsx" };

const devExperimental = {
  ...nextConfig.experimental,
  // A cache is valid only for the folder and NEXT_PUBLIC_* values it was made with. If hot updates panic with "Cell ... no
  // longer exists" (seen up to Next 16.3 after a server was killed while writing), delete `.next/dev/cache`.
  turbopackFileSystemCacheForDev: true,
  // Otherwise `next dev` writes into AGENTS.md that coding agents follow the upgrade reminders Next prints.
  agentUpgrade: false,
};

export default function config(phase) {
  if (phase !== PHASE_DEVELOPMENT_SERVER) return nextConfig;
  return {
    ...nextConfig,
    allowedDevOrigins: tailnetDevOrigins(),
    experimental: devExperimental,
    turbopack: { ...nextConfig.turbopack, resolveAlias: { ...nextConfig.turbopack.resolveAlias, ...devEntry } },
  };
}
