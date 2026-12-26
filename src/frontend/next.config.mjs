// Next.js config of the frontend: a build is a static export to `out/` (browser deployment and desktop app alike), `next dev`
// serves the same app with hot reload, under `NEXT_PUBLIC_BASE_PATH` in a factory preview.
// Turbopack bundles both, so a library fix goes into the one `turbopack` block.
// - deploy/addresses.json lies outside Turbopack's root, so this config hands the browser code the address it needs from it
// - `APP_RELEASE_BUILD=1` (.github/workflows/desktop.yml) skips the type check, which every change passed before it landed, and keeps
//   Turbopack's cache in `.next/cache` for the next build
// - `next dev` needs bun for the machine settings; a build does not read them, the hosted one has no bun
import { execFileSync } from "node:child_process";
import { cpSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants.js";
import addresses from "../../deploy/addresses.json" with { type: "json" };

const frontendDir = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);

// Files the browser loads by URL, copied from node_modules into public/ (git-ignored) whenever Next loads this config, so
// `next dev` serves them and the export copies them into `out/`: the factory preview starts Next directly, an npm
// pre-script would not run there.
// The PDF worker must have the version react-pdf uses, wherever npm put it: resolve it from there.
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

const isAppReleaseBuild = process.env.APP_RELEASE_BUILD === "1";
const localBackend = addresses.development.backend;

/** The pages other than localhost that may load dev assets: this machine's tailnet, through which Tailscale Serve reaches the dev stack. */
function tailnetDevOrigins() {
  const machineSettings = path.join(frontendDir, "../../scripts/machine-settings.sh");
  const tailnet = execFileSync(machineSettings, ["get", "tailnet"], { encoding: "utf8" }).trim();
  // `*` matches one label
  return tailnet ? [`*.${tailnet}`] : [];
}

const jupyterLoader = (name) => require.resolve(`./features/notebook/turbopack/${name}`);

/** @type {import('next').NextConfig} */
const nextConfig = {
  // A build writes static files to `out/`, served as they are by the browser deployment and the desktop app (no Node
  // server). Export mode refuses server features (rewrites, route handlers, cookies), in `next dev` as well.
  output: "export",
  // Automatic memoization at build time; a file opts out with the directive "use no memo".
  reactCompiler: true,
  // The React compiler inside Turbopack instead of in some 20 Node helper processes: a third of the memory and half the CPU
  // of a cold start. A page that fails with a ReferenceError on a class name: vercel/next.js#100376.
  experimental: { turbopackRustReactCompiler: true, turbopackFileSystemCacheForBuild: isAppReleaseBuild },
  typescript: { ignoreBuildErrors: isAppReleaseBuild },
  // A factory preview is served under a path of the preview gate (factory.yaml sets it), `appPath` reads the same variable.
  basePath: process.env.NEXT_PUBLIC_BASE_PATH || undefined,
  // Inlined into the browser code, for `lib/clientSetup.ts`.
  env: { LOCAL_BACKEND_API_BASE: `http://${localBackend.host}:${localBackend.port}/api` },
  // The notebook editor is client-only (`features/notebook`), these are the build seams `@datalayer/jupyter-react` needs
  // (see its `examples/next-js/next.config.mjs`, written for webpack).
  transpilePackages: ["@jupyterlab/settingregistry", "@jupyterlite/settings"],
  turbopack: {
    root: frontendDir,
    resolveAlias: {
      json5: "json5/lib/index.js",
      // The notebook draws Plotly output with the prebuilt Plotly the chat's plots use, one file. Its own dependency is an older
      // Plotly as some 1500 source modules, a second copy in the build.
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

// `next dev` renders the app in the browser only (`app/_components/AppEntry.dev.tsx`): the dev server then compiles the app
// once, for the browser, not a second time for a server render.
const devEntry = { "@/app/_components/AppEntry": "./app/_components/AppEntry.dev.tsx" };

const devExperimental = {
  ...nextConfig.experimental,
  // A restart from the on-disk cache takes seconds and a tenth of the CPU. A cache is valid only for the folder and the
  // NEXT_PUBLIC_* values it was made with. Trap: up to Next 16.3 a server killed while writing could leave a cache that
  // panics on hot updates ("Cell ... no longer exists"). Delete `.next/dev/cache` if that returns.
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
