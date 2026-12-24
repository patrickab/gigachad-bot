/**
 * Loads Pi's library at the first call of one of its functions: a preload of every test run and of every bun process a
 * test starts (`src/test-preload.ts` sets both).
 * - Loading the library takes 0.4 s of CPU time, more than all else a runner does in a test, and a runner calls none of it
 * - The functions are the library's own, so a call behaves as without this file
 * - Only `LIBRARY_FUNCTIONS` can be imported as values: list a function here before the code under test imports it
 * - Keep the file's name: `factory/gates.sh` runs every test after a change to a `test-preload.ts`, which no test imports
 */
import { fileURLToPath } from "node:url";
import { plugin } from "bun";

const LIBRARY = "@earendil-works/pi-coding-agent";
const LIBRARY_FUNCTIONS = ["calculateContextTokens", "convertToLlm", "getMarkdownTheme"] as const;

type LibraryFunction = (...inputs: unknown[]) => unknown;

// Resolved before the plugin takes the name over: `require` of the path gets the library itself.
const libraryPath = fileURLToPath(import.meta.resolve(LIBRARY));

function atFirstCall(name: string): LibraryFunction {
  return (...inputs) => (require(libraryPath) as Record<string, LibraryFunction>)[name](...inputs);
}

plugin({
  name: "Pi's library at the first call",
  setup(build) {
    const exports = Object.fromEntries(LIBRARY_FUNCTIONS.map((name) => [name, atFirstCall(name)]));
    build.module(LIBRARY, () => ({ loader: "object", exports }));
  },
});
