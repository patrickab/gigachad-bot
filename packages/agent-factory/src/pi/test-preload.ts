/**
 * Loads libraries at the first call of one of their functions: a preload of every test run and of every bun process a
 * test starts (`src/test-preload.ts` sets both).
 * - Pi's library takes 0.4 s of CPU time to load, the others a third of what is left of a runner's start: few runners
 *   call one
 * - The functions and classes are the libraries' own, so a call behaves as without this file
 * - Pi's library is replaced for every importer: only `PI_FUNCTIONS` can be imported as values, list a function here
 *   before the code under test imports it
 * - The other libraries are replaced only in the files of `LAZY_IMPORTS`, by rewriting the import: libraries that
 *   import each other get the real ones. A file missing there loads the real library
 * - Keep the file's name: `factory/gates.sh` runs every test after a change to a `test-preload.ts`, which no test imports
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { plugin } from "bun";
import type { AjvJsonSchemaValidator } from "@modelcontextprotocol/sdk/validation/ajv";

const PI_LIBRARY = "@earendil-works/pi-coding-agent";
const PI_FUNCTIONS = ["calculateContextTokens", "convertToLlm", "getMarkdownTheme"];
const VALIDATOR_LIBRARY = "@modelcontextprotocol/sdk/validation/ajv";

/** The libraries that only our own files get lazily: what those import, and the files. */
const LAZY_IMPORTS = [
  {
    library: "@earendil-works/pi-tui",
    names: ["Markdown", "Text", "matchesKey", "truncateToWidth", "visibleWidth", "wrapTextWithAnsi"],
    files: /\/agent-factory\/src\/pi\/(?:cards-tui|supervisor-session|task-detail-tui)\.ts$/,
  },
];
const VALIDATOR_FILE = /\/harness-bridge\/src\/pi\/structuredOutput\.ts$/;

type LibraryFunction = (...inputs: unknown[]) => unknown;
type Library = Record<string, LibraryFunction>;

/** The exports `names` of `library`, which loads at the first use of one: a call, a construction or a property. */
function atFirstCall(library: string, names: readonly string[]): Library {
  // Resolved before a plugin takes the name over: `require` of the path gets the library itself.
  const path = fileURLToPath(import.meta.resolve(library));
  const lazyExport = (name: string): LibraryFunction => {
    const real = () => (require(path) as Library)[name];
    return new Proxy(function () {} as LibraryFunction, {
      apply: (_target, thisValue, inputs) => Reflect.apply(real(), thisValue, inputs),
      construct: (_target, inputs, newTarget) => Reflect.construct(real(), inputs, newTarget) as object,
      get: (_target, property) => Reflect.get(real(), property) as unknown,
    });
  };
  return Object.fromEntries(names.map((name) => [name, lazyExport(name)]));
}

type Validator = AjvJsonSchemaValidator;
const validatorExports = atFirstCall(VALIDATOR_LIBRARY, ["AjvJsonSchemaValidator"]) as unknown as { AjvJsonSchemaValidator: new () => Validator };

/** harness-bridge constructs its validator while it loads: the library waits for the first schema instead. */
class ValidatorAtFirstSchema {
  private validator: Validator | undefined;

  getValidator<Value>(schema: Parameters<Validator["getValidator"]>[0]) {
    this.validator ??= new validatorExports.AjvJsonSchemaValidator();
    return this.validator.getValidator<Value>(schema);
  }
}

plugin({
  name: "libraries at the first call",
  setup(build) {
    const replaceImport = (library: string, files: RegExp, exports: Record<string, unknown>) => {
      const lazyLibrary = `at-first-call/${library}`;
      build.module(lazyLibrary, () => ({ loader: "object", exports }));
      build.onLoad({ filter: files }, ({ path }) => ({
        loader: "ts",
        contents: readFileSync(path, "utf8").replaceAll(`from "${library}"`, `from "${lazyLibrary}"`),
      }));
    };
    const piExports = atFirstCall(PI_LIBRARY, PI_FUNCTIONS);
    build.module(PI_LIBRARY, () => ({ loader: "object", exports: piExports }));
    for (const { library, names, files } of LAZY_IMPORTS) replaceImport(library, files, atFirstCall(library, names));
    replaceImport(VALIDATOR_LIBRARY, VALIDATOR_FILE, { AjvJsonSchemaValidator: ValidatorAtFirstSchema });
  },
});
