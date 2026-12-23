import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { analyseFiles, configPathsFor, type Definition, type FileAnalysis } from "../index.ts";

const NO_CONFIGS = new Map<string, string>();

function fixture(name: string): string {
  return readFileSync(new URL(`./fixtures/python/${name}`, import.meta.url), "utf8");
}

async function analyse(path: string, content: string, files: string[] = []): Promise<FileAnalysis> {
  const context = { files: new Set([path, ...files]), configs: NO_CONFIGS, storeDirectory: null };
  const analyses = await analyseFiles([{ path, content }], context);
  return analyses.get(path)!;
}

/** The edges: the distinct resolved paths, sorted. */
async function edgesOf(path: string, content: string, files: string[]): Promise<string[]> {
  const analysis = await analyse(path, content, files);
  return [...new Set(analysis.imports.flatMap((record) => record.resolved))].sort();
}

/** Per resolved file: the sorted names taken and whether a statement takes the module whole (importUses before). */
async function usesOf(path: string, content: string, files: string[]) {
  const analysis = await analyse(path, content, files);
  const usesByPath = new Map<string, { path: string; names: string[]; wholeModule: boolean }>();
  for (const record of analysis.imports) {
    for (const resolvedPath of record.resolved) {
      const use = usesByPath.get(resolvedPath) ?? { path: resolvedPath, names: [], wholeModule: false };
      use.names = [...new Set([...use.names, ...record.names.map(({ name }) => name)])].sort();
      use.wholeModule ||= record.wholeModule;
      usesByPath.set(resolvedPath, use);
    }
  }
  return [...usesByPath.values()].sort((a, b) => a.path.localeCompare(b.path));
}

/** A name's definition as exportDefinitionLookup answered it before: an absent name is unknown without a line. */
function definitionIn(analysis: FileAnalysis, name: string): Pick<Definition, "kind" | "signature" | "documentation"> & { line: number | null } {
  const definition = analysis.definitions.find((candidate) => candidate.name === name);
  if (definition === undefined) return { kind: "unknown", line: null, signature: "", documentation: "" };
  return { kind: definition.kind, line: definition.startLine, signature: definition.signature, documentation: definition.documentation };
}

describe("statement forms", () => {
  const files = ["pkg/__init__.py", "pkg/a.py", "pkg/b.py", "pkg/sub/__init__.py", "pkg/sub/c.py", "top.py"];
  const cases: [string, string, string[]][] = [
    ["import with a comma list and as", "import top as t, pkg.a", ["pkg/a.py", "top.py"]],
    ["import of a package", "import pkg.sub", ["pkg/sub/__init__.py"]],
    ["from-import of names", "from pkg.a import x, y", ["pkg/a.py"]],
    ["from-import of submodules", "from pkg import a, b as bee", ["pkg/a.py", "pkg/b.py"]],
    ["from-import of a name and a submodule", "from pkg import a, name", ["pkg/__init__.py", "pkg/a.py"]],
    ["parenthesised list over several lines", "from pkg import (\n    a,  # comment\n    b,\n)", ["pkg/a.py", "pkg/b.py"]],
    ["star", "from pkg.sub import *", ["pkg/sub/__init__.py"]],
    ["relative with one dot", "from .b import x", ["pkg/b.py"]],
    ["relative dot only", "from . import b, name", ["pkg/__init__.py", "pkg/b.py"]],
    ["relative with several dots", "from ..top import x", ["top.py"]],
    ["relative into a package", "from .sub.c import x", ["pkg/sub/c.py"]],
    ["unresolved", "import os\nfrom collections import abc", []],
  ];
  test.each(cases)("%s", async (_form, content, expected) => {
    expect(await edgesOf("pkg/a.py", content, files)).toEqual(expected.filter((path) => path !== "pkg/a.py"));
  });

  test("relative with several dots from a nested file", async () => {
    expect(await edgesOf("pkg/sub/c.py", "from .. import b\nfrom ...top import x", files)).toEqual(["pkg/b.py", "top.py"]);
  });

  test("no config file", () => {
    expect(configPathsFor("a.py", new Set(["a.py", "tsconfig.json"]))).toEqual([]);
  });
});

describe("bases", () => {
  test("the repository root wins over deeper bases", async () => {
    expect(await edgesOf("src/app/main.py", "import util", ["util.py", "src/util.py"])).toEqual(["util.py"]);
  });

  test("each directory down to the file's own is tried", async () => {
    expect(await edgesOf("src/app/main.py", "import helpers", ["src/helpers.py"])).toEqual(["src/helpers.py"]);
    expect(await edgesOf("src/app/main.py", "import sibling", ["src/app/sibling.py"])).toEqual(["src/app/sibling.py"]);
  });

  test("a src directory beside the file's directories is tried last, the nearest first", async () => {
    const files = ["src/util.py", "pkg/src/util.py"];
    expect(await edgesOf("tests/test_a.py", "import util", files)).toEqual(["src/util.py"]);
    expect(await edgesOf("pkg/tests/test_a.py", "import util", files)).toEqual(["pkg/src/util.py"]);
    expect(await edgesOf("tests/test_a.py", "import util", ["tests/util.py", ...files])).toEqual(["tests/util.py"]);
  });
});

describe("import uses", () => {
  const files = ["pkg/__init__.py", "pkg/a.py", "pkg/b.py", "pkg/sub/__init__.py", "top.py"];
  const cases: [string, string, { path: string; names: string[]; wholeModule: boolean }[]][] = [
    ["from-import of names", "from top import a, b as c", [{ path: "top.py", names: ["a", "b"], wholeModule: false }]],
    [
      "from-import of a submodule and a name",
      "from pkg import b, name",
      [
        { path: "pkg/__init__.py", names: ["name"], wholeModule: false },
        { path: "pkg/b.py", names: [], wholeModule: true },
      ],
    ],
    ["star", "from pkg.sub import *", [{ path: "pkg/sub/__init__.py", names: [], wholeModule: true }]],
    ["import", "import top as t", [{ path: "top.py", names: [], wholeModule: true }]],
    ["import of a dotted module", "import pkg.sub", [{ path: "pkg/sub/__init__.py", names: [], wholeModule: true }]],
  ];
  test.each(cases)("%s", async (_form, content, expected) => {
    expect(await usesOf("pkg/a.py", content, files)).toEqual(expected);
  });
});

describe("re-exports", () => {
  test("a from-import over several lines gives each name its own line", async () => {
    const analysis = await analyse("pkg/__init__.py", "from .x import (\n    a,\n    b as c,\n)\n", ["pkg/x.py"]);
    const handedOn = analysis.reExports.map(({ name, exportedName, line }) => `${name}->${exportedName}@${line}`);
    expect(handedOn).toEqual(["a->a@2", "b->c@3"]);
  });
});

describe("name uses", () => {
  test("a from-import counts its local name", async () => {
    const analysis = await analyse("app/main.py", "from pkg.x import run as go\ngo()\ngo()\n", ["pkg/x.py"]);
    expect(analysis.nameUses).toEqual([{ path: "pkg/x.py", name: "run", useCount: 2 }]);
  });

  test("a shadowing parameter, loop target or comprehension variable is not counted", async () => {
    const analysis = await analyse("app/main.py", fixture("shadowing.py"), ["pkg/x.py"]);
    expect(analysis.nameUses).toEqual([
      { path: "pkg/x.py", name: "run", useCount: 1 },
      { path: "pkg/x.py", name: "item", useCount: 1 },
    ]);
  });
});

describe("definitions", () => {
  const cases: [string, ReturnType<typeof definitionIn>, number | null][] = [
    ["helper", { kind: "re-export", line: 1, documentation: "", signature: "" }, 1],
    ["renamed", { kind: "re-export", line: 1, documentation: "", signature: "" }, 1],
    ["np", { kind: "re-export", line: 2, documentation: "", signature: "" }, 2],
    ["LIMIT", { kind: "constant", line: 4, documentation: "", signature: "LIMIT" }, 4],
    ["RATE", { kind: "constant", line: 5, documentation: "", signature: "RATE: float" }, 5],
    ["NAME", { kind: "constant", line: 6, documentation: "", signature: "NAME: str" }, 6],
    ["run", { kind: "function", line: 9, documentation: "Run it.\n\nMore.", signature: "def run(times: int) -> None" }, 14],
    [
      "fetch",
      { kind: "function", line: 17, documentation: "", signature: "async def fetch(\n    url: str,\n    retries: int = 3,\n) -> dict[str, int]" },
      21,
    ],
    ["Store", { kind: "class", line: 24, documentation: "Holds things.", signature: "class Store(Base)" }, 27],
    ["plain", { kind: "function", line: 30, documentation: "", signature: "def plain()" }, 30],
    ["value", { kind: "unknown", line: null, documentation: "", signature: "" }, null],
  ];
  test.each(cases)("%s", async (name, expected, endLine) => {
    const analysis = await analyse("pkg/a.py", fixture("definitions.py"));
    expect(definitionIn(analysis, name)).toEqual(expected);
    expect(analysis.definitions.find((definition) => definition.name === name)?.endLine ?? null).toBe(endLine);
  });

  test("no signature holds body or value text", async () => {
    const content = ["def run(a: int = 1) -> int:", "    return BODY", "LIMIT: int = BODY", "class Store:", "    value = BODY"].join("\n");
    const analysis = await analyse("pkg/a.py", content);
    const signatures = ["run", "LIMIT", "Store"].map((name) => definitionIn(analysis, name).signature);
    expect(signatures.every((signature) => signature !== "" && !signature.includes("BODY"))).toBe(true);
  });
});

describe("exported", () => {
  test("by underscore and by __all__; a word at column 0 inside a docstring is no definition", async () => {
    const analysis = await analyse("pkg/a.py", fixture("exported.py"));
    const exportedByName = analysis.definitions.map(({ name, exported }) => [name, exported]);
    expect(exportedByName).toEqual([
      ["__all__", false],
      ["_hidden", false],
      ["_listed", true],
      ["plain", true],
      ["_private", false],
    ]);
  });

  test("a name an import binds only when __all__ lists it", async () => {
    const content = '__all__ = ["listed"]\nfrom m import listed, unlisted\nimport os as system\n';
    const analysis = await analyse("pkg/a.py", content);
    const exportedByName = analysis.definitions.map(({ name, exported }) => [name, exported]);
    expect(exportedByName).toEqual([
      ["__all__", false],
      ["listed", true],
      ["unlisted", false],
      ["system", false],
    ]);
  });
});

describe("a file with a syntax error", () => {
  test("still gives what the tree holds", async () => {
    const analysis = await analyse("app/main.py", fixture("syntax_error.py"), ["pkg/x.py"]);
    expect(analysis.outcome).toBe("errors");
    expect(analysis.imports.map((record) => record.resolved)).toEqual([["pkg/x.py"]]);
    expect(analysis.definitions.map(({ name }) => name)).toContain("fine");
  });
});
