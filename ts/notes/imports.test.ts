import { describe, expect, test } from "bun:test";
import { aliasConfigPath, importedFiles, importUses, nameUses, reExports, type ImportUse } from "./imports.ts";

const NO_CONFIGS = new Map<string, string>();

function edgesOf(importingPath: string, content: string, files: string[], configs = NO_CONFIGS): string[] {
  return importedFiles(importingPath, content, new Set([importingPath, ...files]), configs);
}

function usesOf(importingPath: string, content: string, files: string[], configs = NO_CONFIGS): ImportUse[] {
  return importUses(importingPath, content, new Set([importingPath, ...files]), configs);
}

describe("TypeScript and JavaScript statement forms", () => {
  const cases: [string, string][] = [
    ["default", `import thing from "./b";`],
    ["named", `import { one, two } from './b';`],
    ["namespace", `import * as b from "./b";`],
    ["side effect", `import "./b";`],
    ["re-export", `export { one } from "./b";`],
    ["re-export all", `export * from "./b";`],
    ["dynamic import", `const b = await import( "./b" );`],
    ["require", `const b = require("./b");`],
    ["import type", `import type { B } from "./b";`],
    ["export type", `export type { B } from "./b";`],
    ["inline type", `import { type B, other } from "./b";`],
    ["several lines", `import {\n  one,\n  two,\n} from\n  "./b";`],
  ];
  test.each(cases)("%s gives its edge", (_form, content) => {
    expect(edgesOf("src/a.ts", content, ["src/b.ts"])).toEqual(["src/b.ts"]);
  });
});

describe("TypeScript and JavaScript resolution", () => {
  const cases: [string, string, string[], string[]][] = [
    ["the path itself", `import "./data.json";`, ["src/data.json"], ["src/data.json"]],
    ["added extension", `import "./b";`, ["src/b.tsx"], ["src/b.tsx"]],
    ["declaration file", `import "./b";`, ["src/b.d.ts"], ["src/b.d.ts"]],
    [".js to .ts", `import "./b.js";`, ["src/b.ts"], ["src/b.ts"]],
    [".mjs to .mts", `import "./b.mjs";`, ["src/b.mts"], ["src/b.mts"]],
    ["index file", `import "./lib";`, ["src/lib/index.ts"], ["src/lib/index.ts"]],
    ["parent directory", `import "../top";`, ["top.js"], ["top.js"]],
    ["first candidate wins", `import "./b";`, ["src/b.ts", "src/b.js", "src/b/index.ts"], ["src/b.ts"]],
    ["package", `import { x } from "react";`, ["react.ts", "src/react.ts"], []],
    ["unresolved", `import "./missing";`, ["src/b.ts"], []],
    ["outside the repository", `import "../../b";`, ["b.ts"], []],
  ];
  test.each(cases)("%s", (_case, content, files, expected) => {
    expect(edgesOf("src/a.ts", content, files)).toEqual(expected);
  });
});

describe("TypeScript aliases", () => {
  test("paths without baseUrl are relative to the config's directory", () => {
    const configs = new Map([["web/tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["src/*"] } } }`]]);
    const files = ["web/tsconfig.json", "web/src/lib/util.ts"];
    expect(edgesOf("web/src/a.ts", `import { u } from "@/lib/util";`, files, configs)).toEqual(["web/src/lib/util.ts"]);
  });

  test("paths with baseUrl, comments, trailing commas, an exact pattern and targets in order", () => {
    const config = `{
      // comment
      "compilerOptions": {
        "baseUrl": "./lib",
        "paths": { "shared": ["shared/main"], "~/*": ["missing/*", "*",], },
      },
    }`;
    const configs = new Map([["tsconfig.json", config]]);
    const files = ["tsconfig.json", "lib/shared/main.ts", "lib/util.ts"];
    const content = `import "shared";\nimport "~/util";`;
    expect(edgesOf("src/a.ts", content, files, configs)).toEqual(["lib/shared/main.ts", "lib/util.ts"]);
  });

  test("the nearest config wins, a tsconfig before a jsconfig of the same directory", () => {
    const files = ["tsconfig.json", "app/jsconfig.json", "app/tsconfig.json", "app/src/a.ts"];
    expect(aliasConfigPath("app/src/a.ts", new Set(files))).toBe("app/tsconfig.json");
    expect(aliasConfigPath("app/src/a.ts", new Set(["tsconfig.json", "app/jsconfig.json"]))).toBe("app/jsconfig.json");
    expect(aliasConfigPath("other/a.ts", new Set(files))).toBe("tsconfig.json");
    expect(aliasConfigPath("a.py", new Set(files))).toBeNull();

    const configs = new Map([
      ["tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["root/*"] } } }`],
      ["app/tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["near/*"] } } }`],
    ]);
    const treeFiles = ["tsconfig.json", "app/tsconfig.json", "root/x.ts", "app/near/x.ts"];
    expect(edgesOf("app/src/a.ts", `import "@/x";`, treeFiles, configs)).toEqual(["app/near/x.ts"]);
  });

  test("a config that does not parse gives no alias", () => {
    const configs = new Map([["tsconfig.json", `{ "compilerOptions": { "paths": `]]);
    expect(edgesOf("a.ts", `import "@/x";\nimport "./b";`, ["tsconfig.json", "x.ts", "b.ts"], configs)).toEqual(["b.ts"]);
  });

  test("a needed config that is not supplied is refused", () => {
    expect(() => edgesOf("a.ts", `import "./b";`, ["tsconfig.json", "b.ts"])).toThrow("tsconfig.json");
  });
});

describe("Python statement forms", () => {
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
  test.each(cases)("%s", (_form, content, expected) => {
    expect(edgesOf("pkg/a.py", content, files)).toEqual(expected.filter((path) => path !== "pkg/a.py"));
  });

  test("relative with several dots from a nested file", () => {
    expect(edgesOf("pkg/sub/c.py", "from .. import b\nfrom ...top import x", files)).toEqual(["pkg/b.py", "top.py"]);
  });
});

describe("Python bases", () => {
  test("the repository root wins over deeper bases", () => {
    const files = ["util.py", "src/util.py"];
    expect(edgesOf("src/app/main.py", "import util", files)).toEqual(["util.py"]);
  });

  test("each directory down to the file's own is tried", () => {
    expect(edgesOf("src/app/main.py", "import helpers", ["src/helpers.py"])).toEqual(["src/helpers.py"]);
    expect(edgesOf("src/app/main.py", "import sibling", ["src/app/sibling.py"])).toEqual(["src/app/sibling.py"]);
  });
});

describe("the result", () => {
  test("is sorted, holds each file once and never the importing file", () => {
    const content = `import "./z";\nimport "./b";\nexport * from "./b";\nimport "./a";\nimport "./z.js";`;
    expect(edgesOf("a.ts", content, ["b.ts", "z.ts"])).toEqual(["b.ts", "z.ts"]);
  });

  test("a file of another type has no edges", () => {
    expect(edgesOf("README.md", `import "./b";`, ["b.ts"])).toEqual([]);
  });
});

describe("TypeScript and JavaScript import uses", () => {
  const cases: [string, string, string[], boolean][] = [
    ["named", `import { one, two } from "./b";`, ["one", "two"], false],
    ["aliased names give the exported name", `import { one as uno, default as main } from "./b";`, ["default", "one"], false],
    ["default", `import thing from "./b";`, ["default"], false],
    ["default plus named", `import thing, { one } from "./b";`, ["default", "one"], false],
    ["import type", `import type { B } from "./b";`, ["B"], false],
    ["import type default", `import type B from "./b";`, ["default"], false],
    ["inline type", `import { type B, type C as D, other } from "./b";`, ["B", "C", "other"], false],
    ["re-export", `export { one, two as deux } from "./b";`, ["one", "two"], false],
    ["export type", `export type { B } from "./b";`, ["B"], false],
    ["several lines", `import {\n  one,\n  two as zwei,\n} from\n  "./b";`, ["one", "two"], false],
    ["namespace", `import * as b from "./b";`, [], true],
    ["default beside a namespace", `import thing, * as b from "./b";`, ["default"], true],
    ["re-export all", `export * from "./b";`, [], true],
    ["re-export all as a namespace", `export * as b from "./b";`, [], true],
    ["side effect", `import "./b";`, [], true],
    ["dynamic import", `const b = await import("./b");`, [], true],
    ["require", `const b = require("./b");`, [], true],
    ["destructured require", `const { one } = require("./b");`, [], true],
  ];
  test.each(cases)("%s", (_form, content, names, wholeModule) => {
    expect(usesOf("src/a.ts", content, ["src/b.ts"])).toEqual([{ path: "src/b.ts", names, wholeModule }]);
  });

  test("several statements reaching one file merge into one use with sorted names", () => {
    const content = `import { zeta } from "./b";\nimport { alpha, zeta as z } from "./b.js";\nimport "./b";\nimport { c } from "./c";`;
    expect(usesOf("src/a.ts", content, ["src/b.ts", "src/c.ts"])).toEqual([
      { path: "src/b.ts", names: ["alpha", "zeta"], wholeModule: true },
      { path: "src/c.ts", names: ["c"], wholeModule: false },
    ]);
  });
});

describe("Python import uses", () => {
  const files = ["pkg/__init__.py", "pkg/a.py", "pkg/b.py", "pkg/sub/__init__.py", "top.py"];
  const cases: [string, string, ImportUse[]][] = [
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
  test.each(cases)("%s", (_form, content, expected) => {
    expect(usesOf("pkg/a.py", content, files)).toEqual(expected);
  });
});

describe("import uses and edges", () => {
  test("a file of another type has no uses", () => {
    expect(usesOf("README.md", `import "./b";`, ["b.ts"])).toEqual([]);
  });

  test("the paths of the uses equal the edges, aliases included", () => {
    const configs = new Map([["tsconfig.json", `{ "compilerOptions": { "paths": { "@/*": ["lib/*"] } } }`]]);
    const files = ["tsconfig.json", "lib/util.ts", "src/b.ts", "src/c.ts", "src/a.ts"];
    const content = [
      `import { u } from "@/util";`,
      `export * from "./b";`,
      `import c, { d } from "./c";`,
      `const self = require("./a");`,
      `import { x } from "react";`,
    ].join("\n");
    const usePaths = usesOf("src/a.ts", content, files, configs).map((use) => use.path);
    expect(usePaths).toEqual(edgesOf("src/a.ts", content, files, configs));
    expect(usePaths).toEqual(["lib/util.ts", "src/b.ts", "src/c.ts"]);
  });
});

describe("re-exported names", () => {
  test("a statement handing on several names gives one per name, each on its own line or the statement's", () => {
    const content = ['export { a, b as c } from "./x";', "export {", "  d,", "  e as f,", '} from "./x";', ""].join("\n");
    const handedOn = reExports("src/index.ts", content, new Set(["src/index.ts", "src/x.ts"]), NO_CONFIGS);

    expect(handedOn.map(({ name, exportedName, line }) => `${name}->${exportedName}@${line}`)).toEqual(["a->a@1", "b->c@1", "d->d@3", "e->f@4"]);
  });

  test("a Python from-import over several lines gives each name its own line", () => {
    const content = "from .x import (\n    a,\n    b as c,\n)\n";
    const handedOn = reExports("pkg/__init__.py", content, new Set(["pkg/__init__.py", "pkg/x.py"]), NO_CONFIGS);

    expect(handedOn.map(({ name, exportedName, line }) => `${name}->${exportedName}@${line}`)).toEqual(["a->a@2", "b->c@3"]);
  });
});

describe("name uses", () => {
  const files = new Set(["src/a.ts", "src/b.ts", "src/c.ts"]);
  const useCountsOf = (content: string): string[] =>
    nameUses("src/a.ts", content, files, NO_CONFIGS).map(({ path, name, useCount }) => `${path} ${name} ×${useCount}`);

  test("each bound name counts its local name as a whole identifier, outside imports, comments, strings and member access", () => {
    const content = [
      'import { one, two as second } from "./b";',
      'import three from "./c";',
      "one(second); one();",
      "// one in a comment",
      'const text = "one";',
      "other.one(); oneMore(); three;",
      "",
    ].join("\n");

    expect(useCountsOf(content)).toEqual(["src/b.ts one ×2", "src/b.ts two ×1", "src/c.ts default ×1"]);
  });

  test("a namespace import binds no name", () => {
    expect(useCountsOf('import * as b from "./b";\nb.one();\n')).toEqual([]);
  });

  test("a Python from-import counts its local name", () => {
    const uses = nameUses("app/main.py", "from pkg.x import run as go\ngo()\ngo()\n", new Set(["app/main.py", "pkg/x.py"]), NO_CONFIGS);
    expect(uses).toEqual([{ path: "pkg/x.py", name: "run", useCount: 2 }]);
  });
});
