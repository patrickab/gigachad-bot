import { describe, expect, test } from "bun:test";
import { aliasConfigPath, importedFiles } from "./imports.ts";

const NO_CONFIGS = new Map<string, string>();

function edgesOf(importingPath: string, content: string, files: string[], configs = NO_CONFIGS): string[] {
  return importedFiles(importingPath, content, new Set([importingPath, ...files]), configs);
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
