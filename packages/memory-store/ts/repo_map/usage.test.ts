/** Tests of readFileUsages on temporary repositories. */
import { afterEach, describe, expect, test } from "bun:test";
import { cleanUpTestWorld, commitAll, createRepository, createTemporaryDirectory, writeRepositoryFile } from "./module-map/test-support.ts";
import { readFileUsages, type FileUsage } from "./usage.ts";

afterEach(cleanUpTestWorld);

const FILES: Record<string, string> = {
  "package.json": '{ "name": "shop", "exports": { ".": "./src/index.ts" } }\n',
  "src/price.ts": "export const net = 1;\nexport const gross = 2;\nexport const unused = 3;\nexport type Money = number;\n",
  "src/index.ts": 'export { net } from "./price.ts";\nexport * from "./price.ts";\n',
  "src/cart.ts": 'import { net } from "./price.ts";\nvoid net;\n',
  "src/checkout.ts": 'import { net } from "shop";\nvoid net;\n',
  "src/all.ts": 'import * as price from "./price.ts";\nvoid price;\n',
  "src/lazy.ts": 'export const load = () => import("./price.ts");\n',
  "src/effect.ts": 'import "./price.ts";\n',
  "src/price.test.ts": 'import { gross, net } from "./price.ts";\nvoid [gross, net];\n',
  "src/index.test.ts": 'import { gross } from "./index.ts";\nvoid gross;\n',
  "src/cart.test.ts": 'import "./cart.ts";\n',
  "src/types.test.ts": 'import type { Money } from "./price.ts";\nconst money: Money = 1;\n',
  "src/tests/helper.ts": "export const helper = 1;\n",
  "src/helped.test.ts": 'import { helper } from "./tests/helper.ts";\nvoid helper;\n',
  ".repomapignore": "src/generated.ts\n",
  "src/generated.ts": 'import "./price.ts";\n',
};

function createShopRepository(): { root: string; commit: string } {
  const root = createRepository();
  for (const [path, content] of Object.entries(FILES)) writeRepositoryFile(root, path, content);
  return { root, commit: commitAll(root, "initial") };
}

async function usageOf(root: string, path: string, commit?: string): Promise<FileUsage> {
  const usages = await readFileUsages(root, [path], { root: createTemporaryDirectory(), commit });
  return usages.get(path)!;
}

function usersByName(usage: FileUsage): Record<string, { usedBy: string[]; handedOnBy: string[] }> {
  return Object.fromEntries(usage.exports.map(({ row, usedBy, handedOnBy }) => [row.name, { usedBy, handedOnBy }]));
}

describe("readFileUsages", () => {
  test("names the users of each export, through re-exports and the package name", async () => {
    const usage = await usageOf(createShopRepository().root, "src/price.ts");

    expect(usersByName(usage)).toEqual({
      net: { usedBy: ["src/cart.ts", "src/checkout.ts", "src/price.test.ts"], handedOnBy: ["src/index.ts"] },
      gross: { usedBy: ["src/index.test.ts", "src/price.test.ts"], handedOnBy: ["src/index.ts"] },
      Money: { usedBy: ["src/types.test.ts"], handedOnBy: ["src/index.ts"] },
      unused: { usedBy: [], handedOnBy: ["src/index.ts"] },
    });
    expect(usage.exports.map(({ row }) => row.name)).toEqual(["net", "gross", "Money", "unused"]);
  });

  test("lists imports that name nothing apart, without the plain star re-export", async () => {
    const usage = await usageOf(createShopRepository().root, "src/price.ts");

    expect(usage.wholeFileImportedBy).toEqual(["src/all.ts", "src/effect.ts", "src/lazy.ts"]);
    expect(usage.importedBy).toEqual([
      "src/all.ts",
      "src/cart.ts",
      "src/effect.ts",
      "src/index.ts",
      "src/lazy.ts",
      "src/price.test.ts",
      "src/types.test.ts",
    ]);
  });

  test("tells a test of the file from one that loads it through other files", async () => {
    const usage = await usageOf(createShopRepository().root, "src/price.ts");

    // A type-only import loads nothing; cart.test.ts reaches the file through cart.ts
    expect(usage.tests).toEqual(["src/index.test.ts", "src/price.test.ts"]);
    expect(usage.indirectTestCount).toBe(1);
  });

  test("answers for a test helper and leaves out a path that is no file", async () => {
    const { root } = createShopRepository();

    const usages = await readFileUsages(root, ["src/tests/helper.ts", "src/none.ts"], { root: createTemporaryDirectory() });

    expect([...usages.keys()]).toEqual(["src/tests/helper.ts"]);
    expect(usages.get("src/tests/helper.ts")!.tests).toEqual(["src/helped.test.ts"]);
  });

  test("answers for the files of a commit, whatever changed since", async () => {
    const { root, commit } = createShopRepository();
    const before = await usageOf(root, "src/price.ts");
    writeRepositoryFile(root, "package.json", '{ "name": "other" }\n');
    writeRepositoryFile(root, "src/price.ts", "export const changed = 1;\n");
    writeRepositoryFile(root, "src/cart.ts", "");
    commitAll(root, "changed");

    expect(await usageOf(root, "src/price.ts", commit)).toEqual(before);
  });

  test("counts a Python import as handing on only where the file lists or does not use the name", async () => {
    const root = createRepository();
    writeRepositoryFile(root, "shop/price.py", "net = 1\n");
    writeRepositoryFile(root, "shop/__init__.py", "from shop.price import net\n");
    writeRepositoryFile(root, "cart.py", "from shop import net\nprint(net)\n");
    commitAll(root, "initial");

    const usage = await usageOf(root, "shop/price.py");

    expect(usersByName(usage)).toEqual({ net: { usedBy: ["cart.py"], handedOnBy: ["shop/__init__.py"] } });
  });
});
