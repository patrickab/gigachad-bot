/**
 * Tests of split.ts on trees built here: band, part rules, sweep, merge, determinism, no file lost.
 *
 * - Expected groups are worked out by hand from the contract's steps with a target of 100 tokens
 */
import { describe, expect, test } from "bun:test";
import { splitIntoGroups } from "./split.ts";
import type { Group, SizedFile } from "./types.ts";

/** Band for this target: 50 to 150 tokens. */
const TARGET_TOKENS = 100;

function sizedFiles(tokensByPath: Record<string, number>): SizedFile[] {
  return Object.entries(tokensByPath).map(([path, tokens]) => ({ path, tokens }));
}

function summary(groups: readonly Group[]): { index: number; parts: string[]; paths: string[]; tokens: number }[] {
  return groups.map((group) => ({
    index: group.index,
    parts: group.parts,
    paths: group.files.map((file) => file.path),
    tokens: group.tokens,
  }));
}

const NESTED_TREE = sizedFiles({
  "src/y/1.ts": 90,
  "README.md": 10,
  "src/x/1.ts": 90,
  "src/a.ts": 20,
  "docs/d.md": 60,
});

/** Deterministic pseudo-random tree of a few hundred files. */
function generatedTree(): SizedFile[] {
  let seed = 7;
  const nextRandom = (limit: number): number => {
    seed = (seed * 1_103_515_245 + 12_345) % 2_147_483_648;
    return seed % limit;
  };
  const files: SizedFile[] = [];
  for (let fileNumber = 0; fileNumber < 300; fileNumber++) {
    const depth = nextRandom(4);
    const directories = Array.from({ length: depth }, () => `d${nextRandom(3)}`);
    files.push({ path: [...directories, `f${fileNumber}.ts`].join("/"), tokens: 1 + nextRandom(40) });
  }
  return files;
}

describe("splitIntoGroups", () => {
  test("no files give no group", () => {
    expect(splitIntoGroups([], TARGET_TOKENS)).toEqual([]);
  });

  test("a total not above one and a half times the target is one group", () => {
    const files = sizedFiles({ "lib/b.ts": 60, "a.ts": 40, "lib/deep/c.ts": 50 });

    expect(summary(splitIntoGroups(files, TARGET_TOKENS))).toEqual([
      { index: 1, parts: ["./"], paths: ["a.ts", "lib/b.ts", "lib/deep/c.ts"], tokens: 150 },
    ]);
  });

  test("a directory above the band splits into its own files and its subdirectories, grouped near the aim", () => {
    expect(summary(splitIntoGroups(NESTED_TREE, TARGET_TOKENS))).toEqual([
      { index: 1, parts: ["./*", "docs/", "src/*"], paths: ["README.md", "docs/d.md", "src/a.ts"], tokens: 90 },
      { index: 2, parts: ["src/x/"], paths: ["src/x/1.ts"], tokens: 90 },
      { index: 3, parts: ["src/y/"], paths: ["src/y/1.ts"], tokens: 90 },
    ]);
  });

  test("a directory's own files above the band are cut into runs of at most the target, in name order", () => {
    const files = sizedFiles({ "big/b.ts": 100, "big/a.ts": 100, "small.ts": 60 });

    expect(summary(splitIntoGroups(files, TARGET_TOKENS))).toEqual([
      { index: 1, parts: ["./*"], paths: ["small.ts"], tokens: 60 },
      { index: 2, parts: ["big/* (1/2)"], paths: ["big/a.ts"], tokens: 100 },
      { index: 3, parts: ["big/* (2/2)"], paths: ["big/b.ts"], tokens: 100 },
    ]);
  });

  test("a group below the band joins its smaller neighbour when the result stays within the band", () => {
    const files = sizedFiles({ "a/1.ts": 100, "b/1.ts": 40, "c/1.ts": 140 });

    expect(summary(splitIntoGroups(files, TARGET_TOKENS)).map((group) => group.parts)).toEqual([
      ["a/", "b/"],
      ["c/"],
    ]);
  });

  test("a group below the band stays alone when merging its smaller neighbour leaves the band", () => {
    const files = sizedFiles({ "a/1.ts": 140, "b/1.ts": 40, "c/1.ts": 140 });

    expect(summary(splitIntoGroups(files, TARGET_TOKENS)).map((group) => group.tokens)).toEqual([140, 40, 140]);
  });

  test("the same files in shuffled input order give identical groups", () => {
    const files = generatedTree();
    const reversed = [...files].reverse();
    const interleaved = [...files.filter((_, at) => at % 2 === 1), ...files.filter((_, at) => at % 2 === 0)];

    const expected = splitIntoGroups(files, TARGET_TOKENS);
    expect(splitIntoGroups(reversed, TARGET_TOKENS)).toEqual(expected);
    expect(splitIntoGroups(interleaved, TARGET_TOKENS)).toEqual(expected);
  });

  test("every input file is in exactly one group", () => {
    const files = generatedTree();

    const groups = splitIntoGroups(files, TARGET_TOKENS);

    const groupedPaths = groups.flatMap((group) => group.files.map((file) => file.path));
    const inputPaths = files.map((file) => file.path);
    expect(groups.length).toBeGreaterThan(1);
    expect([...groupedPaths].sort()).toEqual([...inputPaths].sort());
    expect(groups.map((group) => group.index)).toEqual(groups.map((_, position) => position + 1));
  });

  test("a duplicate path is refused", () => {
    const files = sizedFiles({ "a.ts": 1 });

    expect(() => splitIntoGroups([...files, ...files], TARGET_TOKENS)).toThrow("a.ts");
  });
});

test("a part above the band forms a group of its own", () => {
  const files = [
    { path: "a.ts", tokens: 10 },
    { path: "b/1.ts", tokens: 170 },
    { path: "c/1.ts", tokens: 20 },
  ];

  const groups = splitIntoGroups(files, 100);

  expect(groups.find((group) => group.parts.includes("b/*"))?.parts).toEqual(["b/*"]);
});

test("a part above the band closes the open group and stays alone; small groups next to it stay apart", () => {
  const files = sizedFiles({ "a.ts": 10, "b/1.ts": 170, "c/1.ts": 20 });

  const groups = splitIntoGroups(files, TARGET_TOKENS);

  expect(groups.map((group) => [group.parts, group.tokens])).toEqual([
    [["./*"], 10],
    [["b/*"], 170],
    [["c/"], 20],
  ]);
});
