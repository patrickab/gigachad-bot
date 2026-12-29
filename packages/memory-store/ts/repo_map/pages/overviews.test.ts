/** Tests of the overview logs: reading versions, appending on a base and refusing damaged files. */
import { afterEach, describe, expect, test } from "bun:test";
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { ResolvedStore } from "../store.ts";
import type { Author, DirectoryPath, OverviewParts } from "../types.ts";
import { cleanUpTestWorld, createTemporaryDirectory } from "../module-map/test-support.ts";
import { appendConfirm, appendOverview, overviewVersions, type AppendResult, type Baseline, type StoredOverview } from "./overviews.ts";

afterEach(cleanUpTestWorld);

const STORE = "repo";
const PARALLEL_APPENDS = 5;
const coder: Author = { role: "coder", id: "c-1" };
const scout: Author = { role: "scout", id: "s-2" };
const baseline: Baseline = { files: { "ts/a.ts": "d1", "ts/b.ts": null }, children: { "ts/sub": "d2", "ts/empty": null } };

function storeOptions(): ResolvedStore {
  const root = createTemporaryDirectory();
  return { store: STORE, root, directory: join(root, STORE) };
}

/** Every file under the store directory, without memory-store's marker. */
function storeFiles(store: ResolvedStore): string[] {
  const entries = readdirSync(store.directory, { recursive: true, withFileTypes: true });
  const files = entries.filter((entry) => entry.isFile() && entry.name !== ".memory_store");
  return files.map((entry) => join(entry.parentPath, entry.name).slice(store.directory.length + 1)).sort();
}

/** The content of a version of which only the summary matters. */
function saying(summary: string): { text: string; parts: OverviewParts } {
  return { text: summary, parts: { summary, description: "", boundaries: [], whereToChange: [] } };
}

function storedOf(result: AppendResult): StoredOverview {
  if (!result.ok) throw new Error(`expected a stored version, got current ${JSON.stringify(result.current)}`);
  return result.stored;
}

async function latestVersionOf(store: ResolvedStore, directory: DirectoryPath): Promise<StoredOverview | undefined> {
  const versionsByDirectory = await overviewVersions(store, [directory]);
  return versionsByDirectory.get(directory)?.at(-1);
}

describe("appendOverview", () => {
  test("a first append with base null is stored and read back unchanged", async () => {
    const options = storeOptions();
    const stored = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("The sources."), baseline }));

    expect(stored).toMatchObject({ directory: "ts", ...saying("The sources."), author: coder, baseline });
    expect(stored.version).not.toBe("");
    expect(new Date(stored.time).toISOString()).toBe(stored.time);
    expect(await latestVersionOf(options, "ts")).toEqual(stored);
  });

  test("an append on the latest version makes a new latest one; directories stay apart", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("v1"), baseline }));
    const root = storedOf(await appendOverview(options, { directory: "", base: null, author: coder, ...saying("root"), baseline }));
    const second = storedOf(await appendOverview(options, { directory: "ts", base: first.version, author: scout, ...saying("v2"), baseline: { files: {}, children: {} } }));

    expect(second.version).not.toBe(first.version);
    expect(second).toMatchObject({ ...saying("v2"), author: scout, baseline: { files: {}, children: {} } });
    const versions = await overviewVersions(options, ["", "ts", "other"]);
    expect(versions).toEqual(new Map([["", [root]], ["ts", [first, second]]]));
    expect(storeFiles(options)).toEqual(["overviews/.root.jsonl", "overviews/ts.jsonl"]);
  });

  test("an older base and a second first append are refused with the stored latest", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("v1"), baseline }));
    const second = storedOf(await appendOverview(options, { directory: "ts", base: first.version, author: coder, ...saying("v2"), baseline }));

    const onOlderBase = await appendOverview(options, { directory: "ts", base: first.version, author: scout, ...saying("late"), baseline });
    const secondFirst = await appendOverview(options, { directory: "ts", base: null, author: scout, ...saying("also first"), baseline });

    expect(onOlderBase).toEqual({ ok: false, current: second });
    expect(secondFirst).toEqual({ ok: false, current: second });
    expect(await latestVersionOf(options, "ts")).toEqual(second);
  });

  test("a base that names no version of the directory is refused and stores nothing", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("v1"), baseline }));
    const changedBaseline: Baseline = { files: {}, children: {} };
    const unknownBase = { directory: "ts", base: "v-unknown", author: scout, baseline: changedBaseline };

    const written = await appendOverview(options, { ...unknownBase, ...saying("v2") });
    const confirmed = await appendConfirm(options, unknownBase);

    expect(written).toEqual({ ok: false, current: first });
    expect(confirmed).toEqual({ ok: false, current: first });
    expect((await overviewVersions(options, ["ts"])).get("ts")).toEqual([first]);
  });

  test("of several appends started together with the same base exactly one is stored", async () => {
    const options = storeOptions();
    const appends = Array.from({ length: PARALLEL_APPENDS }, (_, index) =>
      appendOverview(options, { directory: "ts", base: null, author: coder, ...saying(`text ${index}`), baseline }),
    );
    const results = await Promise.all(appends);

    const stored = results.filter((result) => result.ok).map(storedOf);
    expect(stored).toHaveLength(1);
    expect(results.filter((result) => !result.ok)).toEqual(Array(PARALLEL_APPENDS - 1).fill({ ok: false, current: stored[0] }));
    expect(await latestVersionOf(options, "ts")).toEqual(stored[0]);
  });

  test("a confirm keeps the latest text and parts", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("kept"), baseline }));
    const confirmed = storedOf(await appendConfirm(options, { directory: "ts", base: first.version, author: scout, baseline }));

    expect(confirmed).toMatchObject({ ...saying("kept"), author: scout });
    expect(confirmed.version).not.toBe(first.version);
  });

  test("no_overview for a confirm or a non-null base when the directory has no version", async () => {
    const options = storeOptions();
    const other = storedOf(await appendOverview(options, { directory: "other", base: null, author: coder, ...saying("x"), baseline }));

    await expect(appendConfirm(options, { directory: "ts", base: null, author: coder, baseline })).rejects.toMatchObject({ code: "no_overview" });
    await expect(appendOverview(options, { directory: "ts", base: other.version, author: coder, ...saying("y"), baseline })).rejects.toMatchObject({
      code: "no_overview",
    });
    expect([...(await overviewVersions(options, ["ts", "other"])).keys()]).toEqual(["other"]);
    expect(storeFiles(options)).toEqual(["overviews/other.jsonl"]);
  });

  test("a directory log holding a line that is no action rejects with store_malformed and stays byte for byte", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("v1"), baseline }));
    const logFile = join(options.directory, "overviews", "ts.jsonl");
    const damaged = `${readFileSync(logFile, "utf8")}<<<<<<< HEAD\n`;
    writeFileSync(logFile, damaged);

    await expect(appendOverview(options, { directory: "ts", base: first.version, author: coder, ...saying("v2"), baseline })).rejects.toMatchObject({
      code: "store_malformed",
      message: expect.stringContaining(logFile),
    });
    expect(readFileSync(logFile, "utf8")).toBe(damaged);
  });
});

describe("overviewVersions", () => {
  test("a root without the store answers an empty map and stays empty", async () => {
    const options = storeOptions();

    expect((await overviewVersions(options, ["", "ts"])).size).toBe(0);
    expect(readdirSync(options.root as string)).toEqual([]);
  });

  test("a read of some directories does not fail on a malformed log of another directory", async () => {
    const options = storeOptions();
    const stored = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, ...saying("ts"), baseline }));
    const malformedFile = join(options.directory, "overviews", "docs.jsonl");
    mkdirSync(dirname(malformedFile), { recursive: true });
    writeFileSync(malformedFile, "<<<<<<< HEAD\n");

    expect(await latestVersionOf(options, "ts")).toEqual(stored);
  });
});
