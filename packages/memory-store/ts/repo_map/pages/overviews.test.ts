/**
 * Tests of ts/pages/overviews.ts: appends against a base, concurrent appends, legacy `overviews.jsonl` history,
 * and damaged logs failing with `store_malformed` without a write. Each test owns a temporary memory-store root.
 */
import { afterEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { Log, line, record, text } from "../../index.ts";
import type { ResolvedStore } from "../store.ts";
import { RepoMapError, type Author } from "../types.ts";
import { cleanUpTestWorld, createTemporaryDirectory } from "../module-map/test-support.ts";
import { appendOverview, latestOverviews, type AppendResult, type Baseline, type StoredOverview } from "./overviews.ts";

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

/** The record the pinned factory wrote to the single `overviews.jsonl` of a legacy store. */
const legacyOverviewVersion = record("overview", {
  describe: "One version of the overview of a directory",
  fields: { directory: line(), text: text(), author_role: line(), author_id: line(), baseline: text() },
});

const legacyLogFile = (store: ResolvedStore): string => join(store.directory, "overviews.jsonl");

/** Write versions to the legacy log as the pinned factory did; answer them as stored overviews. */
async function writeLegacyVersions(store: ResolvedStore, versions: { directory: string; text: string }[]): Promise<StoredOverview[]> {
  const log = new Log(legacyOverviewVersion, legacyLogFile(store), {});
  const stored: StoredOverview[] = [];
  for (const { directory, text: overviewText } of versions) {
    const item = await log.add({ directory, text: overviewText, author_role: coder.role, author_id: coder.id, baseline: JSON.stringify(baseline) }, "coder:c-1");
    stored.push({ directory, version: item.id, text: overviewText, parts: null, author: coder, time: item.at, baseline });
  }
  return stored;
}

/** Every file under the store directory, without memory-store's marker. */
function storeFiles(store: ResolvedStore): string[] {
  const entries = readdirSync(store.directory, { recursive: true, withFileTypes: true });
  const files = entries.filter((entry) => entry.isFile() && entry.name !== ".memory_store");
  return files.map((entry) => join(entry.parentPath, entry.name).slice(store.directory.length + 1)).sort();
}

function storedOf(result: AppendResult): StoredOverview {
  if (!result.ok) throw new Error(`expected a stored version, got current ${JSON.stringify(result.current)}`);
  return result.stored;
}

async function expectNoOverview(promise: Promise<unknown>): Promise<void> {
  const error = await promise.catch((caught: unknown) => caught);
  expect(error).toBeInstanceOf(RepoMapError);
  expect((error as RepoMapError).code).toBe("no_overview");
}

describe("appendOverview", () => {
  test("a first append with base null is stored and read back unchanged", async () => {
    const options = storeOptions();
    const stored = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "The sources.", baseline }));

    expect(stored).toMatchObject({ directory: "ts", text: "The sources.", author: coder, baseline });
    expect(stored.version).not.toBe("");
    expect(new Date(stored.time).toISOString()).toBe(stored.time);
    expect((await latestOverviews(options, ["ts"])).get("ts")).toEqual(stored);
  });

  test("an append on the latest version makes a new latest one; directories stay apart", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "v1", baseline }));
    const root = storedOf(await appendOverview(options, { directory: "", base: null, author: coder, text: "root", baseline }));
    const second = storedOf(await appendOverview(options, { directory: "ts", base: first.version, author: scout, text: "v2", baseline: { files: {}, children: {} } }));

    expect(second.version).not.toBe(first.version);
    expect(second).toMatchObject({ text: "v2", author: scout, baseline: { files: {}, children: {} } });
    const latest = await latestOverviews(options, ["", "ts", "other"]);
    expect(latest.get("ts")).toEqual(second);
    expect(latest.get("")).toEqual(root);
    expect(latest.size).toBe(2);
    expect(storeFiles(options)).toEqual(["overviews/.root.jsonl", "overviews/ts.jsonl"]);
  });

  test("an older base and a second first append are refused with the stored latest", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "v1", baseline }));
    const second = storedOf(await appendOverview(options, { directory: "ts", base: first.version, author: coder, text: "v2", baseline }));

    const onOlderBase = await appendOverview(options, { directory: "ts", base: first.version, author: scout, text: "late", baseline });
    const secondFirst = await appendOverview(options, { directory: "ts", base: null, author: scout, text: "also first", baseline });

    expect(onOlderBase).toEqual({ ok: false, current: second });
    expect(secondFirst).toEqual({ ok: false, current: second });
    expect((await latestOverviews(options, ["ts"])).get("ts")).toEqual(second);
  });

  test("of several appends started together with the same base exactly one is stored", async () => {
    const options = storeOptions();
    const appends = Array.from({ length: PARALLEL_APPENDS }, (_, index) =>
      appendOverview(options, { directory: "ts", base: null, author: coder, text: `text ${index}`, baseline }),
    );
    const results = await Promise.all(appends);

    const stored = results.filter((result) => result.ok).map(storedOf);
    expect(stored).toHaveLength(1);
    expect(results.filter((result) => !result.ok)).toEqual(Array(PARALLEL_APPENDS - 1).fill({ ok: false, current: stored[0] }));
    expect((await latestOverviews(options, ["ts"])).get("ts")).toEqual(stored[0]);
  });

  test("an omitted text keeps the latest text", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "kept", baseline }));
    const confirmed = storedOf(await appendOverview(options, { directory: "ts", base: first.version, author: scout, baseline }));

    expect(confirmed).toMatchObject({ text: "kept", author: scout });
    expect(confirmed.version).not.toBe(first.version);
  });

  test("no_overview for an omitted text or a non-null base when the directory has no version", async () => {
    const options = storeOptions();
    const other = storedOf(await appendOverview(options, { directory: "other", base: null, author: coder, text: "x", baseline }));

    await expectNoOverview(appendOverview(options, { directory: "ts", base: null, author: coder, baseline }));
    await expectNoOverview(appendOverview(options, { directory: "ts", base: other.version, author: coder, text: "y", baseline }));
    expect([...(await latestOverviews(options, ["ts", "other"])).keys()]).toEqual(["other"]);
    expect(storeFiles(options)).toEqual(["overviews/other.jsonl"]);
  });

  test("a directory log holding a line that is no action rejects with store_malformed and stays byte for byte", async () => {
    const options = storeOptions();
    const first = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "v1", baseline }));
    const logFile = join(options.directory, "overviews", "ts.jsonl");
    const damaged = `${readFileSync(logFile, "utf8")}<<<<<<< HEAD\n`;
    writeFileSync(logFile, damaged);

    const error = await appendOverview(options, { directory: "ts", base: first.version, author: coder, text: "v2", baseline }).catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(RepoMapError);
    expect((error as RepoMapError).code).toBe("store_malformed");
    expect((error as RepoMapError).message).toContain(logFile);
    expect(readFileSync(logFile, "utf8")).toBe(damaged);
  });
});

describe("latestOverviews", () => {
  test("a root without the store answers an empty map and stays empty", async () => {
    const options = storeOptions();

    expect((await latestOverviews(options, ["", "ts"])).size).toBe(0);
    expect(readdirSync(options.root as string)).toEqual([]);
  });

  test("a directory's latest version is its own log's last, else its last legacy version", async () => {
    const options = storeOptions();
    const [, legacyTs, , legacyDocs] = await writeLegacyVersions(options, [
      { directory: "ts", text: "legacy ts v1" },
      { directory: "ts", text: "legacy ts v2" },
      { directory: "docs", text: "legacy docs v1" },
      { directory: "docs", text: "legacy docs v2" },
    ]);
    const ownDocs = storedOf(await appendOverview(options, { directory: "docs", base: legacyDocs?.version ?? null, author: scout, text: "own docs", baseline }));

    const latest = await latestOverviews(options, ["ts", "docs", "none"]);

    expect(latest.get("ts")).toEqual(legacyTs);
    expect(latest.get("docs")).toEqual(ownDocs);
    expect(latest.has("none")).toBe(false);
  });

  test("a read of some directories does not fail on a malformed log of another directory", async () => {
    const options = storeOptions();
    const stored = storedOf(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "ts", baseline }));
    const malformedFile = join(options.directory, "overviews", "docs.jsonl");
    mkdirSync(dirname(malformedFile), { recursive: true });
    writeFileSync(malformedFile, "<<<<<<< HEAD\n");

    expect((await latestOverviews(options, ["ts"])).get("ts")).toEqual(stored);
  });
});

describe("appendOverview on a legacy store", () => {
  test("a base naming the latest legacy version is accepted into the directory's own log; the legacy file stays byte for byte", async () => {
    const options = storeOptions();
    const legacy = await writeLegacyVersions(options, [
      { directory: "ts", text: "legacy v1" },
      { directory: "", text: "legacy root" },
    ]);
    const legacyText = readFileSync(legacyLogFile(options), "utf8");
    const legacyTs = legacy[0] as StoredOverview;

    const confirmed = storedOf(await appendOverview(options, { directory: "ts", base: legacyTs.version, author: scout, baseline }));
    const onOlderLegacyBase = await appendOverview(options, { directory: "ts", base: legacyTs.version, author: coder, text: "late", baseline });

    expect(confirmed).toMatchObject({ directory: "ts", text: "legacy v1", author: scout });
    expect(legacy.map((overview) => overview.version)).not.toContain(confirmed.version);
    expect(onOlderLegacyBase).toEqual({ ok: false, current: confirmed });
    expect(readFileSync(legacyLogFile(options), "utf8")).toBe(legacyText);
    expect(existsSync(join(options.directory, "overviews", "ts.jsonl"))).toBe(true);
    expect((await latestOverviews(options, ["", "ts"])).get("")).toEqual(legacy[1]);
  });

  test("a first write on a directory with a legacy version is refused with that version", async () => {
    const options = storeOptions();
    const [legacyTs] = await writeLegacyVersions(options, [{ directory: "ts", text: "legacy v1" }]);

    expect(await appendOverview(options, { directory: "ts", base: null, author: coder, text: "new", baseline })).toEqual({ ok: false, current: legacyTs });
  });
});
