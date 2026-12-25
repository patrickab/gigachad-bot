/** The log, index and file tests of the wave store (`wave-store.ts`), over a temp factory home and store root. */
import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { appendFileSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { appendWaveEvent, appendWaveEvents, createWave, findWave, listReadableWaves, listWaves, readWave, RECENT_WAVES_MS, removeWave, sessionWaveFolds, type WaveFilter, waveDir, waveMerges, wavePath, wavesDir } from "./wave-store.ts";
import { declaration, spec, uuid } from "./wave-test-kit.ts";
import { restoreEnv } from "../task/core-test-kit.ts";

const scratch = realpathSync(mkdtempSync(join(tmpdir(), "factory-waves-test-")));
const savedEnv = { ...process.env };
process.env.PI_CODING_AGENT_DIR = join(scratch, "agent");
process.env.MEMORY_STORE_ROOT = join(scratch, "stores");

afterAll(() => {
  restoreEnv(savedEnv);
  rmSync(scratch, { recursive: true, force: true });
});

beforeEach(() => {
  rmSync(join(scratch, "agent"), { recursive: true, force: true });
  rmSync(join(scratch, "stores"), { recursive: true, force: true });
});

const ONE = uuid(1);
const NEWER_KIND = "from_a_newer_release";

/** Appends an event kind this release does not know to the wave's log. */
function makeUnreadable(id: string): void {
  const lastAction = JSON.parse(readFileSync(wavePath(id), "utf8").trimEnd().split("\n").at(-1)!);
  appendFileSync(wavePath(id), `${JSON.stringify({ ...lastAction, seq: lastAction.seq + 1, data: { kind: NEWER_KIND } })}\n`);
}

describe("wave records", () => {

  test("events append one per line and read back in order; at defaults to now", async () => {
    await createWave(declaration(ONE));
    await appendWaveEvent(ONE, { at: "t1", kind: "tasks", tasks: [spec("a")] });
    const stage = await appendWaveEvent(ONE, { kind: "stage", stage: "reviewing", reason: null });
    expect(stage.at).toMatch(/^\d{4}-\d\d-\d\dT/);
    expect((await readWave(ONE)).events).toEqual([{ at: "t1", kind: "tasks", tasks: [spec("a")] }, stage]);
  });

  test("a torn line is skipped and the next append starts a line of its own", async () => {
    await createWave(declaration(ONE));
    appendFileSync(wavePath(ONE), '{"at":"t1","kind":"sta');
    expect((await readWave(ONE)).events).toEqual([]);
    await appendWaveEvent(ONE, { at: "t2", kind: "stage", stage: "blocked", reason: "infra" });
    expect((await readWave(ONE)).events).toEqual([{ at: "t2", kind: "stage", stage: "blocked", reason: "infra" }]);
  });

  test("listWaves answers by scope, plan and ids whatever the scope, narrowed by repo and tag", async () => {
    const [open, recent, old] = [uuid(11), uuid(12), uuid(13)];
    const plan = "repo-dir/plan-a";
    mkdirSync(join(scratch, "stores", plan, "run"), { recursive: true });
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    await createWave(declaration(open, { repo: "/r1", tag: "x/open", plan, createdAt: "2026-01-01T00:00:01.000Z" }));
    await createWave(declaration(recent, { repo: "/r1", tag: "y/recent", plan: null, createdAt: "2026-01-01T00:00:02.000Z" }));
    await createWave(declaration(old, { repo: "/r2", tag: "x/old", plan, createdAt: "2026-01-01T00:00:03.000Z" }));
    await appendWaveEvent(recent, { kind: "stage", stage: "merged", reason: null });
    await appendWaveEvent(old, { at: longAgo, kind: "stage", stage: "cancelled", reason: null });
    const cases: [WaveFilter, string[]][] = [
      [{ scope: "open" }, [open]],
      [{}, [open, recent]],
      [{ scope: "all" }, [open, recent, old]],
      [{ plan, scope: "open" }, [open, old]],
      [{ ids: [old, uuid(99)], scope: "open" }, [old]],
      [{ repo: "/r1" }, [open, recent]],
      [{ repo: "/r2", scope: "all" }, [old]],
      [{ tag: "x", scope: "all" }, [open, old]],
    ];
    for (const [filter, ids] of cases) expect([filter, (await listWaves(filter)).map((wave) => wave.declaration.id)]).toEqual([filter, ids]);
  });

  test("findWave resolves an id, an id prefix and a tag (the newest not cancelled), and refuses an unknown tag", async () => {
    const [older, newer, cancelled] = ["41", "52", "63"].map((head) => `${head}000000-0000-4000-8000-000000000000`);
    await createWave(declaration(older, { tag: "plan/specification-1", createdAt: "2026-01-01T00:00:01.000Z" }));
    await createWave(declaration(newer, { tag: "plan/specification-1", createdAt: "2026-01-01T00:00:02.000Z" }));
    await createWave(declaration(cancelled, { tag: "plan/specification-1", createdAt: "2026-01-01T00:00:03.000Z" }));
    await appendWaveEvent(cancelled, { kind: "stage", stage: "cancelled", reason: null });
    const cases: [string, string][] = [
      [older, older],
      [cancelled.slice(0, 8), cancelled],
      ["plan/specification-1", newer],
    ];
    for (const [name, id] of cases) expect([name, (await findWave(name)).declaration.id]).toEqual([name, id]);
    await expect(findWave("plan/specification-2")).rejects.toMatchObject({ code: "not_found" });
  });

  test("a wave that ended before the window is listed again once it is written to", async () => {
    const [untouched, rewritten] = [uuid(21), uuid(22)];
    const longAgo = new Date(Date.now() - 2 * RECENT_WAVES_MS).toISOString();
    for (const [index, id] of [untouched, rewritten].entries()) {
      await createWave(declaration(id, { tag: `t/${index}`, createdAt: `2026-01-01T00:00:0${index}.000Z` }));
      await appendWaveEvent(id, { at: longAgo, kind: "stage", stage: "merged", reason: null });
    }
    expect((await listWaves()).map((wave) => wave.declaration.id)).toEqual([]);
    await appendWaveEvent(rewritten, { kind: "note", text: "landed", taskId: null });
    expect((await listWaves()).map((wave) => wave.declaration.id)).toEqual([rewritten]);
  });

  test("waves declared in the same millisecond are listed by id", async () => {
    const ids = [uuid(32), uuid(31), uuid(33)];
    for (const [index, id] of ids.entries()) await createWave(declaration(id, { tag: `t/${index}`, createdAt: "2026-01-01T00:00:00.000Z" }));
    expect((await listWaves({ scope: "all" })).map((wave) => wave.declaration.id)).toEqual([...ids].sort());
  });

  test("concurrent compare-and-appends of two processes each decide from the fold with every earlier append in it", async () => {
    await createWave(declaration(ONE));
    const appendsPerProcess = 10;
    const script = `import { appendWaveEvents } from ${JSON.stringify(join(import.meta.dir, "wave-store.ts"))};
import { spec } from ${JSON.stringify(join(import.meta.dir, "wave-test-kit.ts"))};
for (let i = 0; i < ${appendsPerProcess}; i++) await appendWaveEvents(${JSON.stringify(ONE)}, (fold) => [{ kind: "tasks", tasks: [spec("k" + fold.tasks.length)] }]);`;
    const run = () => promisify(execFile)(process.execPath, ["-e", script], { env: { ...process.env }, encoding: "utf8" });
    await Promise.all([run(), run()]);
    const wave = await readWave(ONE);
    const keysInLogOrder = wave.events.flatMap((event) => (event.kind === "tasks" ? event.tasks.map((task) => task.key) : []));
    const expectedKeys = Array.from({ length: 2 * appendsPerProcess }, (_, index) => `k${index}`);
    expect([keysInLogOrder, wave.fold.tasks.map((task) => task.key)]).toEqual([expectedKeys, expectedKeys]);
  });

  test("a wave read back after its kept fold was removed folds the same state", async () => {
    await createWave(declaration(ONE));
    await appendWaveEvents(ONE, [{ kind: "tasks", tasks: [spec("a")] }, { kind: "stage", stage: "reviewing", reason: null }]);
    const before = await readWave(ONE);
    rmSync(join(waveDir(ONE), "wave.fold"));
    expect(await readWave(ONE)).toEqual(before);
  });

  test("a wave with an event kind of a newer release fails by id and in every strict listing with its reason; a view's listing names it", async () => {
    const plan = "repo-dir/plan-a";
    mkdirSync(join(scratch, "stores", plan, "run"), { recursive: true });
    const [readable, unreadable] = ["41", "52"].map((head) => `${head}000000-0000-4000-8000-000000000000`);
    for (const id of [readable, unreadable]) await createWave(declaration(id, { repo: "/r1", tag: `t/${id.slice(0, 2)}`, plan }));
    makeUnreadable(unreadable);

    const reason = expect.stringContaining(NEWER_KIND);
    await expect(readWave(unreadable)).rejects.toMatchObject({ message: reason });
    const filters: WaveFilter[] = [{ repo: "/r1", scope: "all" }, { repo: "/r1", scope: "open" }, {}, { plan }];
    for (const filter of filters) {
      await expect(listWaves(filter)).rejects.toMatchObject({ message: reason });
      const { waves, unreadable: named } = await listReadableWaves(filter);
      expect([filter, waves.map((wave) => wave.declaration.id), named]).toEqual([filter, [readable], [{ kind: "wave", id: unreadable, why: reason }]]);
    }
  });

});

describe("waveMerges", () => {
  const [first, second] = [uuid(81), uuid(82)];
  const endedPath = () => join(wavesDir(), "index", "ended.jsonl");
  const lookup = async () => (await waveMerges("/r1")).map((merge) => [merge.id, merge.commit]).sort();
  const everyMerge = [
    [first, `merge-of-${first}`],
    [second, `merge-of-${second}`],
  ];

  beforeEach(async () => {
    for (const id of [first, second]) {
      await createWave(declaration(id, { repo: "/r1", tag: `t/${id}`, plan: null }));
      await appendWaveEvents(id, [{ kind: "merge", from: "base", to: `merge-of-${id}` }, { kind: "stage", stage: "merged", reason: null }]);
    }
    expect(await lookup()).toEqual(everyMerge);
  });

  test("an ended wave is not read again", async () => {
    // A wave that cannot be read would now be left out.
    makeUnreadable(first);
    expect(await lookup()).toEqual(everyMerge);
  });

  test("a missing file and an unparsable line are filled again from the waves", async () => {
    const [firstLine, secondLine] = readFileSync(endedPath(), "utf8").trimEnd().split("\n");
    const damages = [() => rmSync(endedPath()), () => writeFileSync(endedPath(), `${firstLine}\n${secondLine.slice(0, 20)}\n`)];
    for (const damage of damages) {
      damage();
      expect(await lookup()).toEqual(everyMerge);
      expect(readFileSync(endedPath(), "utf8")).toContain(`${secondLine}\n`);
    }
  });

  test("a wave removed since is not answered", async () => {
    await removeWave(first);
    expect(await lookup()).toEqual([everyMerge[1]]);
  });
});

describe("sessionWaveFolds", () => {
  const [own, other, later] = [uuid(71), uuid(72), uuid(73)];
  const declare = (id: string, origin: string | null) => createWave(declaration(id, { tag: `t/${id}`, plan: null, origin }));
  const lookup = async (origin = "session-a") => {
    const { folds, unreadable } = await sessionWaveFolds(origin);
    return { found: folds.map((fold) => fold.id).sort(), unreadable: unreadable.map((item) => item.id).sort() };
  };

  test("a second lookup reads no other session's wave log and finds a wave declared since", async () => {
    await declare(own, "session-a");
    await declare(other, "session-b");
    expect(await lookup()).toEqual({ found: [own], unreadable: [] });
    // Reading the other session's log would now name it as unreadable.
    makeUnreadable(other);
    await declare(later, "session-a");
    expect(await lookup()).toEqual({ found: [own, later], unreadable: [] });
  });

  test("an unreadable wave is named to every session while its origin is unknown, then to its own only", async () => {
    await declare(own, "session-a");
    await declare(other, null);
    makeUnreadable(other);
    expect(await lookup()).toEqual({ found: [own], unreadable: [other] });
    makeUnreadable(own);
    expect(await lookup()).toEqual({ found: [], unreadable: [other, own].sort() });
    expect(await lookup("session-b")).toEqual({ found: [], unreadable: [other] });
  });

  test("a removed wave and one whose home is gone never appear, also when their origins are kept", async () => {
    for (const id of [own, other, later]) await declare(id, "session-a");
    expect(await lookup()).toEqual({ found: [own, other, later], unreadable: [] });
    await removeWave(own);
    rmSync(realpathSync(waveDir(other)), { recursive: true });
    expect(await lookup()).toEqual({ found: [later], unreadable: [] });
  });

  test("lookups filling the origins at once, and a line cut short, lose no wave", async () => {
    for (const id of [own, other]) await declare(id, "session-a");
    const expected = { found: [own, other], unreadable: [] };
    expect(await Promise.all([lookup(), lookup()])).toEqual([expected, expected]);
    appendFileSync(join(wavesDir(), "index", "origins.jsonl"), '{"id":"');
    await declare(later, "session-a");
    for (let look = 0; look < 2; look++) expect(await lookup()).toEqual({ found: [own, other, later], unreadable: [] });
  });
});
