import { afterAll, beforeEach, describe, expect, test } from "bun:test";
import { execFile } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { promisify } from "node:util";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { claimNotices, claimSendings, readDelivered, releaseSendings } from "./notified.ts";
import { restoreEnv } from "../task/core-test-kit.ts";

const scratch = mkdtempSync(join(tmpdir(), "factory-notified-test-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));
const savedEnv = { ...process.env };
afterAll(() => restoreEnv(savedEnv));
let counter = 0;

beforeEach(() => {
  counter += 1;
  process.env.PI_CODING_AGENT_DIR = join(scratch, `agent-${counter}`);
});

const notice = (key: string) => ({ key, origin: "session-1", text: `factory: ${key}` });

describe("releaseSendings", () => {
  const countsByKey = async () => Object.fromEntries([...(await readDelivered())].map(([key, sending]) => [key, sending.count]));

  test("frees the key and its covered keys, and leaves other notices counted", async () => {
    const group = { ...notice("a"), covers: ["b", "c"] };
    const [other, grouped] = await claimSendings([notice("other"), group]);
    expect([other.sendings.length, grouped.sendings.length]).toEqual([1, 3]);
    await releaseSendings(grouped.sendings);
    expect(await countsByKey()).toEqual({ other: 1 });
    expect(await claimNotices([group])).toEqual([group]);
  });

  test("leaves the key's other sendings, also when released twice", async () => {
    await claimNotices([notice("a")]);
    const [reminder] = await claimSendings([{ ...notice("a"), sent: 1 }]);
    await releaseSendings(reminder.sendings);
    // Another session makes the reminder that was given back; a repeated release does not touch it.
    await claimNotices([{ ...notice("a"), sent: 1 }]);
    await releaseSendings(reminder.sendings);
    expect(await countsByKey()).toEqual({ a: 2 });
  });
});

describe("claimNotices", () => {
  test("claims a notice once and remembers it in notified.jsonl", async () => {
    expect(await claimNotices([notice("a"), notice("b")])).toEqual([notice("a"), notice("b")]);
    expect(await claimNotices([notice("a"), notice("c")])).toEqual([notice("c")]);
    expect([...(await readDelivered()).keys()].sort()).toEqual(["a", "b", "c"]);
  });

  test("two processes racing claim each notice once", async () => {
    const script = `import { claimNotices } from ${JSON.stringify(join(import.meta.dir, "notified.ts"))};
const keys = Array.from({ length: 30 }, (_, i) => ({ key: "p" + i, origin: "s", text: "t" }));
console.log(JSON.stringify((await claimNotices(keys)).map((n) => n.key)));`;
    const run = () => promisify(execFile)(process.execPath, ["-e", script], { env: { ...process.env }, encoding: "utf8" });
    const outputs = (await Promise.all([run(), run(), run()])).map((result) => result.stdout);
    const claimed = outputs.flatMap((output) => JSON.parse(output) as string[]);
    expect(claimed.sort()).toEqual(Array.from({ length: 30 }, (_, i) => `p${i}`).sort());
  });
});
