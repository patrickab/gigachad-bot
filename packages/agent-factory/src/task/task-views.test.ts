/**
 * A session's summary (`task-views.ts`): the handoff of the coder's report (`summarize`, contract coder-handoffs), and
 * when a new process answers it from its stored copy (`sessionSummary`).
 */
import { afterAll, expect, test } from "bun:test";
import { appendFileSync, mkdirSync, mkdtempSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { summarize } from "./task-views.ts";
import { COMMIT_ASK_TYPE } from "./state.ts";

const assistant = (text: string) => ({ type: "message", timestamp: "t", message: { role: "assistant", content: [{ type: "text", text }], stopReason: "stop" } });
const handoffOf = (...texts: string[]) => summarize(texts.map(assistant)).handoff;

test("the handoff runs from the last labelled line to the end of the report, the label left out", () => {
  const cases: [string[], string | null][] = [
    [["Done.\n## Handoff\nB needs x.\nAnd y."], "B needs x.\nAnd y."],
    [["Done.\n**Handoff:**\nB needs x."], "B needs x."],
    [["Done.\n**Handoff**: B needs x."], "B needs x."],
    [["Done.\nHandoff: B needs x."], "B needs x."],
    [["Done.\nhandoff\nB needs x."], "B needs x."],
    [["Handoff: old\nmore\n### Handoff\nnew"], "new"],
    [["Handoff: from the first report", "Second report.\nHandoff: from the second"], "from the second"],
    [["Handoff: from the report", "Thanks, nothing else."], "from the report"],
    [["Done, nothing to hand over."], null],
    [["Done.\nHandoffs are none"], null],
    [["Done.\nHANDOFF-NOTES follow"], null],
    [["Done.\n**Handoff:**  \n  "], null],
    [["Handoff: earlier", "Done.\nHandoff:"], null],
  ];
  for (const [texts, expected] of cases) expect([texts, handoffOf(...texts)]).toEqual([texts, expected]);
});

test("a handoff's time is its first report's, through later rounds; an emptied one starts anew", () => {
  const at = (timestamp: string, text: string) => ({ ...assistant(text), timestamp });
  const first = [at("t1", "Handoff: a"), at("t2", "Fixed.\nHandoff: b"), at("t3", "Fixed again.")];
  const times = (entries: ReturnType<typeof at>[]) => [summarize(entries).handoff, summarize(entries).handoffAt];
  expect(times(first)).toEqual(["b", "t1"]);
  expect(times([...first, at("t4", "Handoff:")])).toEqual([null, null]);
  expect(times([...first, at("t4", "Handoff:"), at("t5", "Handoff: c")])).toEqual(["c", "t5"]);
});

test("the answer to the commit message ask is not the report", () => {
  const entries = [
    assistant("Done.\nHandoff: REPORT"),
    { type: "custom_message", customType: COMMIT_ASK_TYPE, timestamp: "t" },
    assistant("feat: add x\n\nHandoff: COMMIT"),
  ];
  expect(summarize(entries).handoff).toBe("REPORT");
});

const scratch = mkdtempSync(join(tmpdir(), "factory-task-views-"));
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const HOUR_MS = 3_600_000;
const line = (text: string) => `${JSON.stringify(assistant(text))}\n`;

/** A session `id` without a task state, its file last changed at `changedAt`. */
function sessionAt(id: string, changedAt: Date) {
  const dir = join(scratch, id);
  const path = join(dir, `t_${id}.jsonl`);
  mkdirSync(dir);
  const write = (text: string) => {
    writeFileSync(path, line(text));
    utimesSync(path, changedAt, changedAt);
  };
  return { session: { dir, id }, path, write };
}

/** The last message `sessionSummary` answers in a process of its own, which holds no summary in memory. */
function lastMessageInNewProcess(session: { dir: string; id: string }): string {
  const script = `import { sessionSummary } from ${JSON.stringify(join(import.meta.dirname, "task-views.ts"))};
    console.log((await sessionSummary(${JSON.stringify(session)})).lastMessage);`;
  const { stdout, stderr, exitCode } = Bun.spawnSync([process.execPath, "-e", script], { env: { ...process.env, PI_CODING_AGENT_DIR: join(scratch, "agent") } });
  if (exitCode !== 0) throw new Error(stderr.toString());
  return stdout.toString().trim();
}

test("a session without a task state is answered from its stored summary only at rest and without engine threads", () => {
  const hourAgo = new Date(Date.now() - HOUR_MS);
  const cases = [
    { id: "at-rest", changedAt: hourAgo, hasThread: false, answered: "old" },
    { id: "being-written", changedAt: new Date(), hasThread: false, answered: "new" },
    { id: "engine-thread", changedAt: hourAgo, hasThread: true, answered: "new" },
  ];
  for (const { id, changedAt, hasThread, answered } of cases) {
    const { session, write } = sessionAt(id, changedAt);
    write("old");
    if (hasThread) writeFileSync(join(session.dir, "thread.json"), JSON.stringify({ [id]: ["engine-session"] }));
    lastMessageInNewProcess(session);
    // The same size and mtime: only a process that parses the file sees the new text.
    write("new");
    expect([id, lastMessageInNewProcess(session)]).toEqual([id, answered]);
  }
});

test("a summary stored before the session got an engine thread is not answered", () => {
  const { session, write } = sessionAt("thread-later", new Date(Date.now() - HOUR_MS));
  write("old");
  lastMessageInNewProcess(session);
  writeFileSync(join(session.dir, "thread.json"), JSON.stringify({ [session.id]: ["engine-session"] }));
  write("new");
  expect(lastMessageInNewProcess(session)).toBe("new");
});

test("a stored summary is not answered once the session's file grew", () => {
  const { session, path, write } = sessionAt("grown", new Date(Date.now() - HOUR_MS));
  write("old");
  lastMessageInNewProcess(session);
  appendFileSync(path, line("added"));
  expect(lastMessageInNewProcess(session)).toBe("added");
});
