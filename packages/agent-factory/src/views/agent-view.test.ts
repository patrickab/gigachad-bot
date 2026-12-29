/** What an agent's text keeps of paths and uuids, and the way out its errors name (`agent-view.ts`). */
import { describe, expect, test } from "bun:test";
import { card } from "../base/card.ts";
import { agentError, scrub } from "./agent-view.ts";
import { lineNotice, notice, present, summaryNotice } from "./cards.ts";

const SESSION = "019a1b2c-2208-4461-87f9-2046f315cff7";
const SCOUT = "d3ebd927-52eb-4cbb-b62f-3f50949c11d2";
const REPORT = `state/scouts/session-${SESSION}/${SCOUT}/report.md`;

describe("scrub", () => {
  test("a kept path stays whole while a bare uuid beside it is shortened", () => {
    expect(scrub(`scout ${SCOUT} · report: /home/someone/${REPORT}, id=${SESSION}`, true)).toBe(`scout d3ebd927 · report: ~/${REPORT}, id=019a1b2c`);
    expect(scrub(`/var/${REPORT} ${SCOUT}`, true)).toBe(`/var/${REPORT} d3ebd927`);
  });

  test("a hidden path stays hidden and every uuid is shortened", () => {
    expect(scrub(`scout ${SCOUT} · report: /var/${REPORT}`)).toBe("scout d3ebd927 · report: <path>");
  });
});

describe("the text of a card", () => {
  test.each(["report", "log"])("keeps the uuids of its %s file whole and scrubs everything else", (label) => {
    const rows = [
      { label, text: `/var/${REPORT}` },
      { label: "path", text: `/var/worktrees/${SCOUT} ${SCOUT}` },
    ];

    const { text } = present(() => card("scout", "quiet", "scout reported", { rows }), "scout");

    expect(text).toContain(`${label}: /var/${REPORT}\n`);
    expect(text).toContain("path: <path> d3ebd927");
  });
});

describe("a notice whose card fails to build", () => {
  const failingBuild = () => {
    throw new Error("the round\nis missing");
  };
  const notices = { notice, summaryNotice, lineNotice };

  test.each([
    ["notice", "task"],
    ["notice", "wave"],
    ["summaryNotice", "wave"],
    ["lineNotice", "wave"],
  ] as const)("%s: card, text and brief name the error and the %s", (kind, subject) => {
    const { card, text, brief } = notices[kind](`${subject}:${SCOUT}:waiting_answer:1`, SESSION, "a coder asks", failingBuild);
    const told = `the card of ${subject} d3ebd927 could not be built: the round is missing`;

    expect(card).toMatchObject({ kind: subject, id: "d3ebd927", tone: "quiet", rows: [{ label: "error", text: told }] });
    expect(text).toContain(told);
    expect(brief).toContain(told);
  });

  test("a question's brief also says where the task is read", () => {
    const { brief } = notice(`task:${SCOUT}:waiting_answer:1`, SESSION, "a coder asks", failingBuild, { withText: true });

    expect(brief).toContain("details: tasks.get id=d3ebd927");
  });
});

describe("the way out of an error", () => {
  test.each([
    ["not_found", "no wave has this id", "`factory waves.list` in a shell"],
    ["not_found", "no task has this id", "`factory tasks.list` in a shell"],
    ["busy", "the task runs", "`factory tasks.wait` in a shell"],
    ["refused", "the wave landed", "`factory waves.get` in a shell"],
    ["refused", "the task is merged", "`factory tasks.get` in a shell"],
  ])("%s (%s) names a shell command", (code, message, command) => {
    expect(agentError({ code, message })).toContain(command);
  });
});
