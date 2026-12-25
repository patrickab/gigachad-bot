/** What `scrub` (`agent-view.ts`) leaves of paths and uuids in an agent's text, with paths kept and hidden. */
import { describe, expect, test } from "bun:test";
import { scrub } from "./agent-view.ts";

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
