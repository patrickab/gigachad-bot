// The package's one offset-cursor paging helper: page contents, the cursor that continues a page, and the rejection
// of a cursor that is no decimal offset or a limit that is no positive integer.
import { expect, test } from "bun:test";
import { EngineError, type Cursor } from "harness-bridge";

import { pageOf } from "../src/values";

const ITEMS = ["a", "b", "c", "d", "e"];

type PageCase = { name: string; cursor?: string; limit?: number; items: string[]; nextCursor: string | null };

test.each<PageCase>([
  { name: "no options answers every item", items: ITEMS, nextCursor: null },
  { name: "a limit answers that many items", limit: 2, items: ["a", "b"], nextCursor: "2" },
  { name: "a cursor continues behind the page", cursor: "2", limit: 2, items: ["c", "d"], nextCursor: "4" },
  { name: "the last page has no next cursor", cursor: "4", limit: 2, items: ["e"], nextCursor: null },
  { name: "a page ending on the last item neither", cursor: "3", limit: 2, items: ["d", "e"], nextCursor: null },
])("$name", ({ cursor, limit, items, nextCursor }) => {
  const page = pageOf(ITEMS, { cursor: cursor as Cursor | undefined, limit });
  expect(page.items).toEqual(items);
  expect(page.nextCursor as string | null).toBe(nextCursor);
});

test("paging by the next cursor answers every item exactly once", () => {
  const paged: string[] = [];
  let page = pageOf(ITEMS, { limit: 2 });
  paged.push(...page.items);
  while (page.nextCursor !== null) {
    page = pageOf(ITEMS, { cursor: page.nextCursor, limit: 2 });
    paged.push(...page.items);
  }
  expect(paged).toEqual(ITEMS);
});

test.each([
  { name: "a cursor that is no decimal offset", options: { cursor: "two" as Cursor } },
  { name: "a negative cursor", options: { cursor: "-1" as Cursor } },
  { name: "a zero limit", options: { limit: 0 } },
  { name: "a negative limit", options: { limit: -2 } },
  { name: "a fractional limit", options: { limit: 1.5 } },
])("$name rejects with invalid_input", ({ options }) => {
  const page = () => pageOf(ITEMS, options);
  expect(page).toThrow(EngineError);
  expect(page).toThrow(expect.objectContaining({ code: "invalid_input" }));
});
