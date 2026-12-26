import { expect, test } from "bun:test";
import { withPageAfterFailure } from "../../src/tools/failedBrowserCommand";

test("a long page keeps its start and its end, where dialogs stand, on whole lines", async () => {
  const lines = Array.from({ length: 1000 }, (_, index) => `- button "Row ${index}" [ref=e${index}]`);
  const text = await withPageAfterFailure("click", "not found", async () => lines.join("\n"));
  const shown = text.split("\n").filter((line) => line.startsWith("- "));
  expect(text.length).toBeLessThan(5_000);
  expect(shown[0]).toBe(lines[0]);
  expect(shown.at(-1)).toBe(lines.at(-1)!);
  expect(shown.every((line) => lines.includes(line))).toBe(true);
});
