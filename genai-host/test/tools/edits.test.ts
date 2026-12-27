// The text edits agents send (src/tools/edits.ts).
import { expect, test } from "bun:test";
import { applyEdits, readEdits } from "../../src/tools/edits";

const SCRIPT = `def draw(col):
    for i in range(3):
        fig.add_trace(a, col=col)

draw(1)
fig.update_layout(height=760, width=1180)
draw(1)`;

const change = (old: string, replacement: string): string => applyEdits(SCRIPT, [{ old, new: replacement }]);
const refusal = (old: string, replacement = "x"): string => {
  try {
    change(old, replacement);
  } catch (error) {
    return (error as Error).message;
  }
  throw new Error("The edit was applied");
};

test("lines found under another indentation are replaced, the new ones indented alike", () => {
  const old = "for i in range(3):\n    fig.add_trace(a, col=col)";
  expect(change(old, "for i in range(9):\n\n    pass")).toBe(SCRIPT.replace(/    for i[^]*col=col\)/, "    for i in range(9):\n\n        pass"));
  expect(change("    draw = 1".replace("draw = 1", "fig.update_layout(height=760, width=1180)"), "    pass")).toContain("\npass\n");
});

test.each([
  ["a new line that cannot move left", "    fig.update_layout(height=760, width=1180)", "    a\nb"],
  ["lines whose indentation differs unevenly", "for i in range(3):\nfig.add_trace(a, col=col)", "x"],
  ["lines that occur twice", "  draw(1)", "x"],
  ["empty lines", "\n\n\n", "x"],
])("%s are refused instead of guessed", (_case, old, replacement) => {
  expect(refusal(old, replacement)).toContain("was not found");
});

test("a text that is not there is answered with the closest lines", () => {
  expect(refusal("fig.update_layout(height=770, width=1180)")).toContain("from line 6:\nfig.update_layout(height=760, width=1180)");
  expect(refusal("completely = different")).not.toContain("closest");
});

test("a text that occurs several times is answered with its lines", () => {
  expect(refusal("draw(1)")).toContain("occurs 2 times (lines 5, 7)");
  expect(() => applyEdits("a\n".repeat(8000), [{ old: "a", new: "b" }])).toThrow("occurs 8000 times (lines 1, 2, 3, 4, 5, ...)");
  expect(() => applyEdits("x\na\nb\na\nb\n", [{ old: "a\nb", new: "" }])).toThrow("occurs 2 times (lines 2, 4)");
});

test("a list passed as JSON text is read, other text is refused", () => {
  expect(readEdits('[{"old": "a", "new": "b"}]')).toEqual([{ old: "a", new: "b" }]);
  for (const wrong of ["a", "[]", '{"old": "a"}']) expect(() => readEdits(wrong)).toThrow("at least one");
});

test("the closest lines are not searched in a text so long that it would hold up the process", () => {
  const long = Array.from({ length: 8000 }, (_, line) => `<p>line ${line}</p>`).join("\n");
  const old = Array.from({ length: 250 }, (_, line) => `<p>lines ${line}</p>`).join("\n");
  expect(() => applyEdits(long, [{ old, new: "x" }])).toThrow(/was not found[^]*Nothing was changed\.$/);
});
