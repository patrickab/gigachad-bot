/** What every contract of `agent-definitions/contracts` holds to, and how strictly a written and a stored value are read. */
import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { AGENT_CONTRACTS, checkWritten, PLANNER_DONE, readStored, SUBMIT_VERDICT, type AgentContract } from "agent-definitions/contracts";
import { nullable, obj, str, type Schema } from "harness-bridge/schema";

const CONTRACTS_DIR = dirname(fileURLToPath(import.meta.resolve("agent-definitions/contracts")));
const DONE = { summary: "one link less", proposals: [], goal_conflicts: [{ goals: ["a"], conflict: "they differ" }] };

type SchemaNode = { type?: string; description?: string; additionalProperties?: unknown; properties?: Record<string, SchemaNode>; items?: SchemaNode; anyOf?: SchemaNode[] };

/** The open objects and the fields without a description below `node`, by their place. */
function schemaFaults(node: SchemaNode, place: string): string[] {
  const isOpen = node.type === "object" && node.additionalProperties !== false;
  const fields = Object.entries(node.properties ?? {});
  const inner = [node.items ?? [], node.anyOf ?? []].flat();
  return [
    ...(isOpen ? [`${place} is open`] : []),
    ...fields.filter(([, field]) => !field.description?.trim()).map(([name]) => `${place}.${name} has no description`),
    ...fields.flatMap(([name, field]) => schemaFaults(field, `${place}.${name}`)),
    ...inner.flatMap((part) => schemaFaults(part, `${place}[]`)),
  ];
}

test("every contract is keyed by its name, is a closed object throughout and describes every field", () => {
  for (const [key, { name, description, schema }] of Object.entries(AGENT_CONTRACTS)) {
    expect(name).toBe(key);
    expect(description.trim()).not.toBe("");
    expect(schema).toMatchObject({ type: "object" });
    expect(schemaFaults(schema as SchemaNode, name)).toEqual([]);
  }
});

test.each([
  { at: "the top", value: { ...DONE, extra: 1 }, place: "extra" },
  { at: "a list's object", value: { ...DONE, goal_conflicts: [{ ...DONE.goal_conflicts[0], extra: 1 }] }, place: "goal_conflicts.0.extra" },
])("an unknown field at $at is refused by its place when written and dropped when stored", ({ value, place }) => {
  expect(checkWritten(PLANNER_DONE, value)).toEqual({ ok: false, fault: expect.stringContaining(place) });
  expect(readStored(PLANNER_DONE, value)).toEqual(DONE);
});

test("an unknown field of an object that may be null is dropped when stored", () => {
  const schema: Schema<{ point: { text: string } | null }> = obj({ point: nullable(obj({ text: str() })) });
  const contract: AgentContract<{ point: { text: string } | null }> = { name: "sample", description: "A sample", schema };
  expect(readStored(contract, { point: { text: "t", extra: 1 } })).toEqual({ point: { text: "t" } });
});

test("a stored verdict of the older form is read with its text as claim and an empty fix, and refused from an agent", () => {
  const place = { file: "a.ts", line: 3 };
  const older = { findings: [{ ...place, severity: "major", text: "x is wrong" }] };
  expect(readStored(SUBMIT_VERDICT, older)).toEqual({ findings: [{ ...place, severity: "high", claim: "x is wrong", fix: "" }] });
  expect(checkWritten(SUBMIT_VERDICT, older)).toEqual({ ok: false, fault: expect.stringContaining("findings.0") });
});

test("a stored verdict with the older names of severities is read with today's, and refused from an agent", () => {
  const finding = { file: "a.ts", line: 3, claim: "x is wrong", failing_scenario: "an empty x", fix: "fill x" };
  const older = { findings: ["blocker", "major", "minor"].map((severity) => ({ ...finding, severity })) };
  const read = readStored(SUBMIT_VERDICT, older);
  expect(read).toMatchObject({ findings: [finding, finding, finding] });
  expect(read.findings.map(({ severity }) => severity)).toEqual(["critical", "high", "medium"]);
  expect(checkWritten(SUBMIT_VERDICT, older)).toEqual({ ok: false, fault: expect.stringContaining("findings.0.severity") });
});

test("a stored value that does not fit the contract throws", () => {
  expect(() => readStored(PLANNER_DONE, { summary: "s" })).toThrow("proposals");
});

test("the contracts import harness-bridge/schema and their own files alone", () => {
  const sources = readdirSync(CONTRACTS_DIR).map((file) => readFileSync(join(CONTRACTS_DIR, file), "utf8"));
  const imported = new Bun.Transpiler({ loader: "ts" });
  const specifiers = sources.flatMap((source) => [...imported.scanImports(source).map(({ path }) => path), ...[...source.matchAll(/from "([^"]+)"/g)].map((match) => match[1]!)]);
  const foreign = specifiers.filter((specifier) => specifier !== "harness-bridge/schema" && !/^\.\/[^/]+$/.test(specifier));
  expect(specifiers).toContain("harness-bridge/schema");
  expect(foreign).toEqual([]);
});
