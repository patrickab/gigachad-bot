/** The generated Python and TypeScript say what each schema form says, and a schema they cannot say fails with its place. */
import { expect, test } from "bun:test";
import { arr, bool, int, lit, map, nullable, num, obj, oneOf, opt, type Properties, recursive, type Schema, str, tuple, union, unknown } from "harness-bridge/schema";
import { joinSources, readModels, renderPython, renderTypeScript } from "./generate-models.ts";

type Schemas = Record<string, Schema>;
type Writes = Parameters<typeof renderPython>[1]["writes"];

/** The definitions of both languages, without header and imports. */
function generate(listed: Schemas, writes: Writes = "attribute names"): { python: string; typeScript: string } {
  const models = readModels(listed, "MODELS");
  const python = renderPython(models, { output: "models.py", holds: "Test models", sources: ["schemas.ts"], baseClass: "BaseClass", writes });
  const typeScript = renderTypeScript(models);
  return { python: python.slice(python.indexOf("import BaseClass") + "import BaseClass".length).trim(), typeScript: typeScript.slice(typeScript.indexOf("\n")).trim() };
}

const part = obj({ size: int() });
const level = oneOf(["low", "high"]);

test.each<[string, Properties[string], string, string]>([
  ["str", str({ minLength: 1, pattern: "^a" }), "value: str", "value: string;"],
  ["num", num({ minimum: 0 }), "value: float", "value: number;"],
  ["int", int(), "value: int", "value: number;"],
  ["bool", bool(), "value: bool", "value: boolean;"],
  ["lit", lit("done"), 'value: Literal["done"]', 'value: "done";'],
  ["lit of a boolean", lit(true), "value: Literal[True]", "value: true;"],
  ["oneOf", oneOf(["a", 2, null]), 'value: Literal["a", 2] | None', 'value: "a" | 2 | null;'],
  ["opt", opt(str()), "value: str | None = None", "value?: string;"],
  ["nullable", nullable(str()), "value: str | None", "value: string | null;"],
  ["opt of nullable", opt(nullable(str())), "value: str | None = None", "value?: string | null;"],
  ["arr", arr(nullable(int())), "value: list[int | None]", "value: (number | null)[];"],
  ["map", map(arr(str())), "value: dict[str, list[str]]", "value: { [key: string]: string[] };"],
  ["union", union([str(), arr(part)]), "value: str | list[Part]", "value: string | Part[];"],
  ["a listed object", part, "value: Part", "value: Part;"],
  ["a listed enum", nullable(level), "value: Level | None", "value: Level | null;"],
])("%s is the same type in both languages", (_, schema, pythonField, typeScriptField) => {
  const { python, typeScript } = generate({ Part: part, Level: level, Model: obj({ value: schema }) });

  expect(python).toEndWith(`class Model(BaseClass):\n    ${pythonField}`);
  expect(typeScript).toEndWith(`export type Model = {\n  ${typeScriptField}\n};`);
});

test("an object without fields, an enum and a union of objects are definitions of their own, after those they use", () => {
  const running = obj({ state: lit("running") });
  const { python, typeScript } = generate({ Review: union([running, part]), Running: running, Part: part, Level: level, Empty: obj({}) });

  expect(python.split("\n\n\n")).toEqual([
    'class Running(BaseClass):\n    state: Literal["running"]',
    "class Part(BaseClass):\n    size: int",
    "Review = Running | Part",
    'Level = Literal["low", "high"]',
    "class Empty(BaseClass):\n    pass",
  ]);
  expect(typeScript).toContain("export type Review = Running | Part;");
  expect(typeScript).toContain('export type Level = "low" | "high";');
  expect(typeScript).toContain("export type Empty = {};");
});

test("a recursive schema refers to itself by its listed name", () => {
  type Topic = { name: string; children: Topic[] };
  type Json = string | Json[];
  const topic = recursive<Topic>("topic", (self) => obj({ name: str(), children: arr(self) }));
  const json = recursive<Json>("json", (self) => union([str(), arr(self)]));
  const { python, typeScript } = generate({ TopicNode: topic, Json: json });

  expect(python).toBe("class TopicNode(BaseClass):\n    name: str\n    children: list[TopicNode]\n\n\ntype Json = str | list[Json]");
  expect(typeScript).toBe("export type TopicNode = {\n  name: string;\n  children: TopicNode[];\n};\n\nexport type Json = string | Json[];");
});

test("descriptions become docstrings and comments, that of a listed schema stands there alone", () => {
  const described = obj({ size: int({ description: "In bytes.\nNever 0." }) }, { description: 'A "part" */' });
  const { python, typeScript } = generate({ Part: described, Model: obj({ part: described }) });

  expect(python).toBe('class Part(BaseClass):\n    """A "part" */"""\n\n    # In bytes.\n    # Never 0.\n    size: int\n\n\nclass Model(BaseClass):\n    part: Part');
  expect(typeScript).toBe('/** A "part" *\\/ */\nexport type Part = {\n  /**\n   * In bytes.\n   * Never 0.\n   */\n  size: number;\n};\n\nexport type Model = {\n  part: Part;\n};');
});

test.each<[string, Writes, string]>([
  ["toldFiles", "attribute names", "told_files: str"],
  ["costUSD", "attribute names", 'cost_usd: str = Field(validation_alias="costUSD", serialization_alias="cost_usd")'],
  ["costUSD", "source names", 'cost_usd: str = Field(validation_alias="costUSD", serialization_alias="costUSD")'],
  ["from", "attribute names", 'from_: str = Field(validation_alias="from", serialization_alias="from")'],
  ["tasks.get", "source names", 'tasks_get: str = Field(validation_alias="tasks.get", serialization_alias="tasks.get")'],
])("the field %s keeps its source's name where Python cannot derive it (%s)", (name, writes, field) => {
  expect(generate({ Model: obj({ [name]: str() }) }, writes).python).toBe(`class Model(BaseClass):\n    ${field}`);
});

test.each<[string, Schemas, string]>([
  ["an unknown form", { Model: obj({ value: unknown() }) }, "MODELS.Model.value"],
  ["a tuple", { Model: obj({ value: arr(tuple([str()])) }) }, "MODELS.Model.value[]"],
  ["a fraction as fixed value", { Model: obj({ value: lit(0.5) }) }, "MODELS.Model.value"],
  ["an unlisted object", { Model: obj({ value: opt(arr(part)) }) }, "MODELS.Model.value[]"],
  ["an unlisted object in a union", { Model: obj({ value: union([str(), part]) }) }, "MODELS.Model.value(1)"],
  ["a copy of a listed object", { Part: part, Model: obj({ value: { ...part } }) }, "MODELS.Model.value"],
  ["an unlisted recursive schema", { Model: obj({ value: recursive<unknown>("Tree", (self) => arr(self)) }) }, "MODELS.Model.value[]"],
  ["a schema with two names", { Part: part, Piece: part }, "MODELS.Piece"],
  ["two fields of one Python name", { Model: obj({ toldFiles: str(), told_files: str() }) }, "Model.told_files"],
])("%s fails and names the place", (_, listed, place) => {
  expect(() => generate(listed)).toThrow(`${place}:`);
});

test("a name listed in two sources fails and names both", () => {
  const sources = [
    { path: "a.ts", models: { Part: part } },
    { path: "b.ts", models: { Part: level } },
  ];

  expect(() => joinSources(sources, new Map())).toThrow("b.ts: PYTHON_MODELS.Part is listed twice, first in a.ts");
});
