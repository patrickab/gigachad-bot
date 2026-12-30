/**
 * Generates the Python models and the published TypeScript types from the schemas of the `answer-schemas.ts` files and
 * of the agents' contracts (contract generated-models), with the contracts' limits that clients check. `scripts/sync-factory-answers.sh` runs it; `--check` writes nothing, names each stale file and exits 1.
 * A schema it cannot say in both languages fails with the place of the schema, never with a loose type.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import type { Schema } from "harness-bridge/schema";

type Schemas = { readonly [name: string]: Schema };

interface PythonModule {
  output: string;
  /** What the module's docstring says it holds. */
  holds: string;
  /** Modules that export `PYTHON_MODELS`. */
  sources: string[];
  /** Class of `lib.foundation.upstream` every generated class extends. */
  baseClass: string;
  /** The field names `baseClass` writes: the attributes' or the source's. */
  writes: "attribute names" | "source names";
}

const CONTRACTS_SOURCE = "agents/contracts/index.ts";
/** Constants of the contracts that the published types' module holds too, as `answers.ts` cannot import the contracts. */
const PUBLISHED_CONSTANTS = ["COMMIT_TITLE_MAX_CHARS"];

/** A new source or output module is one entry here. */
const PYTHON_MODULES: PythonModule[] = [
  {
    output: "src/lib/factory_client/generated_models.py",
    holds: "What the agent factory answers and its agents hand over",
    sources: ["packages/agent-factory/src/answer-schemas.ts", CONTRACTS_SOURCE],
    baseClass: "AnswerModel",
    writes: "attribute names",
  },
  {
    output: "src/lib/model_access/generated_models.py",
    holds: "What genai-host answers",
    sources: ["genai-host/src/answer-schemas.ts"],
    baseClass: "ContractModel",
    writes: "source names",
  },
];
const PUBLISHED_TYPES_SOURCE = "packages/agent-factory/src/answer-schemas.ts";
const PUBLISHED_TYPES_OUTPUT = "packages/agent-factory/src/generated-answers.ts";
const SYNC_COMMAND = "scripts/sync-factory-answers.sh";

type Literal = string | number | boolean | null;
type Shape =
  | { kind: "string" | "number" | "integer" | "boolean" }
  | { kind: "literals"; values: readonly Literal[] }
  | { kind: "list"; item: Shape }
  | { kind: "map"; value: Shape }
  | { kind: "union"; members: Shape[] }
  | { kind: "model"; name: string };
interface Field {
  name: string;
  shape: Shape;
  isOptional: boolean;
  description: string;
}
/** A listed schema: an object with its fields, or a name for any other shape. */
type Model = { name: string; description: string } & ({ fields: Field[] } | { shape: Shape });

const NULL: Shape = { kind: "literals", values: [null] };
const PLAIN_KINDS = ["string", "number", "integer", "boolean"] as const;
const SHAPE_KEYWORDS = ["type", "const", "enum", "anyOf", "items", "properties", "required", "additionalProperties", "$id", "$ref"];
const ANNOTATIONS = ["title", "description", "examples", "deprecated", "default"];
/** Left out of the output: a reader is tolerant. */
const BOUNDS = ["minLength", "maxLength", "pattern", "format", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "minItems", "maxItems", "uniqueItems"];
const KNOWN_KEYWORDS = new Set([...SHAPE_KEYWORDS, ...ANNOTATIONS, ...BOUNDS]);
const MODEL_NAME = /^[A-Z][A-Za-z0-9]*$/;

const isSchema = (value: unknown): value is Schema => typeof value === "object" && value !== null;
const isNull = (schema: Schema): boolean => schema.type === "null";
const descriptionOf = (schema: Schema): string => ((schema.description as string | undefined) ?? "").trim();

function childrenOf(schema: Schema): Schema[] {
  const properties = Object.values((schema.properties ?? {}) as Schemas);
  const members = (schema.anyOf ?? []) as Schema[];
  return [...properties, ...members, schema.items, schema.additionalProperties].filter(isSchema);
}

/** The models of the schemas `listed`, each after those it uses, except where they use each other; `place` names the list in errors. */
export function readModels(listed: Schemas, place: string): Model[] {
  const names = namesOf(listed, place);
  const recursiveTargets = findRecursiveTargets(Object.values(listed));
  const models = new Map<string, Model>();
  const visited = new Set<string>();

  const visit = (name: string) => {
    if (visited.has(name)) return;
    visited.add(name);
    const model = readModel(name, listed[name]!);
    usedModels(model).forEach(visit);
    models.set(name, model);
  };

  function readModel(name: string, schema: Schema): Model {
    const modelPlace = `${place}.${name}`;
    const base = { name, description: descriptionOf(schema) };
    if (!isObject(schema)) return { ...base, shape: readShape(schema, modelPlace) };
    checkKeywords(schema, modelPlace);
    const required = (schema.required ?? []) as string[];
    const fields = Object.entries(schema.properties as Schemas).map(([field, property]) => ({
      name: field,
      shape: readUse(property, `${modelPlace}.${field}`),
      isOptional: !required.includes(field),
      description: unnamedDescriptions(property).join("\n"),
    }));
    return { ...base, fields };
  }

  /** The shape of a schema inside another one: a listed one is its name. */
  function readUse(schema: Schema, at: string): Shape {
    const name = nameOf(schema);
    if (name !== undefined) return { kind: "model", name };
    if (schema.$ref !== undefined) throw new Error(`${at}: the recursive schema ${JSON.stringify(schema.$ref)} needs a name, list it in ${place}`);
    if (isObject(schema)) throw new Error(`${at}: this object needs a name, list it in ${place}`);
    return readShape(schema, at);
  }

  function readShape(schema: Schema, at: string): Shape {
    checkKeywords(schema, at);
    if (Array.isArray(schema.anyOf)) return { kind: "union", members: schema.anyOf.map((member, index) => (isNull(member) ? NULL : readUse(member, `${at}(${index})`))) };
    if ("const" in schema) return readLiterals([schema.const], at);
    if (Array.isArray(schema.enum)) return readLiterals(schema.enum, at);
    if (schema.type === "array" && isSchema(schema.items)) return { kind: "list", item: readUse(schema.items, `${at}[]`) };
    if (schema.type === "object" && !schema.properties && isSchema(schema.additionalProperties)) return { kind: "map", value: readUse(schema.additionalProperties, `${at}{}`) };
    const plainKind = PLAIN_KINDS.find((kind) => kind === schema.type);
    if (plainKind !== undefined) return { kind: plainKind };
    throw new Error(`${at}: unknown schema form ${JSON.stringify(schema)}`);
  }

  const nameOf = (schema: Schema): string | undefined => names.get(recursiveTargets.get(schema) ?? schema);

  /** The descriptions a field's schema holds itself, not those of the listed schemas in it. */
  function unnamedDescriptions(schema: Schema): string[] {
    if (nameOf(schema) !== undefined) return [];
    return [descriptionOf(schema), ...childrenOf(schema).flatMap(unnamedDescriptions)].filter((description) => description !== "");
  }

  Object.keys(listed).forEach(visit);
  return [...models.values()];
}

const isObject = (schema: Schema): boolean => schema.type === "object" && isSchema(schema.properties) && !isSchema(schema.additionalProperties);

function checkKeywords(schema: Schema, at: string): void {
  const unknownKeyword = Object.keys(schema).find((keyword) => !KNOWN_KEYWORDS.has(keyword));
  if (unknownKeyword !== undefined) throw new Error(`${at}: unknown schema form, keyword ${JSON.stringify(unknownKeyword)}`);
}

function readLiterals(values: unknown[], at: string): Shape {
  const isLiteral = (value: unknown): value is Literal => value === null || ["string", "boolean"].includes(typeof value) || Number.isInteger(value);
  if (!values.every(isLiteral)) throw new Error(`${at}: a fixed value must be a string, whole number, boolean or null, got ${JSON.stringify(values)}`);
  return { kind: "literals", values };
}

function namesOf(listed: Schemas, place: string): Map<Schema, string> {
  const names = new Map<Schema, string>();
  for (const [name, schema] of Object.entries(listed)) {
    if (!MODEL_NAME.test(name)) throw new Error(`${place}.${name}: a name must be PascalCase`);
    if (names.has(schema)) throw new Error(`${place}.${name}: the same schema is listed as ${names.get(schema)} already`);
    names.set(schema, name);
  }
  return names;
}

/** For each reference a `recursive()` schema holds to itself: that schema. */
function findRecursiveTargets(schemas: Schema[]): Map<Schema, Schema> {
  const targets = new Map<Schema, Schema>();
  const visit = (schema: Schema, enclosing: Map<unknown, Schema>) => {
    const target = enclosing.get(schema.$ref);
    if (target !== undefined) targets.set(schema, target);
    const inside = schema.$id === undefined ? enclosing : new Map(enclosing).set(schema.$id, schema);
    for (const child of childrenOf(schema)) visit(child, inside);
  };
  for (const schema of schemas) visit(schema, new Map());
  return targets;
}

function usedModels(model: Model): string[] {
  const usedBy = (shape: Shape): string[] => {
    if (shape.kind === "model") return [shape.name];
    if (shape.kind === "list") return usedBy(shape.item);
    if (shape.kind === "map") return usedBy(shape.value);
    return shape.kind === "union" ? shape.members.flatMap(usedBy) : [];
  };
  return "fields" in model ? model.fields.flatMap(({ shape }) => usedBy(shape)) : usedBy(model.shape);
}

// Python

const PYTHON_PLAIN = { string: "str", number: "float", integer: "int", boolean: "bool" };
const PYTHON_KEYWORDS = "and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield";
/** Names a field would hide: the types the annotations use and what pydantic's `BaseModel` needs. */
const PYTHON_TAKEN_NAMES = "bool dict float int list str copy json model_config schema validate";
const PYTHON_RESERVED = new Set(`${PYTHON_KEYWORDS} ${PYTHON_TAKEN_NAMES}`.split(" "));
/** Source names the base class derives from the attribute; every other one is written beside its field. */
const DERIVED_SOURCE_NAME = /^[a-z]+([A-Z][a-z]+)*$/;

const asPython = (value: Literal): string => (value === true ? "True" : value === false ? "False" : JSON.stringify(value));

function pythonAlternatives(shape: Shape): string[] {
  switch (shape.kind) {
    case "model":
      return [shape.name];
    case "literals": {
      const values = shape.values.filter((value) => value !== null);
      const literal = values.length > 0 ? [`Literal[${values.map(asPython).join(", ")}]`] : [];
      return values.length < shape.values.length ? [...literal, "None"] : literal;
    }
    case "list":
      return [`list[${pythonType([shape.item])}]`];
    case "map":
      return [`dict[str, ${pythonType([shape.value])}]`];
    case "union":
      return shape.members.flatMap(pythonAlternatives);
    default:
      return [PYTHON_PLAIN[shape.kind]];
  }
}

function pythonType(shapes: Shape[]): string {
  const alternatives = new Set(shapes.flatMap(pythonAlternatives));
  const holdsNone = alternatives.delete("None");
  return [...alternatives, ...(holdsNone ? ["None"] : [])].join(" | ");
}

function snakeCase(name: string): string {
  const words = name.replace(/([a-z0-9])([A-Z])/g, "$1_$2").replace(/([A-Z])([A-Z][a-z])/g, "$1_$2");
  return words.replace(/[^A-Za-z0-9]+/g, "_").toLowerCase();
}

const pythonComment = (description: string, indent = ""): string[] =>
  description === "" ? [] : description.split("\n").map((line) => `${indent}# ${line}`.trimEnd());

function pythonDocstring(description: string): string[] {
  if (description === "") return [];
  const text = description.replaceAll("\\", "\\\\").replaceAll('"""', '\\"\\"\\"').replace(/"$/, '\\"');
  const lines = (text.includes("\n") ? `"""${text}\n"""` : `"""${text}"""`).split("\n");
  return lines.map((line) => `    ${line}`.trimEnd());
}

function pythonField(field: Field, place: string, writes: PythonModule["writes"]): { attribute: string; lines: string[] } {
  const snakeName = snakeCase(field.name);
  const attribute = PYTHON_RESERVED.has(snakeName) ? `${snakeName}_` : snakeName;
  if (!/^[a-z]/.test(attribute)) throw new Error(`${place}.${field.name}: Python has no field name for it, it must start with a letter`);
  const type = pythonType(field.isOptional ? [field.shape, NULL] : [field.shape]);
  const defaultValue = field.isOptional ? "None" : undefined;
  const isDerived = attribute === snakeName && DERIVED_SOURCE_NAME.test(field.name);
  const writtenName = writes === "source names" ? field.name : snakeName;
  const aliases = `validation_alias=${JSON.stringify(field.name)}, serialization_alias=${JSON.stringify(writtenName)}`;
  const fieldCall = `Field(${defaultValue === undefined ? "" : `default=${defaultValue}, `}${aliases})`;
  const assigned = isDerived ? defaultValue : fieldCall;
  const declaration = `    ${attribute}: ${type}${assigned === undefined ? "" : ` = ${assigned}`}`;
  return { attribute, lines: [...pythonComment(field.description, "    "), declaration] };
}

function pythonClass(model: Model & { fields: Field[] }, { baseClass, writes }: PythonModule): string {
  const docstring = pythonDocstring(model.description);
  const fields = model.fields.map((field) => ({ source: field.name, ...pythonField(field, model.name, writes) }));
  for (const [index, { attribute, source }] of fields.entries()) {
    const earlier = fields.slice(0, index).find((other) => other.attribute === attribute);
    if (earlier !== undefined) throw new Error(`${model.name}.${source}: Python names it ${attribute}, as ${model.name}.${earlier.source}`);
  }
  const separator = docstring.length > 0 && fields.length > 0 ? [""] : [];
  const body = [...docstring, ...separator, ...fields.flatMap(({ lines }) => lines)];
  return [`class ${model.name}(${baseClass}):`, ...(body.length > 0 ? body : ["    pass"])].join("\n");
}

/** `type` where the alias uses a model below it: Python then reads it only once that model exists. */
function pythonAlias(model: Model & { shape: Shape }, defined: Set<string>): string {
  const isReadLater = usedModels(model).some((name) => !defined.has(name));
  return [...pythonComment(model.description), `${isReadLater ? "type " : ""}${model.name} = ${pythonType([model.shape])}`].join("\n");
}

/** The source text of `module` with a class or alias per model. */
export function renderPython(models: Model[], module: PythonModule): string {
  const defined = new Set<string>();
  const definitions = models.map((model) => {
    const definition = "fields" in model ? pythonClass(model, module) : pythonAlias(model, defined);
    defined.add(model.name);
    return definition;
  });
  const code = definitions.join("\n\n\n");
  const header = [
    `"""${module.holds}.`,
    "",
    `Generated by ${SYNC_COMMAND} from ${module.sources.join(", ")}: do not edit, rerun the script.`,
    '"""',
    "# ruff: noqa",
    "",
    "from __future__ import annotations",
  ];
  const standardLibrary = code.includes("Literal[") ? ["", "from typing import Literal"] : [];
  const pydantic = code.includes(" = Field(") ? ["", "from pydantic import Field"] : [];
  const imports = [...header, ...standardLibrary, ...pydantic, "", `from lib.foundation.upstream import ${module.baseClass}`];
  return `${[imports.join("\n"), ...definitions].join("\n\n\n")}\n`;
}

// TypeScript

function typeScriptAlternatives(shape: Shape): string[] {
  switch (shape.kind) {
    case "model":
      return [shape.name];
    case "literals":
      return shape.values.map((value) => JSON.stringify(value));
    case "list": {
      const item = typeScriptType(shape.item);
      return [item.includes(" | ") ? `(${item})[]` : `${item}[]`];
    }
    case "map":
      return [`{ [key: string]: ${typeScriptType(shape.value)} }`];
    case "union":
      return shape.members.flatMap(typeScriptAlternatives);
    default:
      return [shape.kind === "integer" ? "number" : shape.kind];
  }
}

const typeScriptType = (shape: Shape): string => [...new Set(typeScriptAlternatives(shape))].join(" | ");

function typeScriptComment(description: string, indent = ""): string[] {
  if (description === "") return [];
  const lines = description.replaceAll("*/", "*\\/").split("\n");
  if (lines.length === 1) return [`${indent}/** ${lines[0]} */`];
  return [`${indent}/**`, ...lines.map((line) => `${indent} * ${line}`.trimEnd()), `${indent} */`];
}

function typeScriptField({ name, shape, isOptional, description }: Field): string[] {
  const key = /^[A-Za-z_$][\w$]*$/.test(name) ? name : JSON.stringify(name);
  return [...typeScriptComment(description, "  "), `  ${key}${isOptional ? "?" : ""}: ${typeScriptType(shape)};`];
}

function typeScriptModel(model: Model): string {
  const comment = typeScriptComment(model.description);
  if (!("fields" in model)) return [...comment, `export type ${model.name} = ${typeScriptType(model.shape)};`].join("\n");
  if (model.fields.length === 0) return [...comment, `export type ${model.name} = {};`].join("\n");
  return [...comment, `export type ${model.name} = {`, ...model.fields.flatMap(typeScriptField), "};"].join("\n");
}

/** The source text of the published types and constants: a module without imports. */
export function renderTypeScript(models: Model[], constants: Record<string, Literal> = {}): string {
  const header = `// Generated by ${SYNC_COMMAND} from ${PUBLISHED_TYPES_SOURCE}: do not edit, rerun the script.`;
  const declarations = Object.entries(constants).map(([name, value]) => `export const ${name} = ${JSON.stringify(value)};`);
  return `${[header, ...declarations, ...models.map(typeScriptModel)].join("\n\n")}\n`;
}

// The files of the checkout

/** One list out of the lists of several sources; `taken` holds the names seen so far with their source. */
export function joinSources(sources: { path: string; models: Schemas }[], taken: Map<string, string>): Schemas {
  const joined: Record<string, Schema> = {};
  for (const { path, models } of sources) {
    for (const [name, schema] of Object.entries(models)) {
      const earlier = taken.get(name);
      if (earlier !== undefined) throw new Error(`${path}: PYTHON_MODELS.${name} is listed twice, first in ${earlier}`);
      taken.set(name, path);
      joined[name] = schema;
    }
  }
  return joined;
}

/** The generated files, by path from the root of the checkout. */
async function generateFiles(checkout: string): Promise<Map<string, string>> {
  const files = new Map<string, string>();
  const taken = new Map<string, string>();
  for (const module of PYTHON_MODULES) {
    const sources = await Promise.all(module.sources.map(async (path) => ({ path, models: (await import(join(checkout, path))).PYTHON_MODELS as Schemas })));
    files.set(module.output, renderPython(readModels(joinSources(sources, taken), "PYTHON_MODELS"), module));
  }
  const { PUBLISHED_TYPES } = (await import(join(checkout, PUBLISHED_TYPES_SOURCE))) as { PUBLISHED_TYPES: Schemas };
  const contracts = (await import(join(checkout, CONTRACTS_SOURCE))) as Record<string, Literal>;
  const constants = Object.fromEntries(PUBLISHED_CONSTANTS.map((name) => [name, contracts[name]!]));
  return files.set(PUBLISHED_TYPES_OUTPUT, renderTypeScript(readModels(PUBLISHED_TYPES, "PUBLISHED_TYPES"), constants));
}

if (import.meta.main) {
  const checkout = join(import.meta.dir, "..", "..", "..");
  const files = await generateFiles(checkout);
  const isCurrent = ([path, content]: [string, string]): boolean => existsSync(join(checkout, path)) && readFileSync(join(checkout, path), "utf8") === content;
  const stale = [...files].filter((file) => !isCurrent(file));
  if (process.argv.includes("--check")) {
    for (const [path] of stale) console.log(`${path} is stale: run \`${SYNC_COMMAND}\` and commit it`);
    process.exitCode = stale.length > 0 ? 1 : 0;
  } else {
    for (const [path, content] of stale) writeFileSync(join(checkout, path), content);
  }
}
