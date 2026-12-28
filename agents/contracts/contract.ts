/**
 * What a contract of an agent's hand-over is and how a value is held against it: strictly when an agent wrote it
 * (`checkWritten`), tolerantly when it was stored or received (`readStored`).
 */
import { compile, type Schema } from "harness-bridge/schema";

export interface AgentContract<T> {
  /** Also the name of its tool. Unique, never reused with another meaning. */
  readonly name: string;
  /** What the hand-over is for and when to call it: the tool's description. */
  readonly description: string;
  /** Plain JSON Schema of type object, every object closed (additionalProperties: false); each field's description documents it. */
  readonly schema: Schema<T>;
  /** Rewrites a stored value of an older form into today's and returns any other as it is. Only `readStored` calls it. */
  readonly readOlderForm?: (stored: unknown) => unknown;
}

/** Strict: unknown fields are refused. `fault` names each place (`goal_conflicts.0.goals`) and what is wrong there. */
export function checkWritten<T>(contract: AgentContract<T>, value: unknown): { ok: true; value: T } | { ok: false; fault: string } {
  const result = compile(contract.schema).validate(value);
  if (result.ok) return { ok: true, value: value as T };
  const faults = result.errors.map(({ path, message }) => {
    const place = path === "" ? contract.name : path.slice(1).replaceAll("/", ".");
    return `${place}: ${message}`;
  });
  return { ok: false, fault: faults.join("; ") };
}

/** Tolerant: translates older forms and drops unknown fields. Throws when the rest does not fit the contract. */
export function readStored<T>(contract: AgentContract<T>, value: unknown): T {
  const current = contract.readOlderForm === undefined ? value : contract.readOlderForm(value);
  const result = checkWritten(contract, withoutUnknownFields(contract.schema, current));
  if (!result.ok) throw new Error(`the stored ${contract.name} does not fit its contract: ${result.fault}`);
  return result.value;
}

/** The keywords of a schema that lead to further objects. */
type SchemaParts = { properties?: Record<string, Schema>; items?: Schema; anyOf?: Schema[] };

function withoutUnknownFields(schema: Schema, value: unknown): unknown {
  const { properties, items, anyOf } = schema as SchemaParts;
  if (anyOf !== undefined) {
    const readings = anyOf.map((branch) => ({ branch, reading: withoutUnknownFields(branch, value) }));
    const fitting = readings.find(({ branch, reading }) => compile(branch).check(reading));
    return fitting === undefined ? value : fitting.reading;
  }
  if (items !== undefined && Array.isArray(value)) return value.map((item) => withoutUnknownFields(items, item));
  const isObject = typeof value === "object" && value !== null && !Array.isArray(value);
  if (properties === undefined || !isObject) return value;
  const knownFields = Object.entries(value).filter(([name]) => Object.hasOwn(properties, name));
  return Object.fromEntries(knownFields.map(([name, field]) => [name, withoutUnknownFields(properties[name]!, field)]));
}
