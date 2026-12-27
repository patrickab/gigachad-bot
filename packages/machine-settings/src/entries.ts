/**
 * The one declaration of the machine file's entries: what each accepts and what it is when the file leaves it out.
 * - The order of `ENTRIES` is the order every listing prints
 * - Every reader (TypeScript, shell, Python) derives from it: an entry, a default or a rule is written nowhere else in code
 * - A new entry needs a value without the file, else machines without it would break
 */
import { cpus, hostname, totalmem } from "node:os";

export type SettingSource = "file" | "hardware" | "default" | "unset";

interface ValueKind<Value> {
  accepts(value: unknown): value is Value;
  /** Completes "<entry>: must be ...". */
  description: string;
}

interface Entry<Value, WithoutIt> {
  kind: ValueKind<Value>;
  withoutIt: { source: Exclude<SettingSource, "file">; value(): WithoutIt };
}

const DNS_LABEL_PATTERN = "[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?";
const MAX_DNS_NAME_LENGTH = 253;

const dnsLabel: ValueKind<string> = {
  accepts: (value) => isTextMatching(value, new RegExp(`^${DNS_LABEL_PATTERN}$`)),
  description: "text of a-z, 0-9 and inner hyphens, at most 63 characters",
};

const dnsName: ValueKind<string> = {
  accepts: (value): value is string =>
    isTextMatching(value, new RegExp(`^${DNS_LABEL_PATTERN}(?:\\.${DNS_LABEL_PATTERN})+$`)) &&
    value.length <= MAX_DNS_NAME_LENGTH,
  description: "a lower-case DNS name of at least two labels, such as example-1234.ts.net",
};

function isTextMatching(value: unknown, pattern: RegExp): value is string {
  return typeof value === "string" && pattern.test(value);
}

function integerFrom(minimum: number): ValueKind<number> {
  return {
    accepts: (value): value is number => Number.isSafeInteger(value) && (value as number) >= minimum,
    description: `an integer of at least ${minimum}`,
  };
}

function withDefault<Value>(kind: ValueKind<Value>, value: Value): Entry<Value, Value> {
  return { kind, withoutIt: { source: "default", value: () => value } };
}

function fromHardware<Value>(kind: ValueKind<Value>, value: () => Value): Entry<Value, Value> {
  return { kind, withoutIt: { source: "hardware", value } };
}

function optional<Value>(kind: ValueKind<Value>): Entry<Value, null> {
  return { kind, withoutIt: { source: "unset", value: () => null } };
}

const GIB = 2 ** 30;

/** The agent work folders a machine with this much memory keeps. */
export function agentSlotsByMemory(memoryBytes: number): number {
  if (memoryBytes >= 48 * GIB) return 40;
  if (memoryBytes >= 24 * GIB) return 10;
  return 2;
}

export const ENTRIES = {
  name: fromHardware(dnsLabel, () => hostname().split(".")[0].toLowerCase()),
  tailnet: optional(dnsName),
  // Not hardwareConcurrency or availableParallelism: both shrink with the reading process's CPU quota or affinity.
  cores: fromHardware(integerFrom(1), () => cpus().length),
  reserved: withDefault(integerFrom(0), 4),
  suiteCores: withDefault(integerFrom(1), 8),
  suites: withDefault(integerFrom(1), 2),
  agentSlots: fromHardware(integerFrom(1), () => agentSlotsByMemory(totalmem())),
  appStartMb: withDefault(integerFrom(1), 8000),
  appReserveMb: withDefault(integerFrom(0), 2000),
  appCompressBelowMb: withDefault(integerFrom(0), 12000),
  appStopBelowMb: withDefault(integerFrom(0), 5000),
  warmPreviews: withDefault(integerFrom(0), 2),
  perfDetailDays: withDefault(integerFrom(1), 90),
};

type ValueOf<Declared> = Declared extends Entry<infer Value, infer WithoutIt> ? Value | WithoutIt : never;

export type EntryName = keyof typeof ENTRIES;

/** The effective value of every entry. */
export type MachineSettings = { [Name in EntryName]: ValueOf<(typeof ENTRIES)[Name]> };

export const ENTRY_NAMES = Object.keys(ENTRIES) as EntryName[];

export const isEntryName = (name: string): name is EntryName => Object.hasOwn(ENTRIES, name);
