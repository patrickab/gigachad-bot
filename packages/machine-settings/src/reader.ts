/**
 * Reads the machine file and answers every entry's effective value and source.
 * - The file is read at every call, so a change acts at the next one; it is never written
 * - A file with any fault is refused whole: no caller works with half of it
 * - Works with `entries.ts`, which declares the entries; `command.ts` prints what this answers
 */
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { ENTRIES, ENTRY_NAMES, type EntryName, isEntryName, type MachineSettings, type SettingSource } from "./entries";

/** The machine file is refused; the message is one line that names the file and, if one is at fault, the entry. */
export class MachineFileError extends Error {
  override name = "MachineFileError";
}

export type EffectiveSetting = { value: MachineSettings[EntryName]; source: SettingSource };

export function machineSettings(): MachineSettings {
  const settings = effectiveSettings();
  return forEveryEntry((name) => settings[name].value) as MachineSettings;
}

export function machineSettingSources(): Record<EntryName, SettingSource> {
  const settings = effectiveSettings();
  return forEveryEntry((name) => settings[name].source);
}

/** Every entry with its value and source, in the order of their declaration. */
export function effectiveSettings(): Record<EntryName, EffectiveSetting> {
  const fileValues = readMachineFile(machineFilePath());
  return forEveryEntry((name) => {
    const fileValue = fileValues[name];
    if (fileValue !== undefined) return { value: fileValue, source: "file" };
    const { withoutIt } = ENTRIES[name];
    return { value: withoutIt.value(), source: withoutIt.source };
  });
}

function forEveryEntry<Answer>(answer: (name: EntryName) => Answer): Record<EntryName, Answer> {
  return Object.fromEntries(ENTRY_NAMES.map((name) => [name, answer(name)])) as Record<EntryName, Answer>;
}

function machineFilePath(): string {
  const { GIGACHAD_MACHINE_FILE, XDG_CONFIG_HOME, HOME } = process.env;
  if (GIGACHAD_MACHINE_FILE) return GIGACHAD_MACHINE_FILE;
  const configHome = XDG_CONFIG_HOME || join(HOME || homedir(), ".config");
  return join(configHome, "gigachad-bot", "machine.yaml");
}

/** The entries the file sets, all of them valid. */
function readMachineFile(path: string): Partial<MachineSettings> {
  const content = parseYaml(path, readIfExists(path)) ?? {};
  if (typeof content !== "object" || Array.isArray(content)) {
    throw new MachineFileError(`${path}: must be a YAML mapping of entries to values`);
  }
  for (const [name, value] of Object.entries(content)) {
    if (!isEntryName(name)) throw new MachineFileError(`${path}: ${name}: unknown entry, expected one of ${ENTRY_NAMES.join(", ")}`);
    const { kind } = ENTRIES[name];
    if (!kind.accepts(value)) throw new MachineFileError(`${path}: ${name}: must be ${kind.description}`);
  }
  return content;
}

function readIfExists(path: string): string {
  try {
    return readFileSync(path, "utf8");
  } catch (error) {
    const { code } = error as NodeJS.ErrnoException;
    if (code === "ENOENT") return "";
    throw new MachineFileError(`${path}: cannot be read (${code})`);
  }
}

function parseYaml(path: string, text: string): unknown {
  try {
    return Bun.YAML.parse(text);
  } catch (error) {
    throw new MachineFileError(`${path}: ${(error as Error).message}`);
  }
}
