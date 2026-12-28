/**
 * The command behind `scripts/machine-settings.sh`: prints this machine's effective settings or whether it is scarce.
 * A refused file or a wrong argument exits 2 with one line on stderr and nothing on stdout.
 */
// Runs without `node_modules`: import nothing that needs an installed package.
import { ENTRY_NAMES, isEntryName } from "./entries";
import { effectiveSettings, MachineFileError } from "./reader";
import { isMachineScarce } from "./scarcity";

const REFUSED = 2;
const USAGE = "usage: machine-settings.sh [--json | get <entry> | scarce]";

class UsageError extends Error {}

function answer(args: string[]): string {
  const [command, entry] = args;
  if (args.length === 0) return listing();
  if (args.length === 1 && command === "--json") return JSON.stringify(effectiveSettings());
  if (args.length === 2 && command === "get") return valueOf(entry);
  if (args.length === 1 && command === "scarce") return String(isMachineScarce());
  throw new UsageError(USAGE);
}

function listing(): string {
  const settings = effectiveSettings();
  return ENTRY_NAMES.map((name) => `${name}\t${settings[name].value ?? ""}\t${settings[name].source}`).join("\n");
}

function valueOf(entry: string): string {
  if (!isEntryName(entry)) throw new UsageError(`unknown entry ${entry}, expected one of ${ENTRY_NAMES.join(", ")}`);
  return String(effectiveSettings()[entry].value ?? "");
}

try {
  console.log(answer(process.argv.slice(2)));
} catch (error) {
  if (!(error instanceof MachineFileError || error instanceof UsageError)) throw error;
  console.error(error.message);
  process.exitCode = REFUSED;
}
