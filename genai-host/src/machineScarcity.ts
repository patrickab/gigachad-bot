/**
 * Whether this machine is scarce of CPU or memory, which ends what nobody uses early (thread browsers).
 * The rule is the one `src/lib/previews/app_slots.py` (`_is_scarce`) ends unused apps by: a load above the machine's cores, or
 * less available memory than `appStopBelowMb`; both numbers come from the machine file.
 */
import { readFileSync } from "node:fs";
import { loadavg } from "node:os";
import { machineSettings } from "machine-settings";

export type MachineLoad = { load: number; availableMb: number };

/** Throws `MachineFileError` on an invalid machine file. */
export function isMachineScarce({ load, availableMb }: MachineLoad = readLoad()): boolean {
  const { cores, appStopBelowMb } = machineSettings();
  return load > cores || availableMb < appStopBelowMb;
}

function readLoad(): MachineLoad {
  const availableKb = /^MemAvailable:\s+(\d+)/m.exec(readFileSync("/proc/meminfo", "utf8"))?.[1];
  return { load: loadavg()[0], availableMb: availableKb === undefined ? Infinity : Number(availableKb) / 1024 };
}
