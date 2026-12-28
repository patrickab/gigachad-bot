/** Says whether this machine is scarce of CPU or memory, the time to end what nobody uses. */
import { readFileSync } from "node:fs";
import { loadavg } from "node:os";
import { machineSettings } from "./reader";

export type MachineLoad = { load: number; availableMb: number };

/** Load above `cores` or available memory below `appStopBelowMb`; throws `MachineFileError` for a refused machine file. */
export function isMachineScarce({ load, availableMb }: MachineLoad = readLoad()): boolean {
  const { cores, appStopBelowMb } = machineSettings();
  return load > cores || availableMb < appStopBelowMb;
}

/** `Infinity` when `/proc/meminfo`'s text does not tell, so that unknown memory never counts as scarce. */
export function availableMemoryMb(meminfo: string): number {
  const availableKb = /^MemAvailable:\s+(\d+)/m.exec(meminfo)?.[1];
  return availableKb === undefined ? Infinity : Number(availableKb) / 1024;
}

function readLoad(): MachineLoad {
  return { load: loadavg()[0], availableMb: availableMemoryMb(readFileSync("/proc/meminfo", "utf8")) };
}
