/**
 * What TypeScript callers get of this machine's settings: the values, their sources and the error of a refused file.
 * `reader.ts` reads them, `entries.ts` declares them.
 */
export type { MachineSettings, SettingSource } from "./entries";
export { MachineFileError, machineSettings, machineSettingSources } from "./reader";
