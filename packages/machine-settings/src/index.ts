/** This machine's settings for TypeScript: values, their sources, the error of a refused file and whether it is scarce. */
export type { MachineSettings, SettingSource } from "./entries";
export { MachineFileError, machineSettings, machineSettingSources } from "./reader";
export { isMachineScarce } from "./scarcity";
