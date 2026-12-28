// The systemd slice of agents' browsers, and the `systemd-run` options that limit one browser.

export const BROWSER_SLICE = "factory-browsers.slice";
/** Of one browser. */
export const BROWSER_CPU_QUOTA_PERCENT = 200;
/** The options of `systemd-run --user --scope` for a command that may start a browser. */
export const BROWSER_SCOPE_OPTIONS: readonly string[] = [
  // Without it systemd-run rewrites `${NAME}` and `$$` in text typed into a page.
  "--expand-environment=no",
  `--slice=${BROWSER_SLICE}`,
  `--property=CPUQuota=${BROWSER_CPU_QUOTA_PERCENT}%`,
];
