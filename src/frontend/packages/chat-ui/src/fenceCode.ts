// Markdown code fences for the package's diagram blocks and the app's copy and quote code.
// - The fence must be longer than any backtick run in the code, or the block ends early

/** Fence `code` with a backtick run longer than any run inside it. */
export function fenceCode(language: string, code: string): string {
  const longestRun = Math.max(2, ...(code.match(/`+/g) ?? []).map((run) => run.length))
  const fence = "`".repeat(longestRun + 1)
  return `${fence}${language}\n${code.replace(/\n$/, "")}\n${fence}`
}
