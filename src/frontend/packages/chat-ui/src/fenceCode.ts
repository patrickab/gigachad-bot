// Puts code into a Markdown fence that no backticks in the code can end early.

export function fenceCode(language: string, code: string): string {
  const longestRun = Math.max(2, ...(code.match(/`+/g) ?? []).map((run) => run.length))
  const fence = "`".repeat(longestRun + 1)
  return `${fence}${language}\n${code.replace(/\n$/, "")}\n${fence}`
}
