// Turns the commands of `factory.yaml` (argv lists) into lines of text and back.
// Only quotes and backslashes work as in a shell, since the factory runs a command without one.

const PLAIN_WORD = /^[^\s'"\\]+$/

const isCommand = (value: unknown): value is (string | number)[] =>
  Array.isArray(value) && value.every((word) => typeof word === "string" || typeof word === "number")

/** One line per command; null for an argument that spans lines or a value that is no list of commands. */
export function commandLines(commands: unknown): string | null {
  if (!Array.isArray(commands) || !commands.every(isCommand)) return null
  const words = commands.map((argv) => argv.map(String))
  if (words.flat().some((word) => word.includes("\n"))) return null
  return words.map((argv) => argv.map(quoted).join(" ")).join("\n")
}

function quoted(word: string): string {
  return PLAIN_WORD.test(word) ? word : `'${word.replaceAll("'", `'\\''`)}'`
}

/** Leaves out empty lines; throws on a quote that is not closed. */
export function parseCommandLines(text: string): string[][] {
  return text.split("\n").map(wordsOf).filter((argv) => argv.length > 0)
}

function wordsOf(line: string): string[] {
  const words: string[] = []
  let word: string | null = null
  let quote: string | null = null
  for (let index = 0; index < line.length; index++) {
    const char = line[index]
    const isEscape = char === "\\" && quote !== "'" && index + 1 < line.length
    if (isEscape) word = (word ?? "") + line[++index]
    else if (quote !== null) {
      if (char === quote) quote = null
      else word += char
    } else if (char === "'" || char === '"') {
      quote = char
      word ??= ""
    } else if (/\s/.test(char)) {
      if (word !== null) words.push(word)
      word = null
    } else word = (word ?? "") + char
  }
  if (quote !== null) throw new Error(`A quote is not closed: ${line.trim()}`)
  return word === null ? words : [...words, word]
}
