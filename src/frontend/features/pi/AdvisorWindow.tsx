"use client"

import { LaTeXMarkdown } from "@/components/content/LaTeXMarkdown"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import type { FactoryAdvisor } from "@/lib/domain/factory"

const NONE = "_none_"

function section(heading: string, entries: string[], separator: string): string {
  return `## ${heading}\n\n${entries.length ? entries.join(separator) : NONE}`
}

/** An advisor for its reader, as markdown: the contracts it wrote, the tasks it wrote, the questions it was asked with its answers. */
export function advisorDetail(advisor: FactoryAdvisor): string {
  const contracts = advisor.contracts.map(
    ({ name, op }) => `**${name}**\n\n\`\`\`json\n${JSON.stringify(op, null, 2)}\n\`\`\``,
  )
  const tasks = advisor.tasks.map(({ key, title }) => `- **${key}** ${title}`)
  const questions = advisor.questions.map(
    ({ task, question, answer }) =>
      `**← task ${task} asks**\n\n${question.trim()}\n\n**→ answer**\n\n${answer.trim() || "_none yet_"}`,
  )
  return [
    section("Contracts", contracts, "\n\n"),
    section("Tasks", tasks, "\n"),
    section("Questions", questions, "\n\n"),
  ].join("\n\n")
}

/** `advisorDetail` in a floating window; Escape and a click on the backdrop call `onClose`. */
export function AdvisorWindow({ advisor, onClose }: { advisor: FactoryAdvisor; onClose: () => void }) {
  return (
    <FloatingWindow onClose={onClose} label="Advisor" panelClassName="max-w-3xl">
      <header className="flex items-center gap-3 border-b border-divider/50 px-6 py-3 text-sm">
        <span className="font-medium text-ink">Advisor</span>
        <span className="min-w-0 flex-1 truncate text-ink-muted">{advisor.plan}</span>
      </header>
      <div className="min-h-0 flex-1 overflow-y-auto scrollbar-thin">
        <article className="px-10 py-8 text-sm leading-relaxed text-ink"><LaTeXMarkdown content={advisorDetail(advisor)} /></article>
      </div>
    </FloatingWindow>
  )
}
