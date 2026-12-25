// What the details panel of the architecture diagram says about the selected element or connection.
// - Reads the graph of the open view alone: a connection the view does not show is not listed
// - Every other end is a button that hands its id to `onSelect`; the surface selects and reveals it
// - A connection only knows how many relationships of the model it stands for, the graph carries no more of them
// Mounted by ArchitectureDiagramSurface inside the shared DiagramDetails, keyed by the selected item.
import type { ReactNode } from "react"
import { ArrowLeft, ArrowRight, type LucideIcon } from "lucide-react"
import type { DiagramEdge, DiagramGraph, DiagramNode } from "./diagramGraph"

interface DetailsProps {
  graph: DiagramGraph
  onSelect: (elementId: string) => void
}

/** The title of an element in the graph; a dangling id stands for itself. */
export const titleOf = (graph: DiagramGraph, elementId: string) => graph.nodes.find((node) => node.id === elementId)?.title ?? elementId

/** An element's kind, full description and connections in both directions. */
export function ElementDetails({ element, graph, onSelect }: DetailsProps & { element: DiagramNode }) {
  const outgoing = graph.edges.filter((edge) => edge.source === element.id)
  const incoming = graph.edges.filter((edge) => edge.target === element.id)
  return (
    <DetailsText>
      <p className="text-ink-subtle">{element.kind}</p>
      {element.bullets.length > 0 && (
        <ul className="list-disc space-y-1 break-words pl-3.5 text-ink marker:text-ink-subtle">
          {element.bullets.map((bullet, index) => <li key={index}>{bullet}</li>)}
        </ul>
      )}
      {outgoing.length > 0 && (
        <Section title="Connects to">
          {outgoing.map((edge) => <ElementLink key={edge.id} icon={ArrowRight} title={titleOf(graph, edge.target)} label={edge.label} onClick={() => onSelect(edge.target)} />)}
        </Section>
      )}
      {incoming.length > 0 && (
        <Section title="Connected from">
          {incoming.map((edge) => <ElementLink key={edge.id} icon={ArrowLeft} title={titleOf(graph, edge.source)} label={edge.label} onClick={() => onSelect(edge.source)} />)}
        </Section>
      )}
    </DetailsText>
  )
}

/** A connection's label, its two ends and the relationships behind it. */
export function ConnectionDetails({ connection, graph, onSelect }: DetailsProps & { connection: DiagramEdge }) {
  const relationshipCount = connection.relations.length
  return (
    <DetailsText>
      {connection.label && <p className="break-words text-ink">{connection.label}</p>}
      <Section title="From">
        <ElementLink title={titleOf(graph, connection.source)} onClick={() => onSelect(connection.source)} />
      </Section>
      <Section title="To">
        <ElementLink title={titleOf(graph, connection.target)} onClick={() => onSelect(connection.target)} />
      </Section>
      {relationshipCount > 0 && <p className="text-ink-subtle">{relationshipCount === 1 ? "1 relationship" : `${relationshipCount} relationships`} in the model</p>}
    </DetailsText>
  )
}

function DetailsText({ children }: { children: ReactNode }) {
  return <div className="space-y-3 text-xs leading-5 text-ink-muted">{children}</div>
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h3 className="text-ink-subtle">{title}</h3>
      {children}
    </section>
  )
}

/** Leads to another element; its padding hangs outside the text column, so titles line up with the text around them. */
function ElementLink({ icon: Icon, title, label, onClick }: { icon?: LucideIcon; title: string; label?: string; onClick: () => void }) {
  return (
    <button type="button" onClick={onClick}
      className="-mx-2 flex min-h-7 w-[calc(100%+1rem)] items-start gap-2 rounded-md px-2 py-1 text-left transition-colors hover:bg-hover focus-visible:outline focus-visible:outline-1 focus-visible:-outline-offset-1 focus-visible:outline-ink-muted pointer-coarse:min-h-11 pointer-coarse:py-3">
      {Icon && <Icon aria-hidden className="mt-[3px] h-3.5 w-3.5 shrink-0 text-ink-subtle" />}
      <span className="min-w-0 flex-1 break-words text-ink">
        {title}
        {label && <span className="block text-ink-subtle">{label}</span>}
      </span>
    </button>
  )
}
