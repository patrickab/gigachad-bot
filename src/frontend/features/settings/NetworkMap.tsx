// The gigachad network as a read-only map: this host in the middle, workhorses left of it, other hosts right of it.
// A card shows what its machine has free and is selected by pressing it; its line is dashed while the machine is not up.
"use client"

import { createContext, memo, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react"
import { Handle, Position, ReactFlow, getBezierPath, type Edge, type EdgeProps, type Node, type NodeProps, type ReactFlowInstance } from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import { Cpu, Maximize, Monitor, type LucideIcon } from "lucide-react"
import { MAX_ZOOM, MIN_ZOOM, zoomedAt } from "@/components/diagram/useSurfaceCamera"
import { IconButton } from "@/components/ui/IconButton"
import { StatusDot } from "@/components/ui/StatusDot"
import { useElementSize } from "@/hooks/useElementSize"
import { useWheelGestures } from "@/hooks/useWheelGestures"
import type { MachineStatus } from "@/lib/client"
import type { Point } from "@/lib/domain/edgeRouting"
import { cn } from "@/lib/utils"

export interface NetworkMachine {
  id: string
  name: string
  address: string | null
  role: "host" | "workhorse"
  isCurrent: boolean
  state: string
  tone: "idle" | "done" | "error"
  status: MachineStatus | undefined
}

type MachineNode = Node<{ machine: NetworkMachine; isSelected: boolean; isDimmed: boolean }, "machine">
type LinkEdge = Edge<{ isUp: boolean; isLit: boolean; isDimmed: boolean }, "link">

const CARD = { width: 232, height: 148 }
const COLUMN_GAP = 96
const ROW_GAP = 20
const FIT = { padding: "24px", maxZoom: 1 } as const

const SelectContext = createContext<(id: string) => void>(() => {})

function Meter({ label, used, text }: { label: string; used: number; text: string }) {
  const percent = Math.round(Math.min(1, Math.max(0, used)) * 100)
  return (
    <span className="flex items-center gap-2 text-[10px] leading-4 text-ink-subtle">
      <span className="w-10 shrink-0">{label}</span>
      <span className="h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-surface-elevated"><span className="block h-full rounded-full bg-ink-muted" style={{ width: `${percent}%` }} /></span>
      <span className="w-16 shrink-0 text-right tabular-nums">{text}</span>
    </span>
  )
}

function Load({ status }: { status: MachineStatus }) {
  const gigabytes = (mb: number) => Math.round(mb / 1024)
  const freeGpus = status.gpus.filter((gpu) => !gpu.reserved && gpu.busy_share < 0.95).length
  return (
    <span className="mt-auto flex w-full flex-col">
      <Meter label="Cores" used={1 - status.free_cores / status.cores} text={`${Math.round(status.free_cores)}/${status.cores} free`} />
      <Meter label="Memory" used={1 - status.memory_free_mb / status.memory_total_mb} text={`${gigabytes(status.memory_free_mb)} GB free`} />
      {status.gpus.length > 0 && (
        <span className="flex items-center gap-2 text-[10px] leading-4 text-ink-subtle">
          <span className="w-10 shrink-0">GPUs</span>
          <span className="flex min-w-0 flex-1 gap-1">
            {status.gpus.map((gpu) => (
              <span key={gpu.index} className={cn("h-2 max-w-6 flex-1 overflow-hidden rounded-sm", gpu.reserved ? "bg-ink-muted" : "bg-surface-elevated")}>
                {!gpu.reserved && <span className="block h-full bg-ink-muted" style={{ width: `${Math.round((1 - gpu.memory_free_mb / gpu.memory_total_mb) * 100)}%` }} />}
              </span>
            ))}
          </span>
          <span className="w-16 shrink-0 text-right tabular-nums">{freeGpus}/{status.gpus.length} free</span>
        </span>
      )}
    </span>
  )
}

const MachineCard = memo(function MachineCard({ data: { machine, isSelected, isDimmed } }: NodeProps<MachineNode>) {
  const onSelect = useContext(SelectContext)
  const Icon: LucideIcon = machine.role === "host" ? Monitor : Cpu
  const { status } = machine
  return (
    <div className={cn("h-full w-full rounded-lg border bg-card transition-opacity motion-reduce:transition-none", machine.isCurrent ? "border-ink-muted" : "border-divider", isSelected && "outline outline-2 outline-offset-2 outline-ink", isDimmed && "opacity-40")}>
      <Handle type="target" position={Position.Left} isConnectable={false} className="invisible" />
      <Handle type="source" position={Position.Right} isConnectable={false} className="invisible" />
      <button type="button" aria-pressed={isSelected} aria-label={`${machine.name}${machine.isCurrent ? " (current)" : ""} ${machine.address ?? ""}`.trim()} onClick={() => onSelect(machine.id)}
        className="pointer-events-auto flex h-full w-full flex-col items-start rounded-lg p-3 text-left transition-colors hover:bg-hover focus-visible:outline-2">
        <span className="flex w-full items-center gap-2 text-xs">
          <Icon aria-hidden className="h-3.5 w-3.5 shrink-0 text-ink-muted" />
          <span className="min-w-0 truncate font-medium text-ink">{machine.name}</span>
          {machine.isCurrent && <span className="shrink-0 text-ink-faint">(current)</span>}
        </span>
        {machine.address && <span className="w-full truncate pl-5.5 text-[10px] text-ink-faint">{machine.address}</span>}
        <span className="mt-1 flex w-full items-center gap-2 text-[11px] text-ink-subtle"><StatusDot tone={machine.tone} /><span className="line-clamp-2 min-w-0">{machine.state}</span></span>
        {status && status.cores > 0 && status.memory_total_mb > 0 && <Load status={status} />}
      </button>
    </div>
  )
})

const MachineLink = memo(function MachineLink({ data, ...ends }: EdgeProps<LinkEdge>) {
  const [path] = getBezierPath(ends)
  return (
    <g className={cn("transition-opacity motion-reduce:transition-none", data?.isLit ? "text-ink" : "text-ink-faint", data?.isDimmed && "opacity-30")}>
      <path d={path} fill="none" stroke="currentColor" strokeWidth={1.5} strokeDasharray={data?.isUp ? undefined : "4 5"} />
    </g>
  )
})

// Module-level so React Flow does not remount every card on each render.
const nodeTypes = { machine: MachineCard }
const edgeTypes = { link: MachineLink }

/** Columns of workhorses, this host and other hosts, each centred; an empty column takes no room. */
export function placeMachines(machines: readonly NetworkMachine[]): Map<string, { x: number; y: number }> {
  const columns = [
    machines.filter((machine) => machine.role === "workhorse"),
    machines.filter((machine) => machine.isCurrent),
    machines.filter((machine) => !machine.isCurrent && machine.role === "host"),
  ].filter((column) => column.length > 0)
  const step = CARD.height + ROW_GAP
  const tallest = Math.max(0, ...columns.map((column) => column.length))
  return new Map(columns.flatMap((column, columnIndex) => column.map((machine, row) => [machine.id, {
    x: columnIndex * (CARD.width + COLUMN_GAP),
    y: ((tallest - column.length) / 2 + row) * step,
  }] as const)))
}

export function NetworkMap({ machines, selectedId, onSelect }: {
  machines: readonly NetworkMachine[]
  selectedId: string | null
  onSelect: (id: string | null) => void
}) {
  const [flow, setFlow] = useState<ReactFlowInstance<MachineNode, LinkEdge> | null>(null)
  const boxRef = useRef<HTMLDivElement>(null)
  const { width, height } = useElementSize(boxRef)
  const current = machines.find((machine) => machine.isCurrent)

  const nodes = useMemo<MachineNode[]>(() => {
    const places = placeMachines(machines)
    return machines.map((machine) => ({
      id: machine.id, type: "machine", position: places.get(machine.id) ?? { x: 0, y: 0 }, ...CARD, measured: CARD,
      data: { machine, isSelected: machine.id === selectedId, isDimmed: selectedId !== null && machine.id !== selectedId && !machine.isCurrent && selectedId !== current?.id },
    }))
  }, [machines, selectedId, current?.id])
  const edges = useMemo<LinkEdge[]>(() => !current ? [] : machines.filter((machine) => !machine.isCurrent).map((machine) => ({
    id: machine.id, type: "link",
    ...(machine.role === "workhorse" ? { source: machine.id, target: current.id } : { source: current.id, target: machine.id }),
    data: { isUp: machine.tone === "done", isLit: machine.id === selectedId, isDimmed: selectedId !== null && machine.id !== selectedId && selectedId !== current.id },
  })), [machines, selectedId, current])

  const fit = useCallback(() => void flow?.fitView(FIT), [flow])
  // A machine that joined or left, or a box of another size, is framed again; new figures and a selection leave the view alone.
  const count = machines.length
  useEffect(() => { if (count > 0 && width > 0 && height > 0) fit() }, [fit, count, width, height])

  const panBy = useCallback((delta: Point) => {
    if (!flow) return
    const { x, y, zoom } = flow.getViewport()
    void flow.setViewport({ x: x - delta.x, y: y - delta.y, zoom })
  }, [flow])
  const zoomBy = useCallback((factor: number, anchor: Point) => {
    if (!flow) return
    const viewport = flow.getViewport()
    const zoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, viewport.zoom * factor))
    void flow.setViewport(zoomedAt(viewport, zoom, anchor))
  }, [flow])
  useWheelGestures(boxRef, { isEnabled: flow !== null, onPan: panBy, onZoom: zoomBy })

  return (
    <div ref={boxRef} role="group" aria-label="Network" className="relative h-full w-full">
      <SelectContext.Provider value={onSelect}>
        <ReactFlow<MachineNode, LinkEdge>
          nodes={nodes} edges={edges} nodeTypes={nodeTypes} edgeTypes={edgeTypes}
          onInit={setFlow} minZoom={MIN_ZOOM} maxZoom={MAX_ZOOM} onPaneClick={() => onSelect(null)}
          // The cards' own buttons take presses and keys; React Flow only pans and zooms
          nodesDraggable={false} nodesConnectable={false} nodesFocusable={false} edgesFocusable={false} elementsSelectable={false}
          disableKeyboardA11y deleteKeyCode={null} zoomOnDoubleClick={false} proOptions={{ hideAttribution: true }}
        />
      </SelectContext.Provider>
      <div className="absolute right-2 top-2"><IconButton icon={Maximize} label="Fit view" onClick={fit} /></div>
    </div>
  )
}
