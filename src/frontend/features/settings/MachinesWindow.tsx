// The gigachad network (`/api/machines`): the map of its machines, below it the settings of the selected one.
// - Every change saves the whole list at once; the window shows the change right away and falls back when the save fails
// - The machine gigachad runs on (no SSH address) keeps its role and cannot be removed, nor can one found on the tailnet
// - Host names repeat: a machine is known by `machineId`, the `id` the backend answers with
// - A machine without a task is never contacted
"use client"

import { useCallback, useEffect, useMemo, useState, type FormEvent } from "react"
import { Network, Plus, RefreshCw, X } from "lucide-react"
import { ErrorText } from "@/components/ui/ErrorText"
import { FloatingWindow } from "@/components/ui/FloatingWindow"
import { IconButton } from "@/components/ui/IconButton"
import { StyledSelect } from "@/components/ui/StyledSelect"
import { usePolling } from "@/hooks/usePolling"
import { fetchHosts, fetchMachines, fetchMachineStatuses, saveMachines, type HostChoice, type Machine, type MachineStatus } from "@/lib/client"
import { cn, describeError } from "@/lib/utils"
import { NetworkMap, type NetworkMachine } from "./NetworkMap"

type Task = Machine["tasks"][number]

const TASKS: { value: Task; label: string }[] = [
  { value: "gpu", label: "GPU" },
  { value: "cpu", label: "CPU" },
  { value: "ci", label: "Tests" },
]
const ROLES: { value: Machine["role"]; label: string }[] = [
  { value: "host", label: "Host" },
  { value: "workhorse", label: "Workhorse" },
]
const PREFERENCES: { value: Machine["preference"]; label: string }[] = [
  { value: "prefer", label: "Prefer" },
  { value: "normal", label: "Normal" },
  { value: "less", label: "Less often" },
  { value: "manual", label: "Only when named" },
]
const POLL_MS = 30_000
const INPUT_CLASS = "min-w-0 flex-1 rounded-md border border-divider bg-surface px-2 py-1.5 text-xs text-ink outline-none placeholder:text-ink-faint focus:border-divider-strong"

/** The backend's `Machine.id`. */
const machineId = ({ address, ssh, name }: Machine) => address ?? ssh ?? name

/** The machine as the map draws it: whether it takes work, else whether its gigachad answers. */
function mapMachine(machine: Machine, status: MachineStatus | undefined, host: HostChoice | undefined): NetworkMachine {
  const address = machine.address ?? machine.ssh ?? null
  const base = { id: machineId(machine), name: machine.name, address: address === machine.name ? null : address, role: machine.role, isCurrent: !machine.ssh, status }
  if (machine.tasks.length > 0) {
    if (!status) return { ...base, state: "Checking…", tone: "idle" }
    if (status.problem) return { ...base, state: status.problem, tone: "error" }
    return { ...base, state: status.reservations > 0 ? `${status.reservations} reserved` : "Ready", tone: "done" }
  }
  if (host?.origin) return { ...base, state: "gigachad runs, takes no tasks", tone: "done" }
  return { ...base, state: host && !host.is_current ? "gigachad does not answer" : "Takes no tasks", tone: "idle" }
}

function MachineSettings({ machine, onChange, onRemove }: {
  machine: Machine
  onChange: (change: Partial<Machine>) => void
  onRemove: () => void
}) {
  const isLocal = !machine.ssh
  const isRemovable = !isLocal && !machine.address
  const address = machine.address ?? machine.ssh
  const setRole = (role: string) => {
    const next = role as Machine["role"]
    onChange({ role: next, tasks: next === "host" ? machine.tasks : machine.tasks.filter((task) => task !== "ci") })
  }
  const toggle = (task: Task) =>
    onChange({ tasks: machine.tasks.includes(task) ? machine.tasks.filter((open) => open !== task) : [...machine.tasks, task] })
  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-t border-divider/50 px-4 py-3">
      <div className="min-w-56 flex-1">
        <p className="truncate text-xs font-medium text-ink">{machine.name}</p>
        {address && <p className="truncate text-[10px] text-ink-faint">{address}</p>}
      </div>
      <div className="flex items-center gap-1" role="group" aria-label={`Tasks of ${machine.name}`}>
        {TASKS.map(({ value, label }) => (
          <button
            key={value}
            type="button"
            aria-pressed={machine.tasks.includes(value)}
            disabled={value === "ci" && machine.role === "workhorse"}
            onClick={() => toggle(value)}
            className={cn(
              "rounded-full px-2.5 py-1 text-[11px] font-medium transition-colors focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:invisible",
              machine.tasks.includes(value) ? "bg-surface-elevated text-ink" : "text-ink-faint hover:bg-hover hover:text-ink",
            )}
          >
            {label}
          </button>
        ))}
      </div>
      <div className="w-32"><StyledSelect quiet ariaLabel={`Role of ${machine.name}`} options={ROLES} value={machine.role} onChange={setRole} disabled={isLocal} /></div>
      <div className="w-40"><StyledSelect quiet ariaLabel={`Preference of ${machine.name}`} options={PREFERENCES} value={machine.preference} onChange={(preference) => onChange({ preference: preference as Machine["preference"] })} /></div>
      <IconButton icon={X} label={`Remove ${machine.name}`} onClick={onRemove} disabled={!isRemovable} className={cn(!isRemovable && "invisible")} />
    </div>
  )
}

export function MachinesWindow({ onClose }: { onClose: () => void }) {
  const [machines, setMachines] = useState<Machine[] | null>(null)
  const [statuses, setStatuses] = useState<MachineStatus[]>([])
  const [hosts, setHosts] = useState<HostChoice[]>([])
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [error, setError] = useState("")
  const [name, setName] = useState("")
  const [ssh, setSsh] = useState("")

  const check = useCallback(async () => {
    try {
      const [nextStatuses, nextHosts] = await Promise.all([fetchMachineStatuses(), fetchHosts()])
      setStatuses(nextStatuses)
      setHosts(nextHosts)
    } catch (cause) {
      setError(describeError(cause))
    }
  }, [])

  useEffect(() => {
    fetchMachines().then(setMachines).catch((cause: unknown) => setError(describeError(cause)))
  }, [])
  usePolling(check, { intervalMs: POLL_MS })

  const save = async (next: Machine[]): Promise<boolean> => {
    const before = machines
    const isTaskAdded = next.some(({ tasks }, index) => tasks.length > (before?.[index]?.tasks.length ?? 0))
    setMachines(next)
    setError("")
    try {
      await saveMachines(next)
      if (isTaskAdded) void check()
      return true
    } catch (cause) {
      setMachines(before)
      setError(describeError(cause))
      return false
    }
  }

  const add = async (event: FormEvent) => {
    event.preventDefault()
    if (!machines || !ssh.trim()) return
    const added: Machine = { name: name.trim() || ssh.trim(), ssh: ssh.trim(), address: null, role: "workhorse", tasks: ["gpu", "cpu"], preference: "normal" }
    if (!await save([...machines, added])) return
    setName("")
    setSsh("")
  }

  const selected = machines?.find((machine) => machineId(machine) === selectedId)
  const mapMachines = useMemo(() => (machines ?? []).map((machine) => mapMachine(
    machine,
    statuses.find((status) => status.id === machineId(machine)),
    hosts.find((host) => host.address !== null && host.address === machine.address),
  )), [machines, statuses, hosts])

  return (
    <FloatingWindow onClose={onClose} label="gigachad network" panelClassName="h-auto max-w-5xl">
      <div className="flex items-center gap-2 border-b border-divider/50 px-4 py-3">
        <Network className="h-4 w-4 shrink-0 text-ink" />
        <span className="flex-1 text-sm font-medium text-ink">gigachad network</span>
        <IconButton icon={RefreshCw} label="Check machines again" onClick={() => void check()} />
      </div>
      <div className="h-[min(26rem,50vh)] shrink-0">
        <NetworkMap machines={mapMachines} selectedId={selected ? selectedId : null} onSelect={setSelectedId} />
      </div>
      {machines && selected && (
        <MachineSettings
          key={selectedId}
          machine={selected}
          onChange={(change) => void save(machines.map((other) => other === selected ? { ...selected, ...change } : other))}
          onRemove={() => void save(machines.filter((other) => other !== selected))}
        />
      )}
      <form onSubmit={(event) => void add(event)} className="flex items-center gap-2 border-t border-divider/50 px-4 py-3">
        <input value={ssh} onChange={(event) => setSsh(event.target.value)} aria-label="SSH address" placeholder="user@machine" spellCheck={false} className={INPUT_CLASS} />
        <input value={name} onChange={(event) => setName(event.target.value)} aria-label="Name" placeholder="Name" spellCheck={false} className={INPUT_CLASS} />
        <button type="submit" aria-label="Add machine" disabled={!machines || !ssh.trim()} className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md text-ink-subtle transition-colors hover:bg-hover hover:text-ink focus-visible:outline focus-visible:outline-1 focus-visible:outline-ink-muted disabled:pointer-events-none disabled:opacity-40">
          <Plus className="h-3.5 w-3.5" aria-hidden="true" />
        </button>
      </form>
      {error && <div className="px-4 pb-3"><ErrorText>{error}</ErrorText></div>}
    </FloatingWindow>
  )
}
