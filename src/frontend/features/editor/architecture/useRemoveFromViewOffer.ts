// Removes elements from a saved view and offers to delete them from the model too.
import { useCallback, useState } from "react"
import type { ArchitectureOperation, ArchitectureView, ArchitectureWorkspace } from "@/lib/domain/architecture"
import { useIsOwnKeyTarget } from "@/contexts/KeyScope"
import { useEscapeLayer } from "@/hooks/useEscapeLayer"
import { useEventListener } from "@/hooks/useEventListener"
import { useResetOnChange } from "@/hooks/useResetOnChange"

/**
 * `removeFromView` leaves the elements in the model. `offeredElements` are then those to ask about until `answer` settles it;
 * Enter answers to delete them and Escape to keep them, wherever the focus is.
 */
export function useRemoveFromViewOffer({ run, view, workspace }: {
  run: (ops: ArchitectureOperation[]) => void
  view: ArchitectureView | null
  workspace: ArchitectureWorkspace | null
}) {
  const [offered, setOffered] = useState<string[]>([])
  const removeFromView = useCallback((elements: string[]) => {
    if (!view || elements.length === 0) return
    run([{ op: "removeFromView", view: view.id, elements }])
    setOffered(elements)
  }, [run, view])
  const offeredElements = workspace ? workspace.model.elements.filter((element) => offered.includes(element.id)) : []
  const answer = useCallback((remove: boolean) => {
    if (remove) run([{ op: "delete", elements: offered, relations: [] }])
    setOffered([])
  }, [run, offered])
  const isOwnKeyTarget = useIsOwnKeyTarget()
  useEventListener("window", "keydown", (event) => {
    if (event.key !== "Enter" || !isOwnKeyTarget(event.target)) return
    event.preventDefault()
    event.stopPropagation()
    answer(true)
  }, { active: offered.length > 0, capture: true })
  useEscapeLayer(() => answer(false), offered.length > 0)
  useResetOnChange(view?.id, () => setOffered([]))
  return { removeFromView, offeredElements, answer }
}
