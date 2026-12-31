// Escape goes to the one layer on top: of its key scope, and of the tab in front.
import type { ReactNode } from "react"
import { render, renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { KeyScope } from "@/contexts/KeyScope"
import { TabProvider, type Tab, type TabActions } from "@/contexts/TabContext"
import { useEscapeLayer, useEscapeWithin } from "@/hooks/useEscapeLayer"

const pressEscape = () => document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))

function InTab({ isActive, children }: { isActive: boolean; children: ReactNode }) {
  return <TabProvider tab={{} as Tab} isActive={isActive} actions={{} as TabActions}>{children}</TabProvider>
}

describe("useEscapeLayer", () => {
  it("never gives an Escape pressed in a key scope to a layer outside it, not even one activated later", () => {
    const closeDocument = vi.fn()
    const putPenAway = vi.fn()
    const Pen = ({ out }: { out: boolean }) => { useEscapeLayer(putPenAway, out); return <button>pill</button> }
    const scene = (out: boolean) => <KeyScope><Pen out={out} /></KeyScope>
    const { getByText, rerender } = render(scene(true))
    renderHook(() => useEscapeLayer(closeDocument))
    const pressInside = () => getByText("pill").dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))

    pressInside()
    expect(putPenAway).toHaveBeenCalledOnce()
    rerender(scene(false))
    pressInside()
    expect(putPenAway).toHaveBeenCalledOnce()
    expect(closeDocument).not.toHaveBeenCalled()

    pressEscape()
    expect(closeDocument).toHaveBeenCalledOnce()
  })

  it("never gives an Escape pressed outside to a layer in a key scope", () => {
    const stopTurn = vi.fn()
    const putLassoAway = vi.fn()
    const Lasso = () => { useEscapeLayer(putLassoAway); return null }
    const { getByText } = render(<><button onKeyDown={stopTurn}>composer</button><KeyScope><Lasso /></KeyScope></>)
    getByText("composer").focus()
    getByText("composer").dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))
    expect(putLassoAway).not.toHaveBeenCalled()
    expect(stopTurn).toHaveBeenCalledOnce()
  })

  it("gives Escape to the innermost active layer only, then to the outer one once it closes", () => {
    const below = vi.fn()
    document.addEventListener("keydown", below)
    const closeWindow = vi.fn()
    const cancelForm = vi.fn()
    renderHook(() => useEscapeLayer(closeWindow))
    const form = renderHook(({ editing }) => useEscapeLayer(cancelForm, editing), { initialProps: { editing: true } })

    pressEscape()
    expect(cancelForm).toHaveBeenCalledOnce()
    expect(closeWindow).not.toHaveBeenCalled()
    expect(below).not.toHaveBeenCalled()

    form.rerender({ editing: false })
    pressEscape()
    expect(closeWindow).toHaveBeenCalledOnce()
    expect(cancelForm).toHaveBeenCalledOnce()
    document.removeEventListener("keydown", below)
  })

  it("leaves Escape to a focused terminal, so vim can leave insert mode without closing the window", () => {
    const closeWindow = vi.fn()
    const layer = renderHook(() => useEscapeLayer(closeWindow))
    const terminal = document.createElement("div")
    terminal.dataset.ownsKeys = ""
    const terminalInput = document.body.appendChild(terminal).appendChild(document.createElement("textarea"))

    const escape = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true })
    terminalInput.dispatchEvent(escape)
    expect(closeWindow).not.toHaveBeenCalled()
    expect(escape.defaultPrevented).toBe(false)

    pressEscape()
    expect(closeWindow).toHaveBeenCalledOnce()
    terminal.remove()
    layer.unmount()
  })

  it("leaves Escape pressed inside a box to the box, unless a later layer takes it, and pressed outside to the layers beneath", () => {
    const closeWindow = vi.fn()
    const cancelForm = vi.fn()
    const closePanel = vi.fn()
    const box = document.body.appendChild(document.createElement("div"))
    const field = box.appendChild(document.createElement("input"))
    box.addEventListener("keydown", closePanel)
    const pressInBox = () => field.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))
    const calls = () => [closePanel, cancelForm, closeWindow].map((handler) => handler.mock.calls.length)
    renderHook(() => useEscapeLayer(closeWindow))
    const panel = renderHook(({ isOpen }) => useEscapeWithin({ current: box }, isOpen), { initialProps: { isOpen: true } })

    pressInBox()
    expect(calls()).toEqual([1, 0, 0])
    pressEscape()
    expect(calls()).toEqual([1, 0, 1])

    const form = renderHook(() => useEscapeLayer(cancelForm))
    pressInBox()
    expect(calls()).toEqual([1, 1, 1])
    form.unmount()

    panel.rerender({ isOpen: false })
    pressInBox()
    expect(calls()).toEqual([1, 1, 2])
    box.remove()
  })

  it("keeps the order of the layers when their tab was hidden in between", () => {
    const closeWindow = vi.fn()
    const cancelForm = vi.fn()
    function Form() {
      useEscapeLayer(cancelForm)
      return null
    }
    function Window({ isEditing }: { isEditing: boolean }) {
      useEscapeLayer(closeWindow)
      return isEditing && <Form />
    }
    const tab = (isActive: boolean, isEditing: boolean) => <InTab isActive={isActive}><Window isEditing={isEditing} /></InTab>
    const { rerender } = render(tab(true, false))
    for (const isActive of [true, false, true]) rerender(tab(isActive, true))

    pressEscape()
    expect(cancelForm).toHaveBeenCalledOnce()
    expect(closeWindow).not.toHaveBeenCalled()
  })

  it("gives Escape to the tab in front only, also after a switch of tabs", () => {
    const closeFirst = vi.fn()
    const closeSecond = vi.fn()
    function Layer({ close }: { close: () => void }) {
      useEscapeLayer(close)
      return null
    }
    const tabs = (front: "first" | "second") => <>
      <InTab isActive={front === "first"}><Layer close={closeFirst} /></InTab>
      <InTab isActive={front === "second"}><Layer close={closeSecond} /></InTab>
    </>
    const calls = () => [closeFirst.mock.calls.length, closeSecond.mock.calls.length]
    const { rerender } = render(tabs("first"))

    pressEscape()
    expect(calls()).toEqual([1, 0])
    rerender(tabs("second"))
    pressEscape()
    expect(calls()).toEqual([1, 1])
    rerender(tabs("first"))
    pressEscape()
    expect(calls()).toEqual([2, 1])
  })
})
