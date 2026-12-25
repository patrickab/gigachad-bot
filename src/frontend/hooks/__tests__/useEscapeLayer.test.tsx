import type { ReactNode } from "react"
import { render, renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { TabContext, type TabContextValue } from "@/contexts/TabContext"
import { useEscapeLayer, useEscapeWithin } from "@/hooks/useEscapeLayer"

const pressEscape = () => document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }))

describe("useEscapeLayer", () => {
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
    terminal.dataset.terminal = ""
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
    const tab = (isActive: boolean, isEditing: boolean) =>
      <TabContext.Provider value={{ isActive } as TabContextValue}><Window isEditing={isEditing} /></TabContext.Provider>
    const { rerender } = render(tab(true, false))
    for (const isActive of [true, false, true]) rerender(tab(isActive, true))

    pressEscape()
    expect(cancelForm).toHaveBeenCalledOnce()
    expect(closeWindow).not.toHaveBeenCalled()
  })

  it("gives Escape to the visible tab only, so a layer in a hidden tab stays out of the way", () => {
    const visibleClose = vi.fn()
    const hiddenClose = vi.fn()
    const inTab = (isActive: boolean) => function TabWrapper({ children }: { children: ReactNode }) {
      return <TabContext.Provider value={{ isActive } as TabContextValue}>{children}</TabContext.Provider>
    }
    const visible = renderHook(() => useEscapeLayer(visibleClose), { wrapper: inTab(true) })
    const hidden = renderHook(() => useEscapeLayer(hiddenClose), { wrapper: inTab(false) })

    pressEscape()
    expect(visibleClose).toHaveBeenCalledOnce()
    expect(hiddenClose).not.toHaveBeenCalled()
    visible.unmount()
    hidden.unmount()
  })
})
