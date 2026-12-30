// Lets the user point at an element of a framed preview: the gate adds this script to the pages it serves into the app's frame.
// - Takes `gigachad.pick-start` and `gigachad.pick-stop` from the app, whose origins `isApp` knows (the gate writes it in)
// - Answers `gigachad.pick-ready`, then once `gigachad.picked` with the element, null when the user pressed Escape
;(() => {
  __IS_APP__
  const MAX_TEXT_CHARS = 200
  const MAX_COMPONENTS = 5
  const MAX_SELECTOR_DEPTH = 6

  let answer = null
  let outline = null

  const shortened = (text) => text.replace(/\s+/g, " ").trim().slice(0, MAX_TEXT_CHARS)

  function selectorStep(element) {
    const tag = element.localName
    const twins = [...(element.parentElement?.children ?? [])].filter((sibling) => sibling.localName === tag)
    return twins.length > 1 ? `${tag}:nth-of-type(${twins.indexOf(element) + 1})` : tag
  }

  /** The shortest path up that finds only `element`; from an id where one is on the way. */
  function selectorOf(element) {
    const steps = []
    for (let node = element; node && steps.length < MAX_SELECTOR_DEPTH; node = node.parentElement) {
      steps.unshift(node.id ? `#${CSS.escape(node.id)}` : selectorStep(node))
      const selector = steps.join(" > ")
      if (node.id || document.querySelectorAll(selector).length === 1) return selector
    }
    return steps.join(" > ")
  }

  /** The names of the React components around `element`, innermost first. A production build shortens them. */
  function componentsOf(element) {
    const fiberKey = Object.keys(element).find((key) => key.startsWith("__reactFiber$"))
    const names = new Set()
    for (let fiber = fiberKey && element[fiberKey]; fiber && names.size < MAX_COMPONENTS; fiber = fiber.return) {
      const type = fiber.type?.render ?? fiber.type?.type ?? fiber.type
      const name = typeof type === "function" ? type.displayName || type.name : ""
      if (name.length > 2) names.add(name)
    }
    return [...names]
  }

  function describe(element) {
    const { x, y, width, height } = element.getBoundingClientRect()
    return {
      page: location.pathname + location.search + location.hash,
      tag: element.localName,
      // What a field holds is left out: it may be a password
      label: shortened(element.getAttribute("aria-label") || element.getAttribute("title") || element.getAttribute("placeholder") || ""),
      text: shortened(element.innerText ?? ""),
      selector: selectorOf(element),
      components: componentsOf(element),
      box: [x, y, width, height].map(Math.round),
      viewport: [innerWidth, innerHeight],
    }
  }

  const swallow = (event) => {
    event.preventDefault()
    event.stopImmediatePropagation()
  }

  function follow(event) {
    const { x, y, width, height } = event.target.getBoundingClientRect()
    Object.assign(outline.style, { left: `${x}px`, top: `${y}px`, width: `${width}px`, height: `${height}px` })
  }

  function pick(event) {
    swallow(event)
    finish(describe(event.target))
  }

  function cancel(event) {
    if (event.key !== "Escape") return
    swallow(event)
    finish(null)
  }

  const listeners = {
    pointerover: follow, click: pick, keydown: cancel,
    pointerdown: swallow, pointerup: swallow, mousedown: swallow, mouseup: swallow,
  }

  function start(send) {
    stop()
    answer = send
    outline = document.createElement("div")
    outline.style.cssText = "position:fixed;z-index:2147483647;pointer-events:none;background:rgb(59 130 246 / .25)"
    document.documentElement.append(outline)
    for (const [type, listener] of Object.entries(listeners)) addEventListener(type, listener, true)
    send({ type: "gigachad.pick-ready" })
  }

  function stop() {
    for (const [type, listener] of Object.entries(listeners)) removeEventListener(type, listener, true)
    outline?.remove()
    answer = outline = null
  }

  function finish(element) {
    const send = answer
    stop()
    send({ type: "gigachad.picked", element })
  }

  addEventListener("message", ({ source, origin, data }) => {
    if (source !== parent || !isApp(origin)) return
    if (data?.type === "gigachad.pick-start") start((message) => parent.postMessage(message, origin))
    if (data?.type === "gigachad.pick-stop") stop()
  })
})()
