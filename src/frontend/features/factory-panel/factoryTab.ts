// The factory panel's tab id, shared by the panel (./FactorySidebar) and its launcher (`features/pi/useThreadFactory`).
// On its own because the launcher loads the panel lazily: neither may import the other for it.

/** The panel's pinned tab in the file panel. */
export const FACTORY_TAB_ID = "factory"
