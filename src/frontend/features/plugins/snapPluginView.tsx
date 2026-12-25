"use client"

import { Blocks } from "lucide-react"
import { defineSnapView } from "@/components/ui/snap-view/defineSnapView"
import { LazyPluginTab } from "./LazyPlugin"

/** A plugin's page; its `path` is the plugin's name. */
export const pluginView = defineSnapView({
  kind: "plugin",
  noun: "plugin",
  icon: Blocks,
  useTitle: ({ path, title }) => title ?? path,
  render: ({ path, projectSlug, title }) => <div className="min-h-0 flex-1"><LazyPluginTab key={`${projectSlug}/${path}`} slug={projectSlug ?? ""} name={path} title={title ?? path} /></div>,
  tabItem: ({ path, projectSlug, title }) => ({ kind: "plugin", path, projectSlug, pluginTitle: title }),
  showsFile: false,
})
