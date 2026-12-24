/**
 * Turbopack loader: a stylesheet a Jupyter package imports as text (`?raw`) loads as a stylesheet of the page, as
 * the package expects of its bundler, see next.config.mjs.
 */
module.exports = function stylesheetLoader() {
  const fileName = this.resourcePath.split(/[\\/]/).pop()
  return `import ${JSON.stringify(`./${fileName}`)}\nexport default ""`
}
