/** Turbopack loader: a stylesheet a Jupyter package imports as text (`?raw`) loads as a stylesheet of the page. */
module.exports = function stylesheetLoader() {
  const fileName = this.resourcePath.split(/[\\/]/).pop()
  return `import ${JSON.stringify(`./${fileName}`)}\nexport default ""`
}
