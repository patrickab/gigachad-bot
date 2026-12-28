/** Turbopack loader: an svg imported by a Jupyter package loads as its markup, which JupyterLab's icons expect. */
module.exports = function svgMarkupLoader(source) {
  return `export default ${JSON.stringify(source)}`
}
