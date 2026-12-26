"""Helpers and fixtures some tests share, one module per package or part of the backend they need.

- A test imports only the modules it uses, so a change runs only the tests it can affect
- A fixture's function is named `<fixture>_fixture`: importing it registers the fixture without shadowing the parameter
  name. A test also imports the fixtures it requests indirectly
- A test that reaches the thread modules or a backend route imports the stubs of `threads`, which apply unasked
"""
