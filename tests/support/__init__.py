"""Helpers and fixtures that several test modules share.

- A fixture's function is named `<fixture>_fixture`, so that importing it does not shadow the parameter
- A test imports every fixture it requests, also indirectly, and no module it does not use: a change runs all tests that import it
- A test that reaches the thread modules or a backend route imports the stubs of `threads`, which apply unasked
"""
