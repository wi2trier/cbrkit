"""Infrastructure that several libraries vendor as identical copies, free of any name of them.

An edit to one copy is copied verbatim to the others, so they stay identical.
Its modules import the standard library, anyio, pydantic, pyyaml, griffe lazily, and each other only.
"""
