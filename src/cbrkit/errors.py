"""Exceptions of cbrkit that tell a refused request apart from a failure.

The REST API, the MCP server, and the command line report `Refused` and `Conflict` to the client,
and every other exception as a failure without details,
so a bug in cbrkit or a dependency never passes for an invalid request and never leaks its message.
`Refused` is a request that is invalid for the case base or names an operation the specification does not enable,
`Conflict` a storage that holds other cases than those a mutation was planned on,
and `Unbound` a language model or embedder whose name `cbrkit.spec.bind` binds to no function,
so a `cbrkit.system.System` fails on construction.
Programming errors such as a wrong argument type keep the builtin exceptions.
"""

from ._shared.errors import Conflict, Error, MissingExtra, Refused, Unbound

__all__ = ["Conflict", "Error", "MissingExtra", "Refused", "Unbound"]
