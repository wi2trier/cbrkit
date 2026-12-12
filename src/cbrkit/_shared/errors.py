"""Exceptions that tell a refused request apart from a failure.

Hosts report `Refused` and `Conflict` to the client, since a request caused them,
and every other exception as a failure without details,
so a bug never passes for an invalid request and never leaks its message.
Programming errors such as a wrong argument type keep the builtin exceptions.
"""

__all__ = ["Conflict", "Error", "MissingExtra", "Refused", "Unbound"]


class Error(Exception):
    """Base class of the errors that a request causes."""


class Refused(Error, ValueError):
    """A request that is invalid or that a policy or limit refuses."""


class Conflict(Error):
    """A store holds other entries than those a write was planned on, so nothing was written."""


class Unbound(Error, LookupError):
    """A function of the host that is referred to by name, but whose name is bound to no function."""


class MissingExtra(ModuleNotFoundError):
    """An optional dependency that is not installed, the message names the extra that installs it.

    It is a failure of the installation rather than of a request, so it is no `Error`.
    """
