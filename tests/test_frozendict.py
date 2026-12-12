import pickle
from collections.abc import MutableMapping

from cbrkit.helpers import frozendict


def test_frozendict() -> None:
    d = frozendict({"a": 1, "b": 2})

    assert d == {"b": 2, "a": 1}
    assert hash(d) == hash(frozendict(b=2, a=1))
    assert pickle.loads(pickle.dumps(d)) == d
    assert d | {"a": 3} == frozendict(a=3, b=2)
    assert not isinstance(d, MutableMapping)
    assert not hasattr(d, "__setitem__")


def test_frozendict_delegates_views_and_reflected_or() -> None:
    d = frozendict({"a": 1})

    assert d.get("a") == 1 and d.get("b", 0) == 0 and d.get("b") is None
    assert list(d.items()) == [("a", 1)]
    assert {"a": 0, "c": 3} | d == frozendict(a=1, c=3)
