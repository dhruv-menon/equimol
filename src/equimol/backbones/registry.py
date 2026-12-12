# --------------------------------------------------------
#  █▀▀▀▀ ▄▀▀▀▄ █   █ ▀█▀ █▄ ▄█ ▄▀▀▀▄ █
#  █▀▀▀  █ ▀▄▀ █   █  █  █ ▀ █ █   █ █
#  ▀▀▀▀▀  ▀▀ ▀  ▀▀▀  ▀▀▀ ▀   ▀  ▀▀▀  ▀▀▀▀▀
#
# equimol: equivariant graph neural networks for molecules and proteins
# Author: Dhruv Menon
#
# Apache License 2.0. See LICENSE in the repo root.
# Copyright (c) 2026 Dhruv Menon
# --------------------------------------------------------

"""Name -> backbone class lookup, so any backbone can be built from a config.

@register("egnn")
class EGNN(Backbone): ...

backbone = build("egnn", in_dim=pipeline.node_dim, edge_dim=pipeline.edge_dim, hidden_dim=128)
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

from equimol.backbones.base import Backbone

_REGISTRY: dict[str, type[Backbone]] = {}


def register(name: str) -> Callable[[type[Backbone]], type[Backbone]]:
    """Class decorator that registers a concrete Backbone subclass under ``name``."""

    def decorator(cls: type[Backbone]) -> type[Backbone]:
        if not (isinstance(cls, type) and issubclass(cls, Backbone)):
            raise TypeError(f"@register({name!r}) expects a Backbone subclass, got {cls!r}")
        if inspect.isabstract(cls):
            raise TypeError(f"@register({name!r}): {cls.__name__} is abstract and can't be built")
        if name in _REGISTRY:
            raise ValueError(f"{name!r} is already registered to {_REGISTRY[name].__name__}")
        _REGISTRY[name] = cls
        return cls

    return decorator


def build(name: str, **config) -> Backbone:
    """Instantiate the backbone registered as ``name`` with ``config``."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown backbone {name!r}; available: {available()}")
    return _REGISTRY[name](**config)


def available() -> list[str]:
    """Return the registered names, sorted."""
    return sorted(_REGISTRY)
