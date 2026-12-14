"""Reading a traced program (a jaxpr) for build-time confinement and hygiene checks.

The checks read the data flow of each phase from its jaxpr, not from Python hooks
(review change 7), which is sound under tracing:

- an array the phase closes over, or writes as a literal, appears as a constant of
  the jaxpr and is refused, so every number a phase uses is a declared read, a
  parameter, or a plain Python number;
- a host callback appears as a primitive and is refused;
- the declared reads that reach no output are found by walking the jaxpr backwards.

A Python branch on static configuration traces one path only, so the record holds
for one configuration. The model's hash includes the configuration for that reason.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from jax.extend.core import Literal

# Every primitive that runs host code. Debug printing is one of them, so debug output belongs
# outside phases, on the trajectory a roll returns.
REFUSED_PRIMITIVES = frozenset({"pure_callback", "io_callback", "debug_callback", "debug_print"})


def _sub_jaxprs(value: Any) -> list[Any]:
    """Jaxprs nested in an equation's parameters (jit, scan, cond, custom rules)."""
    found: list[Any] = []
    items = value if isinstance(value, list | tuple) else [value]
    for v in items:
        if hasattr(v, "eqns") and hasattr(v, "invars"):
            found.append(v)
        elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
            found.append(v.jaxpr)
    return found


def primitives(jaxpr: Any) -> set[str]:
    """Every primitive name used anywhere in the jaxpr, nested programs included."""
    names: set[str] = set()
    stack = [jaxpr]
    while stack:
        j = stack.pop()
        for eqn in j.eqns:
            names.add(eqn.primitive.name)
            for p in eqn.params.values():
                stack.extend(_sub_jaxprs(p))
    return names


def used_inputs(jaxpr: Any) -> list[bool]:
    """For each input of the jaxpr, whether any output depends on it.

    A nested program counts as using all its inputs when any of its outputs is used,
    so the answer errs towards 'used'.
    """
    live = {id(v) for v in jaxpr.outvars if not isinstance(v, Literal)}
    for eqn in reversed(jaxpr.eqns):
        if any(id(v) in live for v in eqn.outvars):
            live.update(id(v) for v in eqn.invars if not isinstance(v, Literal))
    return [id(v) in live for v in jaxpr.invars]


def _jaxpr_of(p: Any) -> Any:
    return p.jaxpr if hasattr(p, "jaxpr") and hasattr(p.jaxpr, "eqns") else p


def all_consts(closed: Any) -> list[Any]:
    """The constants of a closed jaxpr and of every closed jaxpr nested in it.

    A captured array inside a nested ``jax.jit`` is a constant of the inner program,
    not the outer one, so the outer constants alone miss it.
    """
    found = list(getattr(closed, "consts", []))
    stack = [_jaxpr_of(closed)]
    while stack:
        j = stack.pop()
        for eqn in j.eqns:
            for p in eqn.params.values():
                items = p if isinstance(p, list | tuple) else [p]
                for v in items:
                    if hasattr(v, "consts") and hasattr(v, "jaxpr"):
                        found.extend(v.consts)
                        stack.append(v.jaxpr)
                    elif hasattr(v, "eqns") and hasattr(v, "invars"):
                        stack.append(v)
    return found


Blocker = Callable[[Any], str | None]

#: what a blocker returns for an equation whose every output depends on its inputs, so that
#: ``forward`` passes straight through it without reading its inside
PASS = "\x00pass"


def forward(jaxpr: Any, reached_in: list[bool], blocker: Blocker) -> tuple[list[bool], set[str]]:
    """Which outputs a set of inputs reaches, and the blocking equations met on the way.

    An equation for which ``blocker`` returns a name stops propagation and records the
    name, and one for which it returns ``PASS`` reaches all its outputs unread.
    Propagation follows the data into nested programs: jit, custom derivative
    rules, scan (iterated to a fixed point through the carry), while loops and cond.
    A nested program of another kind counts as reaching all its outputs.
    """
    reached = {id(v) for v, r in zip(jaxpr.invars, reached_in, strict=True) if r}
    blocked: set[str] = set()
    for eqn in jaxpr.eqns:
        ins = [not isinstance(v, Literal) and id(v) in reached for v in eqn.invars]
        if not any(ins):
            continue
        name = blocker(eqn)
        if name == PASS:
            reached.update(id(v) for v in eqn.outvars)
            continue
        if name is not None:
            blocked.add(name)
            continue
        outs, inner = _through(eqn, ins, blocker)
        blocked |= inner
        reached.update(id(v) for v, o in zip(eqn.outvars, outs, strict=True) if o)
    out = [not isinstance(v, Literal) and id(v) in reached for v in jaxpr.outvars]
    return out, blocked


def _fixed_point(
    body: Any, start: list[bool], offset: int, blocker: Blocker
) -> tuple[list[bool], set[str]]:
    """Iterate a loop body until the reached carry stops growing. Carry inputs start at offset."""
    r = list(start)
    while True:
        outs, blocked = forward(body, r, blocker)
        new = list(r)
        for j, o in enumerate(outs[: len(r) - offset]):
            if o:
                new[offset + j] = True
        if new == r:
            return outs, blocked
        r = new


def _through(eqn: Any, ins: list[bool], blocker: Blocker) -> tuple[list[bool], set[str]]:
    name, params = eqn.primitive.name, eqn.params
    n_out = len(eqn.outvars)
    if name == "scan":
        counts = _scan_counts(params)
        if counts is None:  # an unknown layout: assume everything reaches everything
            return [True] * n_out, set()
        nc, ncar = counts
        outs, blocked = _fixed_point_scan(_jaxpr_of(params["jaxpr"]), ins, nc, ncar, blocker)
        return outs, blocked
    if name == "while":
        cn, bn = params["cond_nconsts"], params["body_nconsts"]
        body = _jaxpr_of(params["body_jaxpr"])
        start = list(ins[cn : cn + bn]) + list(ins[cn + bn :])
        outs, blocked = _fixed_point(body, start, bn, blocker)
        return outs, blocked
    if name == "cond":
        operands, union, blocked_all = ins[1:], [False] * n_out, set()
        for branch in params["branches"]:
            outs, blocked = forward(_jaxpr_of(branch), operands, blocker)
            union = [a or b for a, b in zip(union, outs, strict=True)]
            blocked_all |= blocked
        return ([True] * n_out if ins[0] else union), blocked_all
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        if key in params:
            sub = _jaxpr_of(params[key])
            if hasattr(sub, "invars") and len(sub.invars) == len(eqn.invars):
                return forward(sub, ins, blocker)
    return [True] * n_out, set()


def _scan_counts(params: Any) -> tuple[int, int] | None:
    """(number of constants, number of carried values) of a scan, across JAX versions.

    Older JAX records ``num_consts`` and ``num_carry``. JAX 0.12 records ``ft_in``, whose
    three groups are the constants, the carry and the scanned inputs.
    """
    if "num_consts" in params and "num_carry" in params:
        return int(params["num_consts"]), int(params["num_carry"])
    try:
        groups = params["ft_in"].elts
        return len(list(groups[0])), len(list(groups[1]))
    except (KeyError, AttributeError, TypeError, IndexError):
        return None


def _fixed_point_scan(
    body: Any, ins: list[bool], nc: int, ncar: int, blocker: Blocker
) -> tuple[list[bool], set[str]]:
    r = list(ins)
    while True:
        outs, blocked = forward(body, r, blocker)
        new = list(r)
        for j in range(ncar):
            if outs[j]:
                new[nc + j] = True
        if new == r:
            return outs, blocked
        r = new


__all__ = ["PASS", "REFUSED_PRIMITIVES", "all_consts", "forward", "primitives", "used_inputs"]
