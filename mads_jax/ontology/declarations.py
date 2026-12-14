"""Tier declarations and the consistency rules between their fields.

Each tiered entry declares:

- ``Tier`` 0 to 3: identities, institutions, regularities, behaviour.
- ``Credential``: ``rank 1`` to ``rank 4`` plus a source, where rank 1 is a
  constitutive proof and rank 4 a fit within one sample.
- ``Placement``: hard-constraint, dated-rule, validation-target,
  swappable-closure or mechanism. In this package the placement follows from
  the kind of entry, so callers never type it.
- ``Ledger``: an ontology-ledger id ``OL-nnn`` or ``none: <reason>``.
- ``Validity``: for Tier 1, an ISO 8601 start date, an optional end date and a
  regime label.

Consistency rules, each reported as its own issue:

- Tier 0 needs credential rank 1 and placement hard-constraint.
- Tier 1 needs credential rank 2 or better, placement dated-rule and a validity.
- Tier 2 with placement mechanism needs a ledger id, which must resolve when a
  register is supplied.
- Rank 4 may never support a hard constraint or a dated rule.

Design choices enforced by ``checks.py``:

1. Prose fields (generative process, consequences) are required on mechanisms,
   where they carry the behavioural hypothesis, and recorded when given on
   conserved groups, institutions, regularities and observations. Claims carry a
   credential only.
2. Ledger ids are resolved when the caller supplies an external register; without
   one, unresolved ids are reported as warnings rather than errors.
3. A mechanism sits at Tier 2 or 3, and a regularity cannot rest on a rank-4
   credential.
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

TIERS = (0, 1, 2, 3)
PLACEMENTS = (
    "hard-constraint",
    "dated-rule",
    "validation-target",
    "swappable-closure",
    "mechanism",
)
GENERATIVE_PROCESS_MIN = 200  # minimum description length in characters
CONSEQUENCES_MIN = 100

_CREDENTIAL_RE = re.compile(r"^\s*rank\s+([1-4])\b\s*[:,-]?\s*(.*)$", re.IGNORECASE | re.DOTALL)
_LEDGER_RE = re.compile(r"^(OL-\d{3}|none:\s*\S.*)$", re.DOTALL)
# A calendar date only. date.fromisoformat alone also accepts week dates (2020-W11-2),
# ordinal dates (2020-077) and the basic form (20200317).
_CALENDAR_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass(frozen=True)
class Credential:
    """A rank on the credential ladder and the source that earns it."""

    rank: int
    source: str = ""

    @classmethod
    def parse(cls, text: str) -> Credential:
        """Read ``"rank N: source"``. Raises ValueError on any other shape."""
        m = _CREDENTIAL_RE.match(text)
        if m is None:
            raise ValueError(f"credential {text!r} is not of the form 'rank N: source'")
        return cls(rank=int(m.group(1)), source=m.group(2).strip())

    def __str__(self) -> str:
        return f"rank {self.rank}: {self.source}" if self.source else f"rank {self.rank}"


@dataclass(frozen=True)
class Validity:
    """The dates over which a Tier-1 fact holds, and the regime it belongs to."""

    start: str
    regime: str
    end: str | None = None

    def problems(self) -> list[str]:
        out: list[str] = []
        dates: list[_dt.date] = []
        for label, value in (("start", self.start), ("end", self.end)):
            if value is None:
                continue
            bad = f"validity {label} {value!r} is not an ISO 8601 calendar date (YYYY-MM-DD)"
            if not _CALENDAR_DATE_RE.match(value):
                out.append(bad)
                continue
            try:
                dates.append(_dt.date.fromisoformat(value))
            except ValueError:
                out.append(bad)
        if len(dates) == 2 and dates[1] < dates[0]:
            out.append(f"validity ends ({self.end}) before it starts ({self.start})")
        if not self.regime.strip():
            out.append("validity has an empty regime label")
        return out


@dataclass(frozen=True)
class Declaration:
    """The tier metadata every tiered entry carries."""

    tier: int
    credential: Credential
    placement: str
    ledger: str = "none: not recorded"
    generative_process: str = ""
    consequences: str = ""
    validity: Validity | None = None


def placement_for_tier(tier: int) -> str:
    """The default placement of an entry whose kind does not fix one."""
    return {0: "hard-constraint", 1: "dated-rule", 2: "validation-target"}.get(
        tier, "swappable-closure"
    )


def declaration_problems(
    d: Declaration,
    *,
    needs_prose: bool = False,
    register: frozenset[str] | None = None,
) -> list[str]:
    """Every rule the declaration breaks, as plain sentences. Empty means consistent."""
    out: list[str] = []
    if d.tier not in TIERS:
        out.append(f"tier {d.tier} is not one of 0, 1, 2, 3")
    if d.placement not in PLACEMENTS:
        out.append(f"placement {d.placement!r} is not one of {', '.join(PLACEMENTS)}")
    rank = d.credential.rank
    if rank not in (1, 2, 3, 4):
        out.append(f"credential rank {rank} is not 1 to 4")
    if rank >= 2 and not d.credential.source.strip():
        out.append(f"credential rank {rank} needs a source")
    if not _LEDGER_RE.match(d.ledger):
        out.append(f"ledger {d.ledger!r} is neither an id OL-nnn nor 'none: <reason>'")

    if d.tier == 0:
        if rank != 1:
            out.append(f"tier 0 needs credential rank 1, not rank {rank}")
        if d.placement != "hard-constraint":
            out.append(f"tier 0 needs placement hard-constraint, not {d.placement}")
    if d.tier == 1:
        if rank > 2:
            out.append(f"tier 1 needs credential rank 2 or better, not rank {rank}")
        if d.placement != "dated-rule":
            out.append(f"tier 1 needs placement dated-rule, not {d.placement}")
        if d.validity is None:
            out.append("tier 1 needs a validity: start date and regime")
    if d.validity is not None:
        out.extend(d.validity.problems())
    if d.tier == 2 and d.placement == "mechanism":
        if not d.ledger.startswith("OL-"):
            out.append("tier 2 placed as a mechanism needs a ledger id OL-nnn")
        elif register is not None and d.ledger not in register:
            out.append(f"ledger id {d.ledger} does not resolve in the supplied register")
    if rank == 4 and d.placement in ("hard-constraint", "dated-rule"):
        out.append(f"credential rank 4 cannot support placement {d.placement}")

    if needs_prose:
        if len(d.generative_process.strip()) < GENERATIVE_PROCESS_MIN:
            out.append(
                f"generative process has {len(d.generative_process.strip())} characters, "
                f"at least {GENERATIVE_PROCESS_MIN} are required"
            )
        if len(d.consequences.strip()) < CONSEQUENCES_MIN:
            out.append(
                f"consequences has {len(d.consequences.strip())} characters, "
                f"at least {CONSEQUENCES_MIN} are required"
            )
    return out


__all__ = [
    "CONSEQUENCES_MIN",
    "GENERATIVE_PROCESS_MIN",
    "PLACEMENTS",
    "TIERS",
    "Credential",
    "Declaration",
    "Validity",
    "declaration_problems",
    "placement_for_tier",
]
