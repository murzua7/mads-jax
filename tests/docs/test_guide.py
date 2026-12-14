"""The guide's first three code blocks run as written (coherence review, finding 9).

The fourth and fifth blocks show calls on names the guide does not define (a loss), so only
their names are checked, by ``.github/scripts/check_doc_names.py``.
"""

from __future__ import annotations

import re

import jax
from builders import REPO

from mads_jax.audit import ABSENT, PARTIAL, SATISFIED

jax.config.update("jax_enable_x64", True)
BLOCKS = re.findall(r"```python\n(.*?)```", (REPO / "docs/guide.md").read_text(), flags=re.S)


def test_the_guides_ontology_model_and_roll_run_as_written() -> None:
    namespace: dict = {}
    for block in BLOCKS[:3]:
        exec(compile(block, "docs/guide.md", "exec"), namespace)  # the guide's own code
    assert namespace["onto"].check() is not None  # passes: warnings only
    traj = namespace["traj"]
    assert traj.observations["prevalence"].shape == (40,)


def test_getting_started_runs_as_written_and_gives_what_it_says() -> None:
    text = (REPO / "docs/getting-started.md").read_text()
    namespace: dict = {}
    for block in re.findall(r"```python\n(.*?)```", text, flags=re.S):
        exec(compile(block, "docs/getting-started.md", "exec"), namespace)  # the page's own code
    assert namespace["onto"].check() == []
    values = namespace["model"].values({**namespace["fitted"], **namespace["held"]})
    assert abs(float(values["beta"]) - 0.5) < 1e-9
    assert abs(float(namespace["traj"].totals["group:population"][-1]) - 400.0) < 1e-9
    marks = (PARTIAL, ABSENT, ABSENT, ABSENT, PARTIAL, SATISFIED)
    row = " ".join(f"C{i} {m}" for i, m in enumerate(marks)) + "  (not a MADS)"
    assert namespace["report"].table_row() == row
