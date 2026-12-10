"""loop.dft_mode == "record_only": the AL loop records its DFT verdict and runs no DFT."""

from __future__ import annotations

import json
import socket
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from ase.build import bulk
from ase.io import write

from matsim_agents.execution.allocation import Allocation
from matsim_agents.workflows.active_learning.config import ALConfig
from matsim_agents.workflows.active_learning.loop import run_active_learning
from matsim_agents.workflows.active_learning.md_sampler import Candidate


def _cfg(tmp_path, dft_mode):
    structure = tmp_path / "seed.extxyz"
    write(structure, bulk("Si", "diamond", a=5.43))
    return structure, ALConfig.model_validate(
        {
            "random_seed": 0,
            "mlip": {
                "backend": "hydragnn",
                "logdir": str(tmp_path / "model"),
                "inference_head": "OMat24",
                "device": "cpu",
            },
            "md": {"seed_source": {"kind": "paths", "paths": [str(structure)]}},
            "acquisition": {"strategy": "random", "n_select": 2},
            "dft": {
                "backend": "qe",
                "qe": {
                    "pw_bin": "pw.x",
                    "pw_wrapper": "qe-wrapper.sh",
                    "pseudo_dir": str(tmp_path),
                },
            },
            "trainer": {"enabled": False},
            "resources": {
                "geometry": {"vendor": "cpu", "devices_per_node": 0, "cores_per_node": 1},
                "pools": {"dft": {"nodes": "all"}},
            },
            "loop": {"n_iterations": 3, "out_dir": str(tmp_path / "loop"), "dft_mode": dft_mode},
        }
    )


def test_record_only_writes_the_escalation_verdict_and_runs_no_dft(tmp_path):
    structure, cfg = _cfg(tmp_path, "record_only")
    atoms = bulk("Si", "diamond", a=5.43)
    candidates = [Candidate(f"c{k}", atoms.copy(), str(structure), k) for k in range(4)]
    chosen = candidates[:2]
    for c, u in zip(chosen, (0.9, 0.8), strict=True):
        c.uncertainty = u
    with (
        patch(
            "matsim_agents.workflows.active_learning.loop.resolve_seed_structures",
            return_value=[structure],
        ),
        patch(
            "matsim_agents.workflows.active_learning.surrogate.make_mlip_calculator",
            return_value=object(),
        ),
        patch(
            "matsim_agents.workflows.active_learning.loop.sample_md_candidates",
            return_value=candidates,
        ),
        patch(
            "matsim_agents.workflows.active_learning.labelling.select_candidates",
            return_value=(chosen, np.asarray([0.9, 0.8, 0.2, 0.1])),
        ),
        patch(
            "matsim_agents.workflows.active_learning.labelling.make_backend",
            return_value=SimpleNamespace(name="qe"),
        ),
        patch("matsim_agents.workflows.active_learning.labelling.run_dft_batch") as dft,
        patch(
            "matsim_agents.execution.allocation.discover_allocation",
            return_value=Allocation("local", (socket.gethostname(),)),
        ),
    ):
        run_active_learning(cfg)
    dft.assert_not_called()
    loop = tmp_path / "loop"
    record = json.loads((loop / "iteration_0000" / "dft_escalation.json").read_text())
    assert record["dft_mode"] == "record_only"
    assert record["n_escalate"] == 2
    assert [e["candidate_id"] for e in record["escalate"]] == ["c0", "c1"]
    assert [e["uncertainty_eV_per_A"] for e in record["escalate"]] == [0.9, 0.8]
    state = json.loads((loop / "iteration_0000" / "state.json").read_text())
    assert state["status"] == "complete"
    assert state["dft_escalation"]["n_escalate"] == 2
    assert state["n_dft_converged"] == 0
    assert not (loop / "iteration_0001").exists()
    assert not (loop / "dataset.extxyz").exists()


def test_dft_mode_is_validated(tmp_path):
    with pytest.raises(ValueError):
        _cfg(tmp_path, "skip")
