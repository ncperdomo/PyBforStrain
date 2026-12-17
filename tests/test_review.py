"""Changes requested in the upstream review."""
import json
import subprocess

import numpy as np

import bForStrain as bFS
import tools


def test_tools_principal_axes_match_eigendecomposition():
    rng = np.random.default_rng(3)
    Exx, Exy, Eyy = rng.normal(size=(3, 7, 11))
    e1, e2, _ = tools.principal_axes(Exx, Exy, Eyy)
    T = np.stack([np.stack([Exx, Exy], -1), np.stack([Exy, Eyy], -1)], -2)
    w = np.linalg.eigvalsh(T)                     # ascending
    np.testing.assert_allclose(e2, w[..., 0], atol=1e-12)
    np.testing.assert_allclose(e1, w[..., 1], atol=1e-12)


def test_compute_Eeig_removed():
    assert not hasattr(bFS.inversion_results, "compute_Eeig")


def test_notebooks_do_not_call_compute_Eeig():
    for nb in ("run.ipynb", "california_test.ipynb"):
        code = "".join("".join(c["source"]) for c in json.load(open(nb))["cells"])
        assert "compute_Eeig" not in code, nb


def test_superpowers_docs_ignored_and_untracked():
    assert "superpowers/" in open(".gitignore").read().split()
    tracked = subprocess.check_output(["git", "ls-files", "docs/superpowers"]).decode().split()
    assert tracked == []
