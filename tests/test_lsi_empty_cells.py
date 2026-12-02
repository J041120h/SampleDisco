"""Regression test for the 0.10.1 fix: ATAC cells with no counts in the LSI peaks are dropped
before scglue.data.lsi, whose per-cell standardisation turned their all-zero rows into 0/0 = NaN
(or, for a cell among the first n_components + 10 rows, into standardised rounding noise; cell 5 here).
Synthetic data, CPU only. Run with `pytest tests/test_lsi_empty_cells.py`."""
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

scglue = pytest.importorskip("scglue")
from sampledisco.preparation.multi_omics_glue import _drop_cells_without_lsi_counts  # noqa: E402

# More cells than LSI peaks, as in real data, so randomized_svd does not transpose and its random
# test matrix (n_LSI_peaks x k) is the same with or without the empty cells.
N_CELLS, N_PEAKS, N_LSI_PEAKS, N_COMPS = 400, 3000, 300, 20
EMPTY = [5, 123, 377]


def _atac(empty=EMPTY, dtype=np.float32):
    rng = np.random.default_rng(0)
    group = rng.integers(0, 4, N_CELLS)
    p = np.full((N_CELLS, N_PEAKS), 0.03)
    for g in range(4):                                        # group-specific open peaks
        p[np.ix_(group == g, np.arange(g, N_PEAKS, 4))] = 0.09
    X = (rng.random((N_CELLS, N_PEAKS)) < p) * rng.integers(1, 4, (N_CELLS, N_PEAKS))
    lsi = np.zeros(N_PEAKS, dtype=bool)
    lsi[rng.choice(N_PEAKS, N_LSI_PEAKS, replace=False)] = True
    X[np.ix_(empty, lsi)] = 0                                 # counts only outside the LSI peaks
    X[np.ix_(empty, np.flatnonzero(~lsi)[:5])] = 2
    atac = ad.AnnData(sp.csr_matrix(X.astype(dtype)),
                      obs=pd.DataFrame(index=[f"cell{i}" for i in range(N_CELLS)]),
                      var=pd.DataFrame({"highly_variable": lsi},
                                       index=[f"chr1:{10 * i}-{10 * i + 5}" for i in range(N_PEAKS)]))
    assert (np.asarray(atac.X[:, lsi].sum(axis=0)).ravel() > 0).all()   # finite idf
    return atac


def _lsi(atac):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 1/0 and 0/0 from empty rows
        scglue.data.lsi(atac, n_components=N_COMPS)
    return atac.obsm["X_lsi"]


def test_drops_exactly_the_cells_without_lsi_counts():
    atac = _atac()
    with pytest.warns(UserWarning, match=f"Dropping 3 of {N_CELLS} ATAC cells .* {N_LSI_PEAKS} LSI peaks"):
        kept = _drop_cells_without_lsi_counts(atac)
    assert list(kept.obs_names) == list(atac.obs_names.delete(EMPTY))
    assert np.isfinite(_lsi(kept)).all()


def test_kept_cells_lsi_matches_lsi_with_empty_cells_present():
    # Dropping rows only rescales idf by a constant (cancelled by the l1 row normalisation), and zero
    # rows add nothing to the SVD. float64, because in float32 the rounding of that rescaled idf is
    # amplified by the small spectral gaps of the trailing components (max |diff| ~1e-3 here).
    full = _atac(dtype=np.float64)
    ref = np.delete(_lsi(full.copy()), EMPTY, axis=0)
    with pytest.warns(UserWarning):
        X_lsi = _lsi(_drop_cells_without_lsi_counts(full))
    sign = np.sign((X_lsi * ref).sum(axis=0))
    np.testing.assert_allclose(X_lsi, ref * sign, rtol=0, atol=1e-8)


def test_no_empty_cells_returns_input_without_warning():
    atac = _atac(empty=[])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _drop_cells_without_lsi_counts(atac) is atac
