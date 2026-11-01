"""FlexCode wrapper (dict in / dict out) used by the DCDL simulation study.

WHY THIS FILE WAS REWRITTEN (v2, 2026-11)
-----------------------------------------
The previous implementation called

    pred_i = mdl.predict(x_new=U[i:i+1, :], n_grid=len(grid))
    if isinstance(pred_i, (tuple, list)) and len(pred_i) == 2:
        pred_i = pred_i[1]          # "take pdf part"

but ``flexcode.FlexCodeModel.predict`` returns ``(cdes, z_grid)`` -- see
``site-packages/flexcode/core.py:155``:

    return cdes, make_grid(n_grid, self.z_min, self.z_max)

so element ``[1]`` is the *grid coordinates*, not the conditional density.
Every replication therefore evaluated the identity ramp ``r -> r`` (interpolated
on its own coordinates, i.e. ``np.interp(r, grid, grid) == r``) instead of the
fitted density.  Consequences, all reproduced in the saved results:

* ``ISE_FLEX`` was exactly 1.3064 in all 200 replications of every ``Linear``
  setting (the normalized ramp ``r / int_0.1^5 r dr`` does not depend on the
  training data at all);
* ``NLL_FLEX`` took only 2-5 distinct values over 200 replications, its
  variation coming only from ``z_max = max(train R)`` (points beyond the box
  were scored as ``log(1e-12)``) and from the truncation of the ramp;
* the fitted model was in fact never used, so two different training sets gave
  bit-identical metrics.

CHANGES IN v2
-------------
* correct ``(cdes, grid)`` unpacking, validated against the expected grid
  (falling back to shape checks for other flexcode versions);
* vectorised evaluation: ONE ``predict`` call for all test rows instead of
  ``n_test`` calls (500x fewer predict calls);
* ``regressor`` / ``regression_params`` / ``n_jobs`` arguments: flexcode does
  not forward ``**kwargs`` to the regressor class, so n_jobs is injected by
  subclassing (the default in flexcode is -1, which is slow and crashes inside
  restricted sandboxes);
* optional validation-based basis selection through ``FlexCodeModel.tune``
  (``validation_data=...``); without it all ``max_basis`` cosine terms are
  used, which is what the original code did;
* ``diagnostics`` counters reporting how many test points fell outside the
  estimated support ``[z_min, z_max]`` (their density is 0 -> ``log(eps)``);
* removed the duplicated ``flexcode`` definition and the ~400 lines of
  commented-out dead code that carried the same bug.

The public API is unchanged for the call sites in ``main_parallel.py``,
``main_paralleled.py``, ``main_cde.py``, ``FLEX_EXTRA.py`` and
``FlexCode_lin.py``::

    flex = flexcode1(train_data, z_min=0.0, z_max=np.max(R), max_basis=30)
    pdf  = flex["pdf_grid_from_test"](r_grid, test_data)   # (n_test, len(r_grid))
    logp = flex["logpdf_from_test"](test_data)             # (n_test,)
"""

from __future__ import annotations

import warnings

import numpy as np

try:
    from flexcode import FlexCodeModel
    from flexcode.regression_models import NN, Lasso, RandomForest, XGBoost
except Exception as exc:  # pragma: no cover - import guard
    raise ImportError("FlexCode is required: pip install flexcode") from exc


_REGRESSORS = {
    "lasso": Lasso,
    "nn": NN,
    "knn": NN,
    "randomforest": RandomForest,
    "rf": RandomForest,
    "xgboost": XGBoost,
    "xgb": XGBoost,
}


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def _get_A2(data: dict, idx=None) -> np.ndarray:
    """Return the treatment indicator as an (n, 2) matrix."""
    A = np.asarray(data["A"])
    if idx is not None:
        A = A[idx]

    if A.ndim == 1:
        A = A.astype(float)
        return np.concatenate([(1.0 - A).reshape(-1, 1), A.reshape(-1, 1)], axis=1)

    if A.ndim == 2 and A.shape[1] == 2:
        return A.astype(float)

    raise ValueError(f"Expected A shape (n,2) or (n,), got {A.shape}")


def _stack_U(data: dict, idx=None) -> np.ndarray:
    """Covariate matrix U = [A2, X] used by every competitor."""
    A2 = _get_A2(data, idx=idx)
    X = np.asarray(data["X"], dtype=float)
    if idx is not None:
        X = X[idx, :]
    return np.concatenate([A2, X], axis=1)


def _expected_grid(n_grid: int, z_min: float, z_max: float) -> np.ndarray:
    return np.linspace(float(z_min), float(z_max), int(n_grid))


def _is_grid_like(x, n_grid: int, expected: np.ndarray) -> bool:
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        return False
    if a.size != int(n_grid):
        return False
    return bool(np.allclose(a.reshape(-1), expected, rtol=1e-8, atol=1e-10))


def _density_matrix(pred, m: int, n_grid: int, expected: np.ndarray):
    """Split ``FlexCodeModel.predict`` output into ``(cdes (m, n_grid), grid (n_grid,))``.

    flexcode 0.2.2 returns ``(cdes, z_grid)`` (core.py:155).  Older/other
    versions returned the density alone, so both cases are handled; when a
    tuple is returned the grid is identified by comparing each element with the
    grid we know the estimator must have produced.
    """
    grid = None
    cand = pred

    if isinstance(pred, (tuple, list)) and len(pred) == 2:
        a, b = pred
        a_is_grid = _is_grid_like(a, n_grid, expected)
        b_is_grid = _is_grid_like(b, n_grid, expected)
        if a_is_grid and b_is_grid:
            raise ValueError(
                "FlexCodeModel.predict returned two grid-like arrays; cannot tell the "
                f"density apart (shapes {np.shape(a)} and {np.shape(b)})."
            )
        if b_is_grid:                      # (cdes, grid)  <- flexcode >= 0.2
            cand, grid = a, b
        elif a_is_grid:                    # (grid, cdes)  <- assumed by the old code
            cand, grid = b, a
        else:                              # neither looks like the grid
            cand = a if np.shape(a) == (m, n_grid) else b

    mat = np.asarray(cand, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.shape != (m, n_grid) and mat.shape == (n_grid, m):
        mat = mat.T
    if mat.shape != (m, n_grid):
        raise ValueError(
            f"FlexCodeModel.predict returned densities of shape {mat.shape}, expected {(m, n_grid)}."
        )

    if grid is None:
        grid = expected
    return mat, np.asarray(grid, dtype=float).reshape(-1)


def _regressor_with_n_jobs(base, n_jobs):
    """Subclass a flexcode regressor so that ``n_jobs`` reaches sklearn.

    ``FlexCodeModel.__init__`` calls ``model(max_basis, regression_params,
    custom_model)`` positionally (core.py:37), so there is no way to pass
    ``n_jobs`` through; flexcode then defaults to ``n_jobs=-1``.
    """
    n_jobs = int(n_jobs)

    class _WithNJobs(base):
        def __init__(self, max_basis, params, *args, **kwargs):
            kwargs["n_jobs"] = n_jobs
            super().__init__(max_basis, params, *args, **kwargs)

    _WithNJobs.__name__ = f"{base.__name__}_n_jobs{n_jobs}"
    _WithNJobs.__qualname__ = _WithNJobs.__name__
    return _WithNJobs


# ----------------------------------------------------------------------------
# main wrapper
# ----------------------------------------------------------------------------
def flexcode1(
    train_data: dict,
    z_min: float = None,
    z_max: float = None,
    max_basis: int = 30,
    regressor_factory=None,
    random_state: int = 0,
    *,
    regressor: str = "lasso",
    regression_params: dict = None,
    n_jobs: int = 1,
    validation_data: dict = None,
    n_dense: int = 1500,
):
    """Fit a FlexCode conditional density estimator on ``train_data``.

    Parameters
    ----------
    train_data : dict
        ``{"R": (n,), "A": (n, 2), "X": (n, d)}``.
    z_min, z_max : float, optional
        Support of the response.  Default to ``min(R)`` / ``max(R)``.
    max_basis : int
        Number of cosine basis functions.
    regressor : {"lasso", "nn", "randomforest", "xgboost"}
        Regression model for the basis coefficients (Lasso is the default and
        is deterministic; NN reproduces the simulation study of the FlexCode
        paper but gives very spiky densities with small ``k``).
    regression_params : dict, optional
        Passed to the flexcode regressor class (e.g. ``{"k": 10}`` for NN).
    n_jobs : int
        Threads/processes used by ``MultiOutputRegressor``; 1 avoids joblib's
        process startup overhead for these small problems.
    validation_data : dict, optional
        If given, ``FlexCodeModel.tune`` selects the basis terms that minimise
        the CDE loss on this set.  Otherwise all ``max_basis`` terms are used.
    n_dense : int
        Size of the internal dense grid on ``[z_min, z_max]`` used for the
        interpolation onto the evaluation grid.

    Returns
    -------
    dict with keys ``"model"``, ``"pdf_grid_from_test"``, ``"logpdf_from_test"``,
    ``"diagnostics"`` and ``"z_bounds"``.
    """
    U_train = _stack_U(train_data)
    z_train = np.asarray(train_data["R"], dtype=float).reshape(-1)

    if z_min is None:
        z_min = float(np.min(z_train))
    if z_max is None:
        z_max = float(np.max(z_train))
    z_min, z_max = float(z_min), float(z_max)
    if not z_max > z_min:
        raise ValueError(f"z_max ({z_max}) must be larger than z_min ({z_min}).")

    # The cosine basis lives on [z_min, z_max]: a training response outside that
    # interval is mapped to u outside [0, 1] and wrapped by cos(pi k u), i.e. the
    # observation is fitted at a meaningless location.  main_parallel.py passes
    # z_max = max(train R) while fitting on train + validation, so this happens
    # routinely; widen the support instead of silently corrupting those points.
    z_lo, z_hi = float(np.min(z_train)), float(np.max(z_train))
    if z_lo < z_min or z_hi > z_max:
        warnings.warn(
            f"training responses outside [z_min, z_max] = [{z_min:.6g}, {z_max:.6g}]; "
            f"widening the support to [{min(z_min, z_lo):.6g}, {max(z_max, z_hi):.6g}].",
            RuntimeWarning,
        )
        z_min, z_max = min(z_min, z_lo), max(z_max, z_hi)

    params = dict(regression_params or {})
    key = str(regressor).lower().strip()
    if "random_state" not in params and key in {"randomforest", "rf", "xgboost", "xgb"}:
        params["random_state"] = int(random_state)

    if regressor_factory is not None:
        model_cls = regressor_factory
    else:
        if key not in _REGRESSORS:
            raise ValueError(f"unknown regressor {regressor!r}; choose from {sorted(_REGRESSORS)}")
        model_cls = _regressor_with_n_jobs(_REGRESSORS[key], n_jobs)

    mdl = FlexCodeModel(
        model=model_cls,
        max_basis=int(max_basis),
        basis_system="cosine",
        z_min=z_min,
        z_max=z_max,
        regression_params=params,
        custom_model=None,
    )
    mdl.fit(x_train=U_train, z_train=z_train)

    if validation_data is not None:
        U_val = _stack_U(validation_data)
        z_val = np.asarray(validation_data["R"], dtype=float).reshape(-1)
        mdl.tune(x_validation=U_val, z_validation=z_val)
        if len(mdl.best_basis) == 0:
            warnings.warn(
                "FlexCodeModel.tune() selected no basis term; falling back to all bases.",
                RuntimeWarning,
            )
            mdl.best_basis = np.arange(int(max_basis))

    diagnostics = {"n_zero_density": 0, "n_points": 0}

    # ---- internal: conditional densities on the dense grid ----
    def _cdes(test_data: dict, idx=None, n_grid=None):
        U = _stack_U(test_data, idx=idx)
        m = U.shape[0]
        G = int(n_dense if n_grid is None else n_grid)
        expected = _expected_grid(G, z_min, z_max)
        pred = mdl.predict(x_new=U, n_grid=G)
        cdes, grid = _density_matrix(pred, m, G, expected)
        return cdes, grid, m

    # ---- public: densities on a user supplied grid ----
    def pdf_grid_from_test(r_grid: np.ndarray, test_data: dict, idx=None, dense_G: int = None) -> np.ndarray:
        """Conditional densities on ``r_grid`` for every row of ``test_data``.

        Output shape ``(n_test, len(r_grid))``; the density is zero outside the
        estimated support ``[z_min, z_max]``.
        """
        r_grid = np.asarray(r_grid, dtype=float).reshape(-1)
        cdes, grid, m = _cdes(test_data, idx=idx, n_grid=dense_G)
        out = np.empty((m, r_grid.size), dtype=float)
        for i in range(m):
            out[i, :] = np.interp(r_grid, grid, cdes[i], left=0.0, right=0.0)
        return out

    # ---- public: log density at the observed responses (NLL) ----
    def logpdf_from_test(test_data: dict, eps: float = 1e-12, idx=None, dense_G: int = None) -> np.ndarray:
        """``log f_hat(R_i | A_i, X_i)`` for every row of ``test_data``."""
        r = np.asarray(test_data["R"], dtype=float).reshape(-1)
        if idx is not None:
            r = r[idx]

        cdes, grid, m = _cdes(test_data, idx=idx, n_grid=dense_G)
        out = np.empty(m, dtype=float)
        n_zero = 0
        for i in range(m):
            p = float(np.interp(r[i], grid, cdes[i], left=0.0, right=0.0))
            if p <= 0.0:
                n_zero += 1
            out[i] = np.log(max(p, eps))

        diagnostics["n_zero_density"] += n_zero
        diagnostics["n_points"] += m
        return out

    return {
        "model": mdl,
        "pdf_grid_from_test": pdf_grid_from_test,
        "logpdf_from_test": logpdf_from_test,
        "diagnostics": diagnostics,
        "z_bounds": (z_min, z_max),
        "max_basis": int(max_basis),
        "regressor": key,
    }


# backwards-compatible alias (the old file defined a duplicated ``flexcode``)
flexcode = flexcode1


if __name__ == "__main__":
    from data_generator import gendata_Deep
    from L2_error import integrated_l2, normalize_pdf
    from seed import set_seed
    from true_pdf import true_pdf_grid_fn

    set_seed(349)
    train_data = gendata_Deep(n=500, corr=0.5)
    set_seed(4514)
    test_data = gendata_Deep(n=200, corr=0.5)

    r_grid = np.linspace(0.1, 5.0, 100)
    flex = flexcode1(train_data, z_min=0, z_max=np.max(train_data["R"]), max_basis=30)

    pdf_all = flex["pdf_grid_from_test"](r_grid, test_data)
    logp = flex["logpdf_from_test"](test_data)
    print("NLL:", -float(np.mean(logp)))
    print("pdf shape:", pdf_all.shape, "| logp shape:", logp.shape)

    A_test = np.asarray(test_data["A"])
    A_scalar = A_test[:, 1].astype(int) if A_test.ndim == 2 else A_test.astype(int)

    f_hat = normalize_pdf(np.asarray(pdf_all, dtype=float), r_grid)
    f_true = normalize_pdf(np.asarray(true_pdf_grid_fn(r_grid, A_scalar, test_data["X"], model="deep"), dtype=float), r_grid)
    print("ISE:", integrated_l2(f_hat, f_true, r_grid))
