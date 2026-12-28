"""Literature anchors with tolerances.  These are regression targets, not results."""

ANCHORS = {
    "surface_code_capacity_mwpm": {
        "value": 0.103,
        "tol": 0.005,
        "note": "decoder-limited; optimal RBIM ~10.9%",
    },
    "surface_code_capacity_optimal": {"value": 0.109, "tol": 0.005, "note": "Nishimori point"},
    "circuit_level_depol_range": {
        "low": 0.005,
        "high": 0.011,
        "note": "scheme-dependent; report as range",
    },
    "correlated_nn_exact": {"value": 0.030, "tol": 0.003},
    "correlated_nn_dem_mwpm": {"value": 0.024, "tol": 0.003},
    "correlated_nn_iid_decoder": {"value": 0.018, "tol": 0.003},
    "willow_d7_ler": {
        "value": 0.00143,
        "tol": 0.00003,
        "doi": "10.5281/zenodo.13273331",
        "licence": "CC-BY-4.0",
    },
    "willow_lambda": {"value": 2.14, "tol": 0.02, "doi": "10.5281/zenodo.13273331"},
    "vdp_l1": {"value": -1.0, "tol": 0.05},
}
