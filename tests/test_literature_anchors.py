from bifqec.analysis.literature import ANCHORS


def test_willow_anchor_present():
    a = ANCHORS["willow_d7_ler"]
    assert a["value"] == 0.00143 and a["doi"] == "10.5281/zenodo.13273331"


def test_threshold_ranges_ordered():
    assert (
        ANCHORS["correlated_nn_iid_decoder"]["value"]
        < ANCHORS["correlated_nn_dem_mwpm"]["value"]
        < ANCHORS["correlated_nn_exact"]["value"]
    )
