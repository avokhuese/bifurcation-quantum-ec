import numpy as np

from bifqec.bifurcation.meanfield import cat_fixed_point_amplitude, pitchfork_threshold
from bifqec.bifurcation.normal_form import hopf_lyapunov_vdp, pitchfork_amplitude


def test_pitchfork_amplitude_scaling():
    a = [pitchfork_amplitude(m, 1.0) for m in [0.01, 0.04, 0.09]]
    assert np.allclose(a, [0.1, 0.2, 0.3], rtol=1e-6)


def test_cat_threshold():
    assert pitchfork_threshold(0.02) == 0.01
    assert cat_fixed_point_amplitude(0.005, 1.0, 0.02) == 0.0


def test_vdp_l1_sign():
    assert hopf_lyapunov_vdp(0.1) < 0
