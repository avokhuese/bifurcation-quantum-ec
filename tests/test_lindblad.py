from bifqec.lindblad.models import cat_liouvillian, vdp_liouvillian
from bifqec.lindblad.liouvillian import check_trace_preservation, check_hermiticity_preservation
from bifqec.lindblad.spectrum import spectral_gap

def test_trace_preserved():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.01)
    assert check_trace_preservation(L)["trace_preserved"]

def test_hermiticity_preserved():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.01)
    assert check_hermiticity_preservation(L)["hermiticity_preserved"]

def test_degenerate_steady_state_at_kappa1_zero():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.0)
    g = spectral_gap(L, k=6)
    assert g["n_steady"] >= 2