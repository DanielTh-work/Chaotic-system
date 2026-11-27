import numpy as np
from chaos_image_encryption.sboxes import SBOXES, inverse_sbox
from chaos_image_encryption.fractional import gl_coefficients, solve_gl
from chaos_image_encryption.systems import chen10_rhs, CHEN10_X0, CHEN10_ORDER

def test_sboxes_are_permutations():
    for box in SBOXES.values():
        assert box.shape==(256,)
        assert len(np.unique(box))==256
        inv=inverse_sbox(box)
        assert np.array_equal(inv[box],np.arange(256,dtype=np.uint8))

def test_gl_coefficients():
    c=gl_coefficients(1.0,8)
    assert np.allclose(c,[1,-1,0,0,0,0,0,0,0])

def test_solver_initial_condition_and_shape():
    out=solve_gl(lambda x: -x, [1.0], [0.9], h=0.001, n_steps=5)
    assert out.shape==(6,1)
    assert out[0,0]==1.0

def test_10d_vector_field_is_finite_at_initial_state():
    f=chen10_rhs(CHEN10_X0)
    assert f.shape==(10,)
    assert np.all(np.isfinite(f))
