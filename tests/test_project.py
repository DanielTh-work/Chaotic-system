import numpy as np
import pytest
from PIL import Image

from chaos_image_encryption.fractional import gl_coefficients, solve_gl
from chaos_image_encryption.image_cipher import (
    _create_sboxes,
    _encrypt_array_with_nonce,
    decrypt_array,
    decrypt_image,
    encrypt_array,
    encrypt_image,
)
import evaluate_basic_with_npcr_uaci as npcr_evaluation
from chaos_image_encryption.key_material import derive_key, validate_master_key
from chaos_image_encryption.keys import SYSTEMS
from chaos_image_encryption.sboxes import inverse_sbox
from chaos_image_encryption.systems import (
    CHEN4_ORDER,
    CHEN4_PARAMS,
    CHEN4_X0,
    LORENZ4_ORDER,
    LORENZ4_PARAMS,
    LORENZ4_X0,
    ROSSLER4_ORDER,
    ROSSLER4_PARAMS,
    ROSSLER4_X0,
    chen4_rhs,
    lorenz4_rhs,
    rossler4_rhs,
)

KEY_A = "12" * 32
KEY_B = "34" * 32
NONCE = bytes(range(16))


def test_gl_solver_basics():
    assert np.allclose(gl_coefficients(1.0, 8), [1, -1, 0, 0, 0, 0, 0, 0, 0])
    out = solve_gl(lambda x: -x, [1.0], [0.9], h=0.001, n_steps=5)
    assert out.shape == (6, 1)
    assert out[0, 0] == 1.0


def test_chaotic_configurations_are_unchanged():
    assert np.array_equal(LORENZ4_X0, [1.0, 1.0, 1.0, 1.0])
    assert np.array_equal(LORENZ4_ORDER, [0.98] * 4)
    assert LORENZ4_PARAMS == {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0, "r": -1.0}
    assert np.array_equal(ROSSLER4_X0, [-10.0, -6.0, 0.0, 10.0])
    assert np.array_equal(ROSSLER4_ORDER, [0.98] * 4)
    assert ROSSLER4_PARAMS == {"a": 0.25, "k": 3.0, "e": 0.5, "g": 0.05}
    assert np.array_equal(CHEN4_X0, [1.0, 1.0, 1.0, 1.0])
    assert np.array_equal(CHEN4_ORDER, [0.98] * 4)
    assert CHEN4_PARAMS == {"a": 35.0, "b": 7.0, "c": 12.0, "d": 3.0, "r": 0.5}
    assert [SYSTEMS[s]["h"] for s in ("4D_LORENZ", "4D_ROSSLER", "4D_CHEN")] == [0.001, 0.0001, 0.001]
    assert np.allclose(lorenz4_rhs(LORENZ4_X0), [1.0, 26.0, 1.0 - 8.0 / 3.0, -2.0])
    assert np.allclose(rossler4_rhs(ROSSLER4_X0), [6.0, -1.5, 3.0, 0.5])
    assert np.allclose(chen4_rhs(CHEN4_X0), [1.0, 18.0, -2.0, 1.5])


def test_master_key_format_and_domain_separation():
    key = validate_master_key(KEY_A)
    assert len(key) == 32
    assert derive_key(key, "sbox/AES-256-CTR", "4D_LORENZ") != derive_key(
        key, "sbox/AES-256-CTR", "4D_ROSSLER"
    )
    with pytest.raises(ValueError):
        validate_master_key("bad-key")


def test_keyed_sboxes_are_valid_and_reproducible():
    boxes_a = _create_sboxes(KEY_A)
    boxes_a_again = _create_sboxes(KEY_A)
    boxes_b = _create_sboxes(KEY_B)
    for system in boxes_a:
        assert np.array_equal(np.sort(boxes_a[system]), np.arange(256))
        assert np.array_equal(boxes_a[system], boxes_a_again[system])
        assert not np.array_equal(boxes_a[system], boxes_b[system])
        inverse = inverse_sbox(boxes_a[system])
        assert np.array_equal(inverse[boxes_a[system]], np.arange(256, dtype=np.uint8))


def test_keyed_encrypt_decrypt_wrong_key_and_tampering():
    image = np.array([[[12, 89, 177], [3, 240, 11]]], dtype=np.uint8)
    encrypted, metadata = _encrypt_array_with_nonce(image, KEY_A, NONCE)
    recovered = decrypt_array(encrypted, KEY_A, metadata)
    assert np.array_equal(recovered, image)

    with pytest.raises(ValueError, match="Authentication failed"):
        decrypt_array(encrypted, KEY_B, metadata)

    modified = encrypted.copy()
    modified[0, 0, 0] ^= 1
    with pytest.raises(ValueError, match="Authentication failed"):
        decrypt_array(modified, KEY_A, metadata)

    encrypted_again, metadata_again = _encrypt_array_with_nonce(image, KEY_A, NONCE)
    assert np.array_equal(encrypted, encrypted_again)
    assert metadata == metadata_again

    encrypted_other_key, _ = _encrypt_array_with_nonce(image, KEY_B, NONCE)
    assert not np.array_equal(encrypted, encrypted_other_key)

    encrypted_other_nonce, _ = _encrypt_array_with_nonce(
        image, KEY_A, bytes(reversed(range(16)))
    )
    assert not np.array_equal(encrypted, encrypted_other_nonce)


def test_normal_encryption_uses_fresh_nonce_and_decrypts():
    image = np.array([[[24, 92, 213]]], dtype=np.uint8)
    cipher_a, metadata_a = encrypt_array(image, KEY_A)
    cipher_b, metadata_b = encrypt_array(image, KEY_A)
    assert metadata_a["nonce"] != metadata_b["nonce"]
    assert np.array_equal(decrypt_array(cipher_a, KEY_A, metadata_a), image)


def test_png_nonce_and_authentication_metadata_round_trip(tmp_path):
    source_path = tmp_path / "source.png"
    cipher_path = tmp_path / "cipher.png"
    recovered_path = tmp_path / "recovered.png"
    image = np.array([[[1, 2, 3]]], dtype=np.uint8)
    Image.fromarray(image, "RGB").save(source_path)

    encrypt_image(source_path, cipher_path, KEY_A)
    with Image.open(cipher_path) as encrypted:
        assert len(encrypted.info["chaos_nonce"]) == 32
        assert encrypted.info["chaos_authentication_tag"]
    decrypt_image(cipher_path, recovered_path, KEY_A)
    with Image.open(recovered_path) as recovered:
        assert np.array_equal(np.asarray(recovered), image)


def test_npcr_evaluation_reuses_key_and_nonce_and_changes_one_component(monkeypatch, capsys):
    image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    observed = []
    real_encrypt = npcr_evaluation._encrypt_array_with_nonce

    def recording_encrypt(plain, key, nonce, **kwargs):
        observed.append((plain.copy(), key, nonce, kwargs.copy()))
        return real_encrypt(plain, key, nonce, **kwargs)

    monkeypatch.setattr(npcr_evaluation, "_encrypt_array_with_nonce", recording_encrypt)
    npcr, uaci = npcr_evaluation.run_npcr_uaci_test(
        image, validate_master_key(KEY_A), seed=7
    )
    assert 0.0 <= npcr <= 100.0
    assert 0.0 <= uaci <= 100.0
    assert len(observed) == 2
    assert observed[0][1] == observed[1][1]
    assert observed[0][2] == observed[1][2]
    assert observed[0][3] == observed[1][3]
    changes = np.argwhere(observed[0][0] != observed[1][0])
    assert changes.shape == (1, 3)
    y, x, channel = changes[0]
    assert observed[1][0][y, x, channel] == (
        int(observed[0][0][y, x, channel]) + 1
    ) % 256
    assert "CONTROLLED SAME-NONCE MODE" in capsys.readouterr().out


def test_npcr_evaluation_reads_master_key_once(monkeypatch):
    prompts = []

    def fake_getpass(prompt):
        prompts.append(prompt)
        return KEY_A

    monkeypatch.setattr(npcr_evaluation, "getpass", fake_getpass)
    assert npcr_evaluation.read_master_key() == bytes.fromhex(KEY_A)
    assert len(prompts) == 1
