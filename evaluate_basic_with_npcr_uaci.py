
import argparse
import csv
from getpass import getpass
import os
import secrets

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage.metrics import structural_similarity
from chaos_image_encryption.image_cipher import _encrypt_array_with_nonce
from chaos_image_encryption.key_material import (
    NONCE_BYTES,
    validate_master_key,
    verify_authentication,
)


# --------------------------------------------------
# 1. Load images
# --------------------------------------------------

def load_image(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


# --------------------------------------------------
# 2. Entropy
# --------------------------------------------------

def calculate_entropy(image):
    values = image.reshape(-1)
    histogram = np.bincount(values, minlength=256)
    probabilities = histogram / histogram.sum()
    probabilities = probabilities[probabilities > 0]

    return -np.sum(probabilities * np.log2(probabilities))


# --------------------------------------------------
# 3. MSE, PSNR, MAE
# --------------------------------------------------

def calculate_mse(original, encrypted):
    difference = (
        original.astype(np.float64) -
        encrypted.astype(np.float64)
    )
    return np.mean(difference ** 2)


def calculate_psnr(mse):
    if mse == 0:
        return float("inf")

    return 10 * np.log10((255 ** 2) / mse)


def calculate_mae(original, encrypted):
    difference = (
        original.astype(np.float64) -
        encrypted.astype(np.float64)
    )
    return np.mean(np.abs(difference))


# --------------------------------------------------
# 4. SSIM: Original vs Decrypted
# --------------------------------------------------

def calculate_ssim(original, decrypted):
    return structural_similarity(
        original,
        decrypted,
        channel_axis=-1,
        data_range=255,
    )


# --------------------------------------------------
# 5. Adjacent pixel correlation
# --------------------------------------------------

def calculate_correlation(image, direction, max_samples=100000):

    image = image.astype(np.float64)

    if direction == "horizontal":
        x = image[:, :-1, :]
        y = image[:, 1:, :]

    elif direction == "vertical":
        x = image[:-1, :, :]
        y = image[1:, :, :]

    elif direction == "diagonal":
        x = image[:-1, :-1, :]
        y = image[1:, 1:, :]

    else:
        raise ValueError("Unknown direction")

    correlations = []

    for channel in range(3):
        a = x[:, :, channel].reshape(-1)
        b = y[:, :, channel].reshape(-1)

        if a.size > max_samples:
            indices = np.linspace(
                0, a.size - 1, max_samples, dtype=int
            )
            a = a[indices]
            b = b[indices]

        if np.std(a) == 0 or np.std(b) == 0:
            correlation = np.nan
        else:
            correlation = np.corrcoef(a, b)[0, 1]

        correlations.append(correlation)

    return float(np.nanmean(correlations))


# --------------------------------------------------
# 6. Visual comparison
# --------------------------------------------------

def save_image_comparison(original, encrypted, decrypted, output_dir):

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    images = [original, encrypted, decrypted]
    titles = ["Original Image", "Encrypted Image", "Decrypted Image"]

    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image)
        ax.set_title(title)
        ax.axis("off")

    plt.tight_layout()

    path = os.path.join(output_dir, "image_comparison.png")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", path)


# --------------------------------------------------
# 7. RGB histogram comparison
# --------------------------------------------------

def save_histograms(original, encrypted, decrypted, output_dir):

    channel_names = ["Red", "Green", "Blue"]

    images = [
        ("Original", original),
        ("Encrypted", encrypted),
        ("Decrypted", decrypted),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(16, 11))

    for row, (image_name, image) in enumerate(images):

        for channel in range(3):

            axes[row, channel].hist(
                image[:, :, channel].ravel(),
                bins=256,
                range=(0, 256),
                density=True,
            )

            axes[row, channel].set_title(
                f"{image_name} - {channel_names[channel]}"
            )

            axes[row, channel].set_xlim(0, 255)
            axes[row, channel].set_xlabel("Pixel intensity")
            axes[row, channel].set_ylabel("Probability density")

    plt.tight_layout()

    path = os.path.join(output_dir, "histograms.png")
    plt.savefig(path, dpi=300)
    plt.close()

    print("Saved:", path)


# --------------------------------------------------
# 8. Correlation comparison plot
# --------------------------------------------------

def save_correlation_plot(original_corr, encrypted_corr, output_dir):

    directions = ["Horizontal", "Vertical", "Diagonal"]

    original_values = [
        original_corr["horizontal"],
        original_corr["vertical"],
        original_corr["diagonal"],
    ]

    encrypted_values = [
        encrypted_corr["horizontal"],
        encrypted_corr["vertical"],
        encrypted_corr["diagonal"],
    ]

    x = np.arange(len(directions))
    width = 0.35

    plt.figure(figsize=(9, 5))

    plt.bar(x - width / 2, original_values, width, label="Original")
    plt.bar(x + width / 2, encrypted_values, width, label="Encrypted")

    plt.axhline(0, linewidth=0.8)
    plt.xticks(x, directions)
    plt.ylabel("Correlation coefficient")
    plt.title("Adjacent Pixel Correlation")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    path = os.path.join(output_dir, "correlation.png")
    plt.savefig(path, dpi=300)
    plt.close()

    print("Saved:", path)


# --------------------------------------------------
# 9. Save CSV report
# --------------------------------------------------

def save_report(results, output_dir):

    path = os.path.join(output_dir, "evaluation_results.csv")

    with open(path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow(["Metric", "Original", "Encrypted", "Decrypted"])

        writer.writerow([
            "Entropy",
            results["original_entropy"],
            results["encrypted_entropy"],
            results["decrypted_entropy"],
        ])

        writer.writerow(["MSE", "-", results["mse"], "-"])
        writer.writerow(["PSNR (dB)", "-", results["psnr"], "-"])
        writer.writerow(["MAE", "-", results["mae"], "-"])
        writer.writerow(["NPCR (%)", "-", results["npcr"], "-"])
        writer.writerow(["UACI (%)", "-", results["uaci"], "-"])

        writer.writerow([
            "SSIM (Original vs Decrypted)",
            "-",
            "-",
            results["ssim"],
        ])

        for direction in ["horizontal", "vertical", "diagonal"]:
            writer.writerow([
                f"{direction.capitalize()} correlation",
                results["original_corr"][direction],
                results["encrypted_corr"][direction],
                "-",
            ])

    print("Saved:", path)




# --------------------------------------------------
# 9A. NPCR and UACI (plaintext sensitivity test)
# --------------------------------------------------

def calculate_npcr(cipher1, cipher2):
    """Percentage of RGB byte components that changed."""
    if cipher1.shape != cipher2.shape:
        raise ValueError("Cipher images must have identical dimensions.")
    changed = np.count_nonzero(cipher1 != cipher2)
    return 100.0 * changed / cipher1.size


def calculate_uaci(cipher1, cipher2):
    """Average normalized intensity difference, expressed as a percentage."""
    if cipher1.shape != cipher2.shape:
        raise ValueError("Cipher images must have identical dimensions.")
    difference = np.abs(
        cipher1.astype(np.int16) - cipher2.astype(np.int16)
    )
    return 100.0 * np.mean(difference) / 255.0


def run_npcr_uaci_test(original, master_key, transient=0, scale=1e8, seed=42):
    """
    Change one RGB component, then encrypt both images using the same key,
    nonce, and settings through the regular array encryption pipeline.
    """
    master_key = validate_master_key(master_key)
    if original.ndim != 3 or original.shape[2] != 3 or original.size == 0:
        raise ValueError("Expected a non-empty RGB image")

    modified = original.copy()
    rng = np.random.default_rng(seed)
    y = int(rng.integers(0, original.shape[0]))
    x = int(rng.integers(0, original.shape[1]))
    channel = int(rng.integers(0, 3))
    modified[y, x, channel] = (int(modified[y, x, channel]) + 1) % 256

    # Same nonce override is internal to controlled evaluation. Never use this
    # override for ordinary encryption; normal calls generate a fresh nonce.
    nonce = secrets.token_bytes(NONCE_BYTES)
    print("\nPLAINTEXT SENSITIVITY TEST - CONTROLLED SAME-NONCE MODE")
    print("-------------------------------------------------------")
    print("Both test encryptions use the same validated master key and nonce.")
    print(f"Experiment nonce (hex): {nonce.hex()}")

    cipher_a, metadata_a = _encrypt_array_with_nonce(
        original, master_key, nonce, transient_steps=transient, scale=scale
    )
    cipher_b, metadata_b = _encrypt_array_with_nonce(
        modified, master_key, nonce, transient_steps=transient, scale=scale
    )

    # Confirm the encryption API authenticated precisely the requested nonce
    # and key for both ciphertexts before accepting their measurements.
    if metadata_a["nonce"] != nonce.hex() or metadata_b["nonce"] != nonce.hex():
        raise RuntimeError("Controlled evaluation did not use the requested nonce")
    verify_authentication(master_key, metadata_a, cipher_a)
    verify_authentication(master_key, metadata_b, cipher_b)
    if cipher_a.shape != cipher_b.shape:
        raise ValueError("The two generated ciphertexts have different dimensions.")

    npcr = calculate_npcr(cipher_a, cipher_b)
    uaci = calculate_uaci(cipher_a, cipher_b)

    print(f"Modified plaintext pixel: row={y}, column={x}, channel={channel}")
    print("Modification: increased one RGB component by 1 (modulo 256)")
    print("Master key: same validated 256-bit key for both encryptions")
    print("Nonce: verified identical in both authenticated ciphertext metadata")
    print(f"NPCR: {npcr:.6f}%")
    print(f"UACI: {uaci:.6f}%")
    return npcr, uaci


def read_master_key(key_argument=None):
    """Read or accept the experiment key exactly once, validating its format."""
    supplied = key_argument if key_argument is not None else getpass(
        "Master key (64 hex chars): "
    )
    return validate_master_key(supplied)



# --------------------------------------------------
# 10. Main evaluation
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Image encryption and decryption evaluation"
    )

    parser.add_argument("original")
    parser.add_argument("encrypted")
    parser.add_argument("decrypted")

    parser.add_argument(
        "--output",
        default="evaluation_results",
        help="Output directory",
    )

    parser.add_argument(
        "--key",
        help="64-character hexadecimal master key; omit to enter it without echo",
    )
    parser.add_argument("--transient", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1e8)

    args = parser.parse_args()

    master_key = read_master_key(args.key)

    os.makedirs(args.output, exist_ok=True)

    original = load_image(args.original)
    encrypted = load_image(args.encrypted)
    decrypted = load_image(args.decrypted)

    if not (
        original.shape == encrypted.shape == decrypted.shape
    ):
        raise ValueError(
            "Image dimensions do not match: "
            f"Original={original.shape}, "
            f"Encrypted={encrypted.shape}, "
            f"Decrypted={decrypted.shape}"
        )

    npcr, uaci = run_npcr_uaci_test(
        original,
        master_key,
        transient=args.transient,
        scale=args.scale,
    )

    print("\nIMAGE INFORMATION")
    print("------------------------------")
    print("Image dimensions:", original.shape)
    print("Number of pixels:", original.shape[0] * original.shape[1])

    # Entropy
    original_entropy = calculate_entropy(original)
    encrypted_entropy = calculate_entropy(encrypted)
    decrypted_entropy = calculate_entropy(decrypted)

    # Encryption metrics
    mse = calculate_mse(original, encrypted)
    psnr = calculate_psnr(mse)
    mae = calculate_mae(original, encrypted)

    # Decryption metric
    ssim = calculate_ssim(original, decrypted)

    # Correlation
    directions = ["horizontal", "vertical", "diagonal"]

    original_corr = {
        d: calculate_correlation(original, d)
        for d in directions
    }

    encrypted_corr = {
        d: calculate_correlation(encrypted, d)
        for d in directions
    }

    results = {
        "original_entropy": original_entropy,
        "encrypted_entropy": encrypted_entropy,
        "decrypted_entropy": decrypted_entropy,
        "mse": mse,
        "psnr": psnr,
        "mae": mae,
        "ssim": ssim,
        "npcr": npcr,
        "uaci": uaci,
        "original_corr": original_corr,
        "encrypted_corr": encrypted_corr,
    }

    # Print results
    print("\nSTATISTICAL RESULTS")
    print("------------------------------")

    print(f"Original entropy:   {original_entropy:.6f}")
    print(f"Encrypted entropy:  {encrypted_entropy:.6f}")
    print(f"Decrypted entropy:  {decrypted_entropy:.6f}")

    print(f"\nMSE:                {mse:.6f}")
    print(f"PSNR:               {psnr:.6f} dB")
    print(f"MAE:                {mae:.6f}")
    print(f"NPCR:               {npcr:.6f}%")
    print(f"UACI:               {uaci:.6f}%")

    print(f"\nSSIM (Original vs Decrypted): {ssim:.8f}")

    print("\nPIXEL CORRELATION")
    print("------------------------------")

    for direction in directions:
        print(
            f"{direction.capitalize():12} | "
            f"Original: {original_corr[direction]:.6f} | "
            f"Encrypted: {encrypted_corr[direction]:.6f}"
        )

    # Generate output files
    save_image_comparison(
        original, encrypted, decrypted, args.output
    )

    save_histograms(
        original, encrypted, decrypted, args.output
    )

    save_correlation_plot(
        original_corr, encrypted_corr, args.output
    )

    save_report(results, args.output)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
