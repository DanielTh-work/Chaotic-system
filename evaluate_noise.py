
import argparse
import csv
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def load_image(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def save_image(array, path):
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(path)


def add_salt_pepper_noise(image, density, seed=42):
    """
    density = fraction of RGB pixels affected.
    Half become salt (255), half become pepper (0).
    All three channels of a selected pixel are changed.
    """
    rng = np.random.default_rng(seed)

    noisy = image.copy()
    height, width, _ = noisy.shape

    total_pixels = height * width
    number_affected = int(round(density * total_pixels))

    indices = rng.choice(
        total_pixels,
        size=number_affected,
        replace=False,
    )

    number_salt = number_affected // 2

    salt_indices = indices[:number_salt]
    pepper_indices = indices[number_salt:]

    flat = noisy.reshape(-1, 3)

    flat[salt_indices] = 255
    flat[pepper_indices] = 0

    return noisy


def calculate_ssim(original, recovered):
    return structural_similarity(
        original,
        recovered,
        channel_axis=-1,
        data_range=255,
    )


def run_cipher(main_path, project_dir, operation, input_path, output_path):
    command = [
        sys.executable,
        str(main_path),
        operation,
        str(input_path),
        str(output_path),
    ]

    subprocess.run(
        command,
        cwd=project_dir,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Salt and Pepper noise robustness evaluation"
    )

    parser.add_argument("original")
    parser.add_argument(
        "--project-dir",
        default=".",
        help="Directory containing main.py",
    )
    parser.add_argument(
        "--output",
        default="noise_results",
    )
    parser.add_argument(
        "--densities",
        nargs="+",
        type=float,
        default=[0.01, 0.05, 0.10],
    )
    parser.add_argument("--transient", type=int, default=0)
    parser.add_argument("--scale", type=float, default=1e8)

    args = parser.parse_args()

    project_dir = os.path.abspath(args.project_dir)
    output_dir = os.path.abspath(args.output)

    os.makedirs(output_dir, exist_ok=True)

    main_path = os.path.join(project_dir, "main.py")

    if not os.path.isfile(main_path):
        raise FileNotFoundError(
            f"Could not find main.py in {project_dir}"
        )

    original = load_image(args.original)

    original_path = os.path.abspath(args.original)

    encrypted_path = os.path.join(
        output_dir, "encrypted_clean.png"
    )

    # Encrypt the original image once.
    run_cipher(
        main_path,
        project_dir,
        "encrypt",
        original_path,
        encrypted_path,
    )

    encrypted = load_image(encrypted_path)

    clean_recovered_path = os.path.join(
        output_dir, "decrypted_clean.png"
    )

    # Clean decryption baseline.
    run_cipher(
        main_path,
        project_dir,
        "decrypt",
        encrypted_path,
        clean_recovered_path,
    )

    clean_recovered = load_image(clean_recovered_path)
    clean_ssim = calculate_ssim(original, clean_recovered)

    print("\nCLEAN DECRYPTION")
    print("------------------------------")
    print(f"SSIM: {clean_ssim:.8f}")

    results = []

    for density in args.densities:

        if not 0 <= density <= 1:
            raise ValueError("Noise density must be between 0 and 1.")

        print(f"\nTesting noise density: {density * 100:.1f}%")

        noisy = add_salt_pepper_noise(
            encrypted,
            density,
            seed=42,
        )

        noisy_path = os.path.join(
            output_dir,
            f"encrypted_noisy_{int(density * 100)}.png",
        )

        save_image(noisy, noisy_path)

        recovered_path = os.path.join(
            output_dir,
            f"decrypted_noisy_{int(density * 100)}.png",
        )

        # Decrypt the corrupted ciphertext with the same key settings.
        run_cipher(
            main_path,
            project_dir,
            "decrypt",
            noisy_path,
            recovered_path,
        )

        recovered = load_image(recovered_path)

        score = calculate_ssim(original, recovered)

        results.append({
            "Noise density (%)": density * 100,
            "SSIM": score,
            "Clean SSIM": clean_ssim,
        })

        print(f"SSIM after noise: {score:.8f}")

    csv_path = os.path.join(output_dir, "noise_results.csv")

    with open(csv_path, "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "Noise density (%)",
                "SSIM",
                "Clean SSIM",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\nRESULTS")
    print("------------------------------")

    for result in results:
        print(
            f"{result['Noise density (%)']:5.1f}% noise | "
            f"SSIM: {result['SSIM']:.8f}"
        )

    print("\nSaved results:", csv_path)
    print("Noise experiment completed.")


if __name__ == "__main__":
    main()
