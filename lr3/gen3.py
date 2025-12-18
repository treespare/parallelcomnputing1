import numpy as np
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Требование: хотя бы 1000x500
    M = 1000
    N = 500

    rng = np.random.default_rng(42)

    # Матрица
    A = rng.normal(size=(M, N)).astype(np.float64)

    # Сгенерируем "истинное" решение и b = A x_true + шум
    x_true = rng.normal(size=(N,)).astype(np.float64)
    noise = 1e-3 * rng.normal(size=(M,)).astype(np.float64)
    b = A @ x_true + noise

    with open(os.path.join(base_dir, "in.dat"), "w", encoding="utf-8") as f:
        f.write(f"{M} {N}\n")

    np.savetxt(os.path.join(base_dir, "AData.dat"), A, fmt="%.8e")
    np.savetxt(os.path.join(base_dir, "bData.dat"), b, fmt="%.8e")

    print(f"Generated: in.dat, AData.dat, bData.dat  (A={M}x{N}, b={M})")

if __name__ == "__main__":
    main()
