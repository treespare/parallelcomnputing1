import numpy as np
import os

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    M = 1000
    N = 1000
    rng = np.random.default_rng(42)

    A = rng.random((M, N), dtype=np.float64)
    x = rng.random(M, dtype=np.float64)  # ВАЖНО: длина M

    with open(os.path.join(base_dir, "in.dat"), "w", encoding="utf-8") as f:
        f.write(f"{M} {N}\n")

    np.savetxt(os.path.join(base_dir, "AData.dat"), A, fmt="%.8f")
    np.savetxt(os.path.join(base_dir, "xData.dat"), x, fmt="%.8f")

    print(f"Generated for A^T x: A {M}x{N}, x length {M}")

if __name__ == "__main__":
    main()
