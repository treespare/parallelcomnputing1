# gen5.py
import numpy as np
import argparse
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--M", type=int, required=True, help="Rows of A")
    parser.add_argument("--N", type=int, required=True, help="Columns of A")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    M, N = args.M, args.N
    np.random.seed(args.seed)

    print(f"[gen5] Generating A({M}x{N}), x({N}), b({M})")

    # Матрица A
    A = np.random.randn(M, N)

    # Истинное решение
    x_true = np.random.randn(N)

    # b = A x + шум
    noise = 1e-3 * np.random.randn(M)
    b = A @ x_true + noise

    # сохраняем
    np.savetxt("AData.dat", A)
    np.savetxt("xData.dat", x_true)
    np.savetxt("bData.dat", b)

    with open("in.dat", "w") as f:
        f.write(f"{M} {N}\n")

    print("[gen5] Done.")
    print("Files created: in.dat, AData.dat, xData.dat, bData.dat")

if __name__ == "__main__":
    main()
