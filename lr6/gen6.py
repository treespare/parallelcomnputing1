# gen6.py
import numpy as np
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description="Generate data for Lab6 (CGLS / CG variants)")
    parser.add_argument("--M", type=int, required=True, help="Rows of A")
    parser.add_argument("--N", type=int, required=True, help="Cols of A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=1e-3, help="Noise level in b")
    parser.add_argument("--save_x", action="store_true", help="Also save x_true.dat")
    args = parser.parse_args()

    M, N = args.M, args.N
    rng = np.random.default_rng(args.seed)

    print(f"[gen6] Generating A({M}x{N}), b({M})")

    A = rng.standard_normal((M, N), dtype=np.float64)
    x_true = rng.standard_normal(N, dtype=np.float64)
    b = A @ x_true + args.noise * rng.standard_normal(M, dtype=np.float64)

    # save
    np.savetxt("AData.dat", A, fmt="%.18e")
    np.savetxt("bData.dat", b, fmt="%.18e")
    if args.save_x:
        np.savetxt("x_true.dat", x_true, fmt="%.18e")

    with open("in.dat", "w", encoding="utf-8") as f:
        f.write(f"{M} {N}\n")

    print("[gen6] Done. Created: in.dat, AData.dat, bData.dat" + (", x_true.dat" if args.save_x else ""))

if __name__ == "__main__":
    main()
