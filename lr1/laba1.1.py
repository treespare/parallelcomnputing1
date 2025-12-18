import numpy as np
import time
import os

def read_in_dat(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, filename), "r", encoding="utf-8") as f:
        parts = f.read().split()
    return int(parts[0]), int(parts[1])

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    M, N = read_in_dat("in.dat")
    A = np.loadtxt(os.path.join(base_dir, "AData.dat")).reshape(M, N)
    x = np.loadtxt(os.path.join(base_dir, "xData.dat")).reshape(N)

    t0 = time.perf_counter()
    b = A @ x
    t1 = time.perf_counter()

    b_check = np.dot(A, x)
    max_err = np.max(np.abs(b - b_check))

    print(f"[SEQ] Time: {t1 - t0:.6f} s, max|err| = {max_err:.3e}")

    np.savetxt(os.path.join(base_dir, "Results_seq.dat"), b)

if __name__ == "__main__":
    main()
