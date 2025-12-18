import numpy as np
import time

from thomas_seq import thomas
from utils import generate_system


def test_correctness():
    print("=== Проверка корректности ===")
    n = 5
    a = -1.0 * np.ones(n - 1)
    b = 4.0 * np.ones(n)
    c = -1.0 * np.ones(n - 1)
    d = np.ones(n)

    x = thomas(a, b, c, d)

    A = np.zeros((n, n))
    A[np.arange(n), np.arange(n)] = b
    A[np.arange(n - 1) + 1, np.arange(n - 1)] = a
    A[np.arange(n - 1), np.arange(n - 1) + 1] = c

    residual = np.linalg.norm(A @ x - d)
    print("x =", x)
    print("||Ax - d|| =", residual)


def benchmark():
    print("\n=== Замеры времени ===")
    for n in [100, 1000, 10000]:
        a, b, c, d = generate_system(n)

        t0 = time.perf_counter()
        x = thomas(a, b, c, d)
        t1 = time.perf_counter()

        A = np.zeros((n, n))
        A[np.arange(n), np.arange(n)] = b
        A[np.arange(n - 1) + 1, np.arange(n - 1)] = a
        A[np.arange(n - 1), np.arange(n - 1) + 1] = c

        t2 = time.perf_counter()
        x_np = np.linalg.solve(A, d)
        t3 = time.perf_counter()

        err = np.linalg.norm(x - x_np) / np.linalg.norm(x_np)

        print(f"n = {n:6d} | "
              f"Thomas: {t1 - t0:.6f} s | "
              f"NumPy: {t3 - t2:.6f} s | "
              f"rel error: {err:.2e}")


if __name__ == "__main__":
    test_correctness()
    benchmark()
