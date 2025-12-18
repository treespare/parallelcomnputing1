# generate_data.py
import numpy as np

def main():
    # ====== РАЗМЕРЫ МАТРИЦЫ ======
    M = 1000
    N = 1000

    np.random.seed(42)

    # Используем float64 — как в научных расчётах
    A = np.random.rand(M, N)
    x = np.random.rand(N)

    # ---- in.dat ----
    with open("in.dat", "w", encoding="utf-8") as f:
        f.write(f"{M} {N}\n")

    # ---- AData.dat ----
    np.savetxt("AData.dat", A, fmt="%.8f")

    # ---- xData.dat ----
    np.savetxt("xData.dat", x, fmt="%.8f")

    print(f"Созданы файлы для матрицы {M} x {N}")

if __name__ == "__main__":
    main()
