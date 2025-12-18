import time
import numpy as np
from utils import make_grid, u_init, u_left, u_right
from thomas import thomas

def f_rhs(y_int, t, h, N, eps):
    """
    y_int: значения в внутренних узлах x1..x_{N-1}, длина (N-1)
    возвращает f длины (N-1)
    """
    n = N - 1
    out = np.empty(n, dtype=np.float64)

    ul = u_left(t)
    ur = u_right(t)

    # i=0 соответствует x1: слева граница ul
    out[0] = (eps * (y_int[1] - 2*y_int[0] + ul) / h**2
              + y_int[0] * (y_int[1] - ul) / (2*h)
              + y_int[0]**3)

    # внутренние 1..n-2
    for i in range(1, n-1):
        out[i] = (eps * (y_int[i+1] - 2*y_int[i] + y_int[i-1]) / h**2
                  + y_int[i] * (y_int[i+1] - y_int[i-1]) / (2*h)
                  + y_int[i]**3)

    # i=n-1 соответствует x_{N-1}: справа граница ur
    out[n-1] = (eps * (ur - 2*y_int[n-1] + y_int[n-2]) / h**2
                + y_int[n-1] * (ur - y_int[n-2]) / (2*h)
                + y_int[n-1]**3)

    return out


def diagonal_preparation(y_int, t, h, N, eps, tau, alpha):
    """
    Формируем диагонали матрицы: I - alpha*tau*fy
    Размер системы: n = N-1
    Возвращаем a(n-1), b(n), c(n-1) для прогонки.
    """
    n = N - 1
    a = np.empty(n-1, dtype=np.float64)  # lower
    b = np.empty(n,   dtype=np.float64)  # main
    c = np.empty(n-1, dtype=np.float64)  # upper

    ul = u_left(t)
    ur = u_right(t)

    # row 0 (x1)
    b[0] = 1.0 - alpha*tau * (-2*eps/h**2 + (y_int[1] - ul)/(2*h) + 3*y_int[0]**2)
    c[0] = -alpha*tau * (eps/h**2 + y_int[0]/(2*h))

    # rows 1..n-2
    for i in range(1, n-1):
        a[i-1] = -alpha*tau * (eps/h**2 - y_int[i]/(2*h))
        b[i]   = 1.0 - alpha*tau * (-2*eps/h**2 + (y_int[i+1] - y_int[i-1])/(2*h) + 3*y_int[i]**2)
        c[i]   = -alpha*tau * (eps/h**2 + y_int[i]/(2*h))

    # last row n-1 (x_{N-1})
    a[n-2] = -alpha*tau * (eps/h**2 - y_int[n-1]/(2*h))
    b[n-1] = 1.0 - alpha*tau * (-2*eps/h**2 + (ur - y_int[n-2])/(2*h) + 3*y_int[n-1]**2)

    return a, b, c


def solve_ros1_seq(N=200, M=300, T=2.0, eps=10**(-1.5), alpha=0.5):
    x, t, h, tau = make_grid(N=N, M=M, T=T)
    n = N - 1

    # внутренние значения на t0
    y = np.array([u_init(xi) for xi in x[1:-1]], dtype=np.float64)

    start = time.perf_counter()
    for m in range(M):
        tm = t[m]

        rhs = f_rhs(y, tm + tau/2, h, N, eps)
        a, b, c = diagonal_preparation(y, tm, h, N, eps, tau, alpha)

        w = thomas(a, b, c, rhs)
        y = y + tau * w  # Re(w) == w (вещественное)

    elapsed = time.perf_counter() - start

    # восстановим полный слой (с границами)
    u_full = np.empty(N+1, dtype=np.float64)
    u_full[0] = u_left(t[-1])
    u_full[-1] = u_right(t[-1])
    u_full[1:-1] = y
    return x, u_full, elapsed


if __name__ == "__main__":
    x, uT, elapsed = solve_ros1_seq()
    print(f"[ROS1 SEQ] time={elapsed:.6f} s  u_mid={uT[len(uT)//2]:.6f}")
