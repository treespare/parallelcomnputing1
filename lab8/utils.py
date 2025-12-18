import numpy as np

def u_init(x):
    return np.sin(3*np.pi*(x - 1/6))

def u_left(t):
    return -1.0

def u_right(t):
    return +1.0

def make_grid(a=0.0, b=1.0, t0=0.0, T=6.0, N=800, M=300_000):
    x, h = np.linspace(a, b, N+1, retstep=True)
    t, tau = np.linspace(t0, T, M+1, retstep=True)
    return x, t, h, tau

def step_explicit(u_prev, eps, tau, h):
    """
    Один шаг явной схемы по времени.
    u_prev: (N+1,) слой m
    returns u_next: (N+1,) слой m+1
    Границы НЕ выставляет — это делаем отдельно.
    """
    u_next = u_prev.copy()
    # внутренние узлы 1..N-1
    d2 = (u_prev[2:] - 2*u_prev[1:-1] + u_prev[:-2]) / (h*h)
    d1 = (u_prev[2:] - u_prev[:-2]) / (2*h)
    u_next[1:-1] = (
        u_prev[1:-1]
        + eps*tau*d2
        + tau*u_prev[1:-1]*d1
        + tau*(u_prev[1:-1]**3)
    )
    return u_next

def split_counts_displs(npoints, p):
    """Для Scatterv/Gatherv по (N+1) точкам."""
    ave, res = divmod(npoints, p)
    counts = np.array([ave + 1 if r < res else ave for r in range(p)], dtype=np.int32)
    displs = np.zeros(p, dtype=np.int32)
    displs[1:] = np.cumsum(counts[:-1])
    return counts, displs

def local_range_from_counts_displs(counts, displs, rank):
    start = int(displs[rank])
    end = int(displs[rank] + counts[rank])
    return start, end
