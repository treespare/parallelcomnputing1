import time
import numpy as np
from utils import *

def solve_seq(eps=10**(-1.5), Nx=50, Ny=50, M=500):
    x, y, t, hx, hy, tau = make_grid(Nx=Nx, Ny=Ny, M=M)

    u_prev = np.zeros((Nx+1, Ny+1))
    u_next = np.zeros_like(u_prev)

    # init
    for i in range(Nx+1):
        for j in range(Ny+1):
            u_prev[i, j] = u_init(x[i], y[j], eps)

    start = time.perf_counter()

    for m in range(M):
        for i in range(1, Nx):
            for j in range(1, Ny):
                d2x = (u_prev[i+1,j] - 2*u_prev[i,j] + u_prev[i-1,j]) / hx**2
                d2y = (u_prev[i,j+1] - 2*u_prev[i,j] + u_prev[i,j-1]) / hy**2
                d1x = (u_prev[i+1,j] - u_prev[i-1,j]) / (2*hx)
                d1y = (u_prev[i,j+1] - u_prev[i,j-1]) / (2*hy)

                u_next[i,j] = u_prev[i,j] + tau*(eps*(d2x+d2y)
                                + u_prev[i,j]*(d1x+d1y)
                                + u_prev[i,j]**3)

        # boundaries
        u_next[0,:]  = u_left(y, t[m+1])
        u_next[-1,:] = u_right(y, t[m+1])
        u_next[:,0]  = u_bottom(x, t[m+1])
        u_next[:,-1] = u_top(x, t[m+1])

        u_prev, u_next = u_next, u_prev

    elapsed = time.perf_counter() - start
    return u_prev, elapsed

if __name__ == "__main__":
    u, t = solve_seq()
    print(f"[SEQ 2D] time={t:.6f} s  u_center={u[u.shape[0]//2, u.shape[1]//2]:.6f}")
