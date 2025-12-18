import numpy as np

def u_init(x, y, eps):
    return 0.5*np.tanh(1/eps*((x-0.5)**2 + (y-0.5)**2 - 0.35**2)) - 0.17

def u_left(y, t):   return 0.33
def u_right(y, t):  return 0.33
def u_bottom(x, t): return 0.33
def u_top(x, t):    return 0.33

def make_grid(a=-2, b=2, c=-2, d=2, t0=0, T=4, Nx=50, Ny=50, M=500):
    x, hx = np.linspace(a, b, Nx+1, retstep=True)
    y, hy = np.linspace(c, d, Ny+1, retstep=True)
    t, tau = np.linspace(t0, T, M+1, retstep=True)
    return x, y, t, hx, hy, tau
