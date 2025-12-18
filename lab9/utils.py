import numpy as np

def u_init(x):
    return np.sin(3*np.pi*(x - 1/6))

def u_left(t):
    return -1.0

def u_right(t):
    return +1.0

def make_grid(a=0.0, b=1.0, t0=0.0, T=2.0, N=200, M=300):
    x = np.linspace(a, b, N+1)
    h = (b - a) / N
    t = np.linspace(t0, T, M+1)
    tau = (T - t0) / M
    return x, t, h, tau
