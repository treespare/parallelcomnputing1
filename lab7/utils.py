import numpy as np

def generate_system(n, seed=0):
    rng = np.random.default_rng(seed)

    a = rng.uniform(-1.0, 1.0, size=n - 1)
    c = rng.uniform(-1.0, 1.0, size=n - 1)
    b = rng.uniform(2.0, 3.0, size=n)

    # диагональное преобладание
    b[1:-1] += np.abs(a[:-1]) + np.abs(c[1:])
    b[0] += np.abs(c[0])
    b[-1] += np.abs(a[-1])

    d = rng.uniform(-1.0, 1.0, size=n)
    return a, b, c, d
