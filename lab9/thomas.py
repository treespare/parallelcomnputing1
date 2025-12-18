import numpy as np

def thomas(a, b, c, d):
    """
    a: (n-1,) lower diag
    b: (n,)   main diag
    c: (n-1,) upper diag
    d: (n,)   rhs
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)

    n = b.size
    if n == 1:
        return np.array([d[0] / b[0]], dtype=np.float64)

    cp = np.empty(n-1, dtype=np.float64)
    dp = np.empty(n, dtype=np.float64)

    denom = b[0]
    cp[0] = c[0] / denom
    dp[0] = d[0] / denom

    for i in range(1, n-1):
        denom = b[i] - a[i-1] * cp[i-1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i-1] * dp[i-1]) / denom

    denom = b[n-1] - a[n-2] * cp[n-2]
    dp[n-1] = (d[n-1] - a[n-2] * dp[n-2]) / denom

    x = np.empty(n, dtype=np.float64)
    x[n-1] = dp[n-1]
    for i in range(n-2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i+1]
    return x
