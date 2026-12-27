"""Compare the graph driver to individual calls to t-route's C binding."""

import ctypes as c

import numpy as np
from mc import WORK, route


def via_c(x, p, edges, steps, lagged):
    lib = c.CDLL(str(WORK / "network_init.so"))
    kernel = lib.c_muskingcungenwm
    kernel.argtypes = [c.POINTER(c.c_float)] * 21
    kernel.restype = None
    n, hours = x.shape
    state = np.zeros((n, 3), np.float32)
    outlet = np.zeros((hours, steps))
    for t in range(hours):
        for k in range(steps):
            cur = np.zeros_like(state)
            for i, row in enumerate(p):
                mask = edges == i
                before = state[mask, 0].sum()
                now = before if lagged else cur[mask, 0].sum()
                args = [
                    3600.0 / steps,
                    before,
                    now,
                    state[i, 0],
                    x[i, t],
                    *row,
                    *state[i, 1:],
                ]
                data = [c.c_float(z) for z in args + [0.0] * 6]
                kernel(*(c.byref(v) for v in data))
                cur[i] = [v.value for v in data[15:18]]
            outlet[t, k] = cur[edges == -1, 0].sum(dtype=np.float64)
            state = cur
    ends = outlet[:, -1]
    return np.array(
        [
            outlet.mean(1),
            outlet.mean(1) + (np.r_[0.0, ends[:-1]] - ends) / (2 * steps),
            ends,
        ]
    )


def main():
    rng = np.random.default_rng(712)
    times = 0
    count = 0
    for n in (1, 4, 8):
        edges = np.r_[np.arange(1, n), -1]
        if n > 1:
            edges[:3] = 3
        p = np.tile([1000.0, 5.0, 9.0, 33.0, 0.04, 0.1, 0.8, 0.003], (n, 1))
        p[:, 0] = rng.uniform(80, 9000, n)
        x = rng.exponential(0.05, (n, 120))
        x[:, :4] = 0.0
        x[:, 6:36] = 0.0
        for lagged in (True, False):
            for step in (6, 12):
                actual = route(x, p, edges, step, lagged)
                reference = via_c(x, p, edges, step, lagged)
                np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-13)
                count += 1
                times += x.size * step
    print("Agreed with independent per-segment C calls", count, "tests", times, "steps")


if __name__ == "__main__":
    main()
