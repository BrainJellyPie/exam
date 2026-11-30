"""Cost of the score distribution and of the choice of the next item as the number of missing items and the point range
grow, for items with five cells whose points are spread evenly over the range. Writes results_rev/scaling.json."""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import exam

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results_rev')
NREC = 100  # timings are scaled to 1,000 records


def fft_conv_all(D):
    n = D[0].shape[0]
    W = sum(d.shape[1] - 1 for d in D) + 1
    L = 1 << int(np.ceil(np.log2(W)))
    acc = np.ones((n, L // 2 + 1), dtype=complex)
    for d in D:
        acc *= np.fft.rfft(d, L, axis=1)
    return np.clip(np.fft.irfft(acc, L, axis=1)[:, :W], 0, None)


def direct_conv_all(D):
    """Direct convolution over the distinct point values of each item, O(W H) per step."""
    acc = np.ones((D[0].shape[0], 1))
    for d in D:
        nz = np.flatnonzero(d.any(0))
        out = np.zeros((acc.shape[0], acc.shape[1] + d.shape[1] - 1))
        for k in nz:
            out[:, k:k + acc.shape[1]] += acc * d[:, k:k + 1]
        acc = out
    return acc


def next_item(D, pts, Q, tau_s):
    """EXAM rule for one record with prefix and suffix convolutions: expected flip probability after measuring each item,
    with the decision threshold expressed on the score scale."""
    m = len(D)
    pre = [np.ones(1)]
    for d in D:
        pre.append(np.convolve(pre[-1], d))
    suf = [np.ones(1)]
    for d in D[::-1]:
        suf.append(np.convolve(suf[-1], d))
    suf = suf[::-1]
    best, bv = None, np.inf
    for j in range(m):
        other = np.convolve(pre[j], suf[j + 1]) if len(pre[j]) * len(suf[j + 1]) < 4e6 else np.fft.irfft(
            np.fft.rfft(pre[j], len(pre[j]) + len(suf[j + 1])) * np.fft.rfft(suf[j + 1], len(pre[j]) + len(suf[j + 1])))[:len(pre[j]) + len(suf[j + 1]) - 1]
        cs = np.cumsum(other[::-1])[::-1]
        val = 0.0
        for c in range(len(pts[j])):
            k = int(np.clip(tau_s - pts[j][c], 0, len(other)))
            hi = cs[k] if k < len(cs) else 0.0
            val += Q[j][c] * min(hi, 1 - hi)
        if val < bv:
            best, bv = j, val
    return best


def main():
    rng = np.random.default_rng(0)
    part = os.path.join(ROOT, 'scaling_partial.json')
    out = json.load(open(part)) if os.path.exists(part) else []
    done = {(o['range'], o['m']) for o in out}
    for rng_pts in [5, 20, 100, 1000]:
        for m in [2, 5, 10, 20, 40]:
            pts = [np.round(np.linspace(0, rng_pts, 5)).astype(int) for _ in range(m)]
            Q = [rng.dirichlet(np.ones(5), size=NREC) for _ in range(m)]
            if (rng_pts, m) in done:
                continue
            D = []
            for j in range(m):
                A = np.zeros((NREC, rng_pts + 1))
                for c in range(5):
                    A[:, pts[j][c]] += Q[j][:, c]
                D.append(A)
            t0 = time.perf_counter(); a1 = direct_conv_all(D); t_dir = time.perf_counter() - t0
            t0 = time.perf_counter(); a2 = fft_conv_all(D); t_fft = time.perf_counter() - t0
            err = float(np.abs(a1 - a2[:, :a1.shape[1]]).max())
            W = a1.shape[1]
            t0 = time.perf_counter()
            for r in range(10):
                next_item([d[r] for d in D], pts, [q[r] for q in Q], W // 2)
            t_next = (time.perf_counter() - t0) / 10
            out.append(dict(range=rng_pts, m=m, W=int(W), direct_ms=1000 * t_dir * 1000 / NREC, fft_ms=1000 * t_fft * 1000 / NREC, next_ms=1000 * t_next, max_abs_diff=err))
            print(out[-1], flush=True)
            json.dump(out, open(part, 'w'))
    out.sort(key=lambda o: (o['range'], o['m']))
    json.dump(out, open(os.path.join(ROOT, 'scaling.json'), 'w'))


if __name__ == '__main__':
    main()
