"""Generate nets.cuh (the sorting networks of rank_bench.cu) and check every network with the 0-1 principle.

    python gen_nets.py nets.cuh
"""
import itertools, sys

NAPS = (8, 10, 16)


def batcher(n):
    """Batcher odd-even merge sort comparators for the next power of two >= n, pruned to indices < n."""
    N = 1
    while N < n:
        N *= 2
    out = []
    p = 1
    while p < N:
        k = p
        while k >= 1:
            for j in range(k % p, N - k, 2 * k):
                for i in range(min(k, N - j - k)):
                    if (i + j) // (2 * p) == (i + j + k) // (2 * p):
                        a, b = i + j, i + j + k
                        if b < n:
                            out.append((a, b))
            k //= 2
        p *= 2
    return out


OPT10 = [(0, 8), (1, 9), (2, 7), (3, 5), (4, 6), (0, 2), (1, 4), (5, 8), (7, 9), (0, 3), (2, 4), (5, 7), (6, 9),
         (0, 1), (3, 6), (8, 9), (1, 5), (2, 3), (4, 8), (6, 7), (1, 2), (3, 5), (4, 6), (7, 8), (2, 3), (4, 5), (6, 7),
         (3, 4), (5, 6)]
# Green's 60-comparator 16-input network
GREEN16 = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13), (14, 15),
           (0, 2), (1, 3), (4, 6), (5, 7), (8, 10), (9, 11), (12, 14), (13, 15),
           (0, 4), (1, 5), (2, 6), (3, 7), (8, 12), (9, 13), (10, 14), (11, 15),
           (0, 8), (1, 9), (2, 10), (3, 11), (4, 12), (5, 13), (6, 14), (7, 15),
           (5, 10), (6, 9), (3, 12), (13, 14), (7, 11), (1, 2), (4, 8),
           (1, 4), (7, 13), (2, 8), (11, 14), (5, 6), (9, 10),
           (1, 2), (3, 5), (13, 14), (10, 12), (6, 9), (7, 11), (4, 8),
           (2, 4), (11, 13), (3, 8), (7, 12),
           (6, 8), (10, 12), (3, 5), (7, 9),
           (3, 4), (5, 6), (7, 8), (9, 10), (11, 12),
           (6, 7), (8, 9)]


def check(net, n):
    for bits in range(1 << n):
        v = [(bits >> i) & 1 for i in range(n)]
        for a, b in net:
            if v[a] > v[b]:
                v[a], v[b] = v[b], v[a]
        if any(v[i] > v[i + 1] for i in range(n - 1)):
            return False
    return True


def network(n):
    if n == 10 and check(OPT10, 10):
        return OPT10
    if n == 16 and check(GREEN16, 16):
        return GREEN16
    net = batcher(n)
    assert check(net, n)
    return net


def gen():
    L = []
    for n in NAPS:
        net = network(n)
        print(f"nap {n}: {len(net)} comparators", file=sys.stderr)
        # unstable: values min/max, bit masks follow
        L.append(f"template <> struct Net<{n}> {{\n  __device__ __forceinline__ static void sort(float (&v)[{n}], unsigned (&k)[{n}]) {{")
        for a, b in net:
            L.append(f"    {{ const bool s = v[{a}] > v[{b}]; const float lo = fminf(v[{a}], v[{b}]), hi = fmaxf(v[{a}], v[{b}]); "
                     f"const unsigned ka = s ? k[{b}] : k[{a}], kb = s ? k[{a}] : k[{b}]; v[{a}] = lo; v[{b}] = hi; k[{a}] = ka; k[{b}] = kb; }}")
        L.append("  }")
        # stable: ties by probe index (k holds the bit of probe j: probe j < l  <=> bit_j > bit_l)
        L.append(f"  __device__ __forceinline__ static void sort_stable(float (&v)[{n}], unsigned (&k)[{n}]) {{")
        for a, b in net:
            L.append(f"    {{ const bool s = v[{a}] > v[{b}] || (v[{a}] == v[{b}] && k[{a}] < k[{b}]); "
                     f"const float va = s ? v[{b}] : v[{a}], vb = s ? v[{a}] : v[{b}]; "
                     f"const unsigned ka = s ? k[{b}] : k[{a}], kb = s ? k[{a}] : k[{b}]; v[{a}] = va; v[{b}] = vb; k[{a}] = ka; k[{b}] = kb; }}")
        L.append("  }\n};")
    return "\n".join(L)


if __name__ == "__main__":
    open(sys.argv[1], "w").write(gen() + "\n")
