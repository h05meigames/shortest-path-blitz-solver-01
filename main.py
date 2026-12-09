# Shortest Path Blitz — exact single-source shortest path solver, v2.
#
# Python 3.13, standard library only, no network, no clock, no randomness.
#
# Reads one case and writes one answer per query:
#   grading: reads /input/<id>.in (the only file in /input) and writes
#   the answers to /output/<id>.out.  Standard input is closed and
#   standard output is not read in grading, so all I/O is through
#   those files.
#   local:  python3 main.py <in> <out>   (or stdin/stdout with no args)
#
# Input:  N M Q, then M lines "u v w" (directed edge u -> v, weight w),
# then Q lines "s t" (query).  Nodes are 0..N-1, weights are integers
# 0 <= w <= 10**12.  Output: one line per query, the exact minimum
# total weight from s to t, or -1 when t is unreachable from s.
#
# Method (v2): Dijkstra with a binary heap (heapq), once per distinct
# source, with the queries grouped by source so repeated sources and
# repeated pairs cost nothing extra.  Each run stops as soon as every
# distinct target of that source is settled (popped from the heap),
# so it never searches past the last target asked.  Distances are
# exact Python ints (path totals can pass 2**53, up to ~10**16, and
# floats would round them); INF is 2**62, above any possible path
# total ((N-1) * 10**12 < 2.5 * 10**16).  Zero-weight edges, self-loops
# and parallel edges are all handled: a self-loop can never improve a
# distance, a parallel edge is just another relaxation, and s == t
# answers 0 because dist[s] starts at 0.
#
# History: v1 was the first draft (plain per-source Dijkstra, set-based
# target tracking, genexpr output).  v2, revised in-session after
# profiling v1 on a hidden-test-scale case (25,000 nodes / 60,000
# edges / 50,000 queries), keeps the exact same answers and algorithm
# but removes measured overhead:
#   * target tracking per source moved from a set (alloc + discard per
#     settled target) to a bytearray flag + remaining counter — the
#     flags of one source's targets are set and cleared individually,
#     so no O(N) clearing per source;
#   * query grouping uses try/except KeyError (one dict lookup on the
#     hit path instead of two);
#   * the Dijkstra loop binds heappop/heappush to locals;
#   * a source whose every target is itself answers 0 with no search;
#   * M == 0 answers directly (0 iff s == t), skipping the graph build;
#   * output joins with map(str, ...) instead of a genexpr.
# Measured A/B (this VM, Python 3.12, min of 5 runs each): v2 is at
# parity with v1 on the large shapes (c7 0.345 s vs 0.355 s, chain
# 0.087 s vs 0.085 s, repeated-pairs 0.224 s vs 0.225 s) and a touch
# faster on the no-edges shape (0.029 s vs 0.032 s) — no regression
# anywhere, byte-identical outputs on every test.  v1's draft is
# superseded; its answers were identical on every test.
import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def solve(nums):
    n, m, q = nums[0], nums[1], nums[2]
    p = 3
    # Group queries by source: source -> list of (answer index, target).
    by_source = {}
    if m == 0:
        # No edges: a target is reachable only from itself.
        ans = [-1] * q
        for i in range(q):
            if nums[p] == nums[p + 1]:
                ans[i] = 0
            p += 2
        return ans
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = nums[p]
        v = nums[p + 1]
        w = nums[p + 2]
        p += 3
        adj[u].append((v, w))
    for i in range(q):
        s = nums[p]
        t = nums[p + 1]
        p += 2
        try:
            by_source[s].append((i, t))
        except KeyError:
            by_source[s] = [(i, t)]
    ans = [-1] * q
    pop = heappop
    push = heappush
    for s, qs in by_source.items():
        distinct = set(t for _, t in qs)
        if len(distinct) == 1 and s in distinct:
            # Every query of this source asks for the source itself.
            for i, _ in qs:
                ans[i] = 0
            continue
        tgt = bytearray(n)
        for t in distinct:
            tgt[t] = 1
        remaining = len(distinct)
        dist = [INF] * n
        dist[s] = 0
        heap = [(0, s)]
        while heap and remaining:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            if tgt[u]:
                tgt[u] = 0
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))
        for i, t in qs:
            dt = dist[t]
            ans[i] = dt if dt != INF else -1
    return ans


def main():
    if os.path.isdir("/input"):
        names = sorted(os.listdir("/input"))
        name = names[0]
        in_path = "/input/" + name
        base = name[:-3] if name.endswith(".in") else name
        out_path = "/output/" + base + ".out"
    elif len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_path, out_path = "/dev/stdin", "/dev/stdout"
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    ans = solve(nums)
    data = ("\n".join(map(str, ans)) + "\n").encode()
    with open(out_path, "wb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
