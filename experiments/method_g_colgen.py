"""方法 G：精確法（列舉 + 欄生成 + 切平面，HiGHS）。

和方法 C 解同一個整數規劃：每個組合（一台推車負責的 WIP）一個 0-1 變數，每批 WIP 恰好被一個組合涵蓋，
組合數不超過推車數。C 把全部組合交給求解器，80 批、容量 4 就解不出來；G 先證明大部分組合不可能出現在更好的解，
只把剩下的交給求解器。

1. 每個組合的成本。只考慮不報廢的路線：一條路線的距離就是抵達時間（不能等待），所以「已完成的事件集合、
   最後一個事件」相同時只要留最早抵達的，用動態規劃就能算出最短的準時路線，不必試過全部取送順序。
   沒有準時路線的組合直接刪除。最後的解成本小於 10000 時，任何有報廢的解都更差，所以不影響最佳性。
2. 線性鬆弛用欄生成求解。先用少數組合解線性規劃，得到每批 WIP 的對偶價格 π 和推車數限制的對偶價格 μ（≤ 0），
   再算全部組合的 reduced cost = 成本 − Σπ − μ，把最負的加進來重解，直到沒有負的。
   此時 LB = Σπ + 推車數 × μ 是下界，而且任何解的成本 ≥ LB + 它用到的組合的 reduced cost 總和。
3. 先只用 reduced cost 很小的組合做整數規劃，很快得到一個好的解 z。
4. 證明。想找成本 ≤ z − 1 的解，只需要 reduced cost ≤ z − 1 − LB 的組合，其他的可以刪除。
   再加切平面把 LB 往上推，能刪掉更多：任三批 WIP 最多只有一個組合包含其中兩批以上
   （兩個這樣的組合至少要用到 4 批次，但三批各只能用一次）。
   LB > z − 1，或剩下的組合找不到更好的解，z 就是最佳解。
   剩下的組合還很多時，先只解 reduced cost 最小的 3000 個；解有進步就用新的 z 重新刪一次，最後才解全部。
"""
import itertools
import math
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from methods import PENALTY, Instance, exact_size, legal_orders

LATE = 10 ** 6                                            # 代表「沒有準時的路線」
QUICK_SEC = 60                                            # 只是要一個更好的解、還不用證明時的求解時間
FEW = 3000


# ------------------------------------------------------------ 1. 組合與成本
def shortest_on_time(I, S):
    """S：每列一個組合（k 個 WIP 編號）。回傳每個組合不報廢的最短距離，沒有則 ≥ LATE。"""
    n, k = I.n, S.shape[1]
    loc = np.concatenate((I.src, I.dst))                  # 節點 w 是取貨點、n + w 是送貨點
    N = I.D[np.ix_(loc, loc)].astype(np.int32)
    first = I.D[I.start, loc].astype(np.int32)
    node = [S[:, e % k] + n * (e // k) for e in range(2 * k)]   # 事件 e：< k 是取貨，≥ k 是送貨
    leg = {(a, b): N[node[a], node[b]] for a in range(2 * k) for b in range(2 * k) if a != b}
    # level[(已完成的事件, 最後一個事件)] = 最早抵達時間；已完成的事件用二進位表示
    level = {(1 << e, e): first[node[e]] for e in range(k)}
    for _ in range(2 * k - 1):
        nxt = {}
        for (done, last), t in level.items():
            for e in range(2 * k):
                if done >> e & 1 or (e >= k and not done >> (e - k) & 1):   # 做過了，或還沒取貨就要送
                    continue
                key, arrive = (done | 1 << e, e), t + leg[last, e]
                nxt[key] = np.minimum(nxt[key], arrive) if key in nxt else arrive
        for (_, e), t in nxt.items():
            if e >= k:
                t[t > I.q[S[:, e - k]]] = LATE
        level = nxt
    return np.minimum.reduce(list(level.values()))


def on_time_groups(I, cap):
    """列出所有「有準時路線」的組合。回傳 (組合陣列，不足 cap 批的用 n 補滿；最短距離)。"""
    n, groups, costs = I.n, [], []
    for k in range(1, min(cap, n) + 1):
        for a in range(n - k + 1):                        # 以最小的 WIP 編號分批，避免一次佔用太多記憶體
            size = math.comb(n - a - 1, k - 1)
            rest = itertools.chain.from_iterable(itertools.combinations(range(a + 1, n), k - 1))
            rest = np.fromiter(rest, dtype=np.int64, count=size * (k - 1)).reshape(size, k - 1)
            S = np.column_stack((np.full(size, a), rest))
            c = shortest_on_time(I, S)
            ok = c < LATE
            g = np.full((int(ok.sum()), cap), n, dtype=np.int16)
            g[:, :k] = S[ok]
            groups.append(g)
            costs.append(c[ok])
    return np.concatenate(groups), np.concatenate(costs)


# ------------------------------------------------------------ 2. 線性鬆弛
def in_cut(G, n, cut):
    """每個組合是否包含 cut 這三批中的兩批以上。"""
    member = np.zeros(n + 1, dtype=np.int8)
    member[list(cut)] = 1
    return member[G].sum(axis=1) >= 2


def matrix(G, n, cuts=()):
    """限制矩陣：前 n 列是每批 WIP，第 n 列是推車數，之後每個切平面一列；每個組合一欄。"""
    r, c = np.nonzero(G < n)
    rows, cols = [G[r, c].astype(np.int64), np.full(len(G), n)], [r, np.arange(len(G))]
    for i, cut in enumerate(cuts):
        hit = np.flatnonzero(in_cut(G, n, cut))
        rows.append(np.full(len(hit), n + 1 + i))
        cols.append(hit)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + 1 + len(cuts), len(G)))


def relax(G, cost, n, m, cuts, use):
    """欄生成。use：一開始放進線性規劃的組合。回傳 (下界, 全部組合的 reduced cost, 鬆弛解, 最後的 use)。"""
    limits = np.append(m, np.ones(len(cuts)))
    hits = [np.flatnonzero(in_cut(G, n, cut)) for cut in cuts]
    while True:
        A = matrix(G[use], n, cuts)
        # 另外放 n 個成本 10000 的人工變數，保證一定有解
        lp = linprog(np.append(cost[use], np.full(n, PENALTY)),
                     A_eq=sp.hstack((A[:n], sp.identity(n)), format="csr"), b_eq=np.ones(n),
                     A_ub=sp.hstack((A[n:], sp.csr_matrix((len(limits), n))), format="csr"), b_ub=limits, method="highs")
        pi = np.append(lp.eqlin.marginals, 0.0)           # 補滿用的編號 n 價格為 0
        mu = np.minimum(lp.ineqlin.marginals, 0.0)
        rc = cost - mu[0]
        for j in range(G.shape[1]):
            rc -= pi[G[:, j]]
        for hit, price in zip(hits, mu[1:]):
            rc[hit] -= price
        if rc.min() >= -1e-7:
            break
        worst = np.argpartition(rc, min(50 * n, len(rc) - 1))[:50 * n]
        use = np.union1d(use, worst[rc[worst] < -1e-7])
    x = np.zeros(len(G))
    x[use] = lp.x[:len(use)]
    return pi.sum() + mu @ limits + m * min(rc.min(), 0.0), rc, x, use   # 最後一項扣掉數值誤差，保證是下界


def find_cuts(G, x, n, most=150):
    """找出鬆弛解 x 違反的切平面（三批 WIP），違反最多的在前。"""
    pair, triple = np.zeros((n, n)), np.zeros((n, n, n))
    for j in np.flatnonzero(x > 1e-6):
        w = [int(v) for v in G[j] if v < n]               # 由小到大
        for a, b in itertools.combinations(w, 2):
            pair[a, b] += x[j]
        for t in itertools.combinations(w, 3):
            triple[t] += x[j]
    # 包含 a、b、c 中兩批以上的組合用量 = 三個兩兩用量相加，三批都包含的被算了 3 次，扣掉 2 次
    total = pair[:, :, None] + pair[:, None, :] + pair[None, :, :] - 2 * triple
    a, b, c = np.ogrid[:n, :n, :n]
    total[~((a < b) & (b < c))] = 0
    order = np.argsort(total, axis=None)[::-1][:most]
    return [tuple(int(v) for v in np.unravel_index(i, total.shape)) for i in order if total.flat[i] > 1.02]


# ------------------------------------------------------------ 3、4. 整數規劃與證明
def solve_ip(G, cost, n, m, limit):
    return milp(cost, integrality=np.ones(len(G)), bounds=Bounds(0, 1),
                constraints=LinearConstraint(matrix(G, n), np.append(np.ones(n), 0), np.append(np.ones(n), m)),
                options={"time_limit": max(limit, 1), "mip_rel_gap": 0})


def candidates(G, cost, n, m, lb, rc, x, target):
    """刪掉不可能出現在「成本 ≤ target 的解」裡的組合，並用切平面提高下界。回傳 (剩下的組合, 成本, reduced cost, 下界)。"""
    cuts = []
    while True:
        keep = (rc <= target - lb + 1e-6) | (x > 1e-6)    # 鬆弛解用到的留著，下一次線性規劃才有起點
        G, cost, rc, x = G[keep], cost[keep], rc[keep], x[keep]
        new = [c for c in find_cuts(G, x, n) if c not in cuts]
        if lb > target or not new:
            return G, cost, rc, lb
        cuts += new
        lb, rc, x, _ = relax(G, cost, n, m, cuts, np.argsort(rc, kind="stable")[:50 * n])


def on_time_route(I, members, length):
    """找出這個組合距離等於 length 而且準時的取送順序。"""
    for order in legal_orders(len(members)):
        loc, t = I.start, 0
        for is_d, slot in order:
            w = members[slot]
            nxt = I.dst[w] if is_d else I.src[w]
            t += int(I.D[loc, nxt])
            loc = nxt
            if is_d and t > I.q[w]:
                break
        else:
            if t == length:
                return [(members[slot], is_d) for is_d, slot in order]


def run(data, cap, limit, out_xlsx, max_groups=30_000_000):
    """limit：從開始算起的秒數上限（列舉與線性鬆弛不會中斷，整數規劃用剩下的時間）。"""
    I = Instance(data)
    n, m = I.n, I.m
    size, _ = exact_size(n, cap)
    if size > max_groups:
        return {"status": "SKIPPED", "variables": size, "note": f"組合數 {size:,} 超過上限 {max_groups:,}"}
    t0 = time.time()
    G, cost = on_time_groups(I, cap)
    info = {"variables": size, "on_time_groups": len(G), "enum_sec": round(time.time() - t0, 2)}
    lb0, rc, x, _ = relax(G, cost, n, m, [], np.argsort(cost, kind="stable")[:20 * n])
    info.update(lp_bound=round(float(lb0), 3), lp_sec=round(time.time() - t0, 2))

    # 3. 先拿到一個好的解：reduced cost 門檻從下界的 0.4% 開始，沒有解就加倍
    delta, z = 0.004 * lb0, None
    while z is None and time.time() - t0 < limit:
        few = np.flatnonzero(rc <= delta)
        ip = solve_ip(G[few], cost[few], n, m, min(QUICK_SEC, limit - (time.time() - t0)))
        if ip.x is not None:
            best = few[ip.x > 0.5]
            z = int(cost[best].sum())
            chosen, lengths = G[best], cost[best]
        delta *= 2
    info["first_solution"], info["first_sec"] = z, round(time.time() - t0, 2)
    if z is None:
        return info | {"status": "NO_SOLUTION", "seconds": info["first_sec"], "bound": math.ceil(lb0 - 1e-6)}

    # 4. 證明沒有成本 ≤ z − 1 的解，或找到它
    bound, proven, tried = lb0, z <= lb0 + 1e-6, None
    while not proven:
        if tried != z:                                    # z 有進步，重新刪一次
            g, c, r, bound = candidates(G, cost, n, m, lb0, rc, x, z - 1)
            info["candidates"], info["cut_bound"] = len(g), round(float(bound), 3)
            if bound > z - 1 + 1e-6:
                proven = True
                break
        quick = tried != z and len(g) > FEW
        tried = z
        js = np.argsort(r, kind="stable")[:FEW] if quick else np.arange(len(g))
        left = limit - (time.time() - t0)
        # 放進目前的解，求解器才有比較基準
        gs, cs = np.concatenate((g[js], chosen)), np.append(c[js], lengths)
        ip = solve_ip(gs, cs, n, m, min(QUICK_SEC, left) if quick else left)
        if ip.x is not None and round(ip.fun) < z:
            best = ip.x > 0.5
            z = int(cs[best].sum())
            chosen, lengths = gs[best], cs[best]
        if not quick:
            proven = ip.status == 0                       # 剩下的組合已解到最佳
            bound = max(bound, ip.mip_dual_bound or 0)
            break
    info.update(status="OPTIMAL" if proven else "FEASIBLE", seconds=round(time.time() - t0, 2),
                bound=z if proven else min(z, math.ceil(bound - 1e-6)))

    routes = [on_time_route(I, [int(w) for w in g if w < n], length) for g, length in zip(chosen, lengths)]
    routes += [[] for _ in range(m - len(routes))]
    f, rej, dist, used = I.write(routes, out_xlsx)
    info.update(fitness=f, rejections=rej, distance=dist, carts_used=used)
    return info
