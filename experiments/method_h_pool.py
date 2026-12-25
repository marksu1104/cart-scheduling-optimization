"""方法 H：路線庫法（禁忌搜尋 + 啟發式欄生成 + 潛水）。

把問題看成「選路線」：從一個路線庫挑幾條路線，每批 WIP 恰好在一條路線裡，路線數不超過推車數，總距離最短。
路線庫不列舉所有組合，只放搜尋時算過、而且不報廢的路線（同一組 WIP 只留最短的），所以每台推車載
10 批以上也能用。最便宜插入、初始解、禁忌搜尋都直接用 improved/ga_tabu_route.py，
但不用它的族群、交配與突變；產生新解的工作改由 1 到 3 負責。

先產生 30 個初始解，過程中算過的路線都進路線庫，之後重複：
1. 線性鬆弛。允許路線「選一部分」，用線性規劃求最短距離，並得到每批 WIP 的對偶價格 π：
   目前要多花多少距離才能送這一批。
2. 找新路線。reduced cost = 路線距離 − Σπ − μ（μ 是推車數限制的價格，≤ 0），負的代表比目前的組合划算。
   對線性鬆弛用到的每條路線，試著加一批、拿掉一批、換一批，把新路線記進路線庫。
3. 潛水。固定線性鬆弛用量最大的 3 條路線，剩下的 WIP 重解線性鬆弛並再找一次新路線，
   直到全部排完，得到一個完整的解。第二輪起加入隨機，每次潛到不同的解。
4. 禁忌搜尋改善這個解，算過的路線又進路線庫，讓下一輪的線性鬆弛更好。
每 5 輪和最後，另外用整數規劃（HiGHS）直接從 reduced cost 最小的路線挑一次。

和方法 G（列舉 + 欄生成）的差別：G 有全部的組合，所以能證明最佳；這裡只有算過的路線，
不能證明最佳，線性鬆弛值也不是真正的下界。
"""
import time
from itertools import islice

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

from methods import PENALTY                               # methods 會把 ../improved 加進搜尋路徑，要先匯入
from method_g_colgen import matrix, solve_ip
from ga_tabu_route import RouteGaTabu

FIX = 3                                                   # 潛水每一步固定幾條路線
NOISE = 0.3                                               # 潛水時加在路線用量（0 到 1）上的隨機值上限
COLUMNS = 2000                                            # 交給整數規劃的路線數
FIND, IP = 0.02, 0.03                                     # 每輪找新路線、每次整數規劃，最多用掉時間上限的比例
MAX_ROUTES = 3_000_000                                    # 路線庫上限，避免記憶體用完
EPS = 1e-6


class PoolSearch(RouteGaTabu):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert len(set(self.start.tolist())) == 1, "假設所有推車從同一地點出發，路線才能換到別台推車"
        self.row = {}                                     # 一組 WIP（用二進位表示的整數）→ 在路線庫的位置
        self.pool_cost, self.pool_route = [], []          # 每條路線的距離與事件（壓成 bytes 省記憶體）
        self.groups = np.empty((0, self.cap), dtype=np.int16)   # 每條路線的 WIP 編號，不足 cap 批用 n 補滿
        self.cache_read = 0                               # _exact_cache 已經讀到第幾筆

    # ------------------------------------------------------------ 路線庫
    def add(self, cost, route):
        """記錄一條路線，回傳它在路線庫的位置。"""
        key = 0
        for e in route:
            key |= 1 << (e >> 1)
        i = self.row.get(key)
        if i is None:
            i = self.row[key] = len(self.pool_cost)
            self.pool_cost.append(cost)
            self.pool_route.append(np.array(route, dtype=np.int16).tobytes())
        elif cost < self.pool_cost[i]:
            self.pool_cost[i] = cost
            self.pool_route[i] = np.array(route, dtype=np.int16).tobytes()
        return i

    def best_insert(self, c, r, w):
        cost, route = super().best_insert(c, r, w)
        # 4 批以內的路線本來就有快取，update_groups 再一次讀進來，這裡不重複記
        if cost < PENALTY and len(route) // 2 > self.exact_k and len(self.row) < MAX_ROUTES:
            self.add(cost, route)
        return cost, route

    def update_groups(self):
        """讀入新的快取，並把新增的路線轉成 groups 的列。"""
        for cost, route in islice(self._exact_cache.values(), self.cache_read, None):
            if cost < PENALTY:
                self.add(cost, route)
        self.cache_read = len(self._exact_cache)
        new = self.pool_route[len(self.groups):]
        if not new:
            return
        ev = np.frombuffer(b"".join(new), dtype=np.int16)
        size = np.array([len(b) // 4 for b in new])       # 一批 WIP 有 2 個事件，每個事件 2 bytes
        rows = np.repeat(np.arange(len(new)), size)
        cols = np.arange(len(rows)) - np.repeat(np.cumsum(size) - size, size)
        g = np.full((len(new), self.cap), self.n, dtype=np.int16)
        g[rows, cols] = ev[ev % 2 == 0] // 2              # 偶數事件是取貨，每批剛好一次
        self.groups = np.concatenate((self.groups, g))

    def solution(self, chosen):
        """路線庫的位置 → (每台推車的路線, 每台推車的成本)，其餘推車是空的。"""
        empty = self.m - len(chosen)
        routes = [np.frombuffer(self.pool_route[i], dtype=np.int16).tolist() for i in chosen]
        return routes + [[] for _ in range(empty)], [int(self.pool_cost[i]) for i in chosen] + [0] * empty

    # ------------------------------------------------------------ 1. 線性鬆弛
    def relax(self, free, carts, start=None):
        """只排 free（布林陣列）裡的 WIP、只剩 carts 台推車。start：一開始放進線性規劃的路線。
        回傳 (最佳值, π, μ, 線性規劃裡的路線, 每條的用量, 下次的 start)。"""
        self.update_groups()
        n, wips = self.n, np.flatnonzero(free)
        k = len(wips)
        ok = np.flatnonzero(np.append(free, True)[self.groups].all(axis=1))   # 不含已排定 WIP 的路線
        G, cost = self.groups[ok], np.array(self.pool_cost, dtype=np.int64)[ok]
        use = np.argsort(cost / (G < n).sum(axis=1), kind="stable")[:20 * k]  # 平均每批距離最短的
        if start is not None:
            use = np.union1d(use, np.flatnonzero(np.isin(ok, start)))
        while True:
            A = matrix(G[use], n)
            # 另外放 k 個成本 10000 的人工變數，保證一定有解
            lp = linprog(np.append(cost[use], np.full(k, PENALTY)),
                         A_eq=sp.hstack((A[wips], sp.identity(k)), format="csr"), b_eq=np.ones(k),
                         A_ub=sp.hstack((A[n:], sp.csr_matrix((1, k))), format="csr"), b_ub=[carts], method="highs")
            pi = np.full(n + 1, -np.inf)                  # 已排定的 WIP 價格為負無限大，找新路線時不會加進去
            pi[wips], pi[n] = lp.eqlin.marginals, 0.0     # 補滿用的編號 n 價格為 0
            mu = min(lp.ineqlin.marginals[0], 0.0)
            rc = cost - mu - pi[G].sum(axis=1)
            worst = np.argsort(rc, kind="stable")[:20 * k]
            worst = worst[rc[worst] < -EPS]
            if not len(worst):
                break
            use = np.union1d(use, worst)
        nearby = ok[use[np.argsort(rc[use], kind="stable")[:30 * n]]]
        return lp.fun, pi, mu, ok[use], lp.x[:len(use)], nearby

    # ------------------------------------------------------------ 2. 找新路線
    def find_routes(self, pi, mu, basic, until):
        """對 basic 的每條路線加一批、拿掉一批、換一批。回傳有沒有找到 reduced cost 為負的路線。"""
        found = False
        for i in self.rng.sample(basic.tolist(), len(basic)):
            if time.time() > until:
                break
            route = np.frombuffer(self.pool_route[i], dtype=np.int16).tolist()
            inside = self.wips_of(route)
            starts = [(self.pool_cost[i], route)]         # 加一批：從原路線開始；換一批：從拿掉一批的路線開始
            if len(inside) > 1:
                shorter = [self.remove(route, w) for w in inside]
                starts += [(self.route_cost(0, r), r) for r in shorter]
            for c, r in starts:
                if c >= PENALTY:
                    continue
                reduced = c - mu - sum(pi[w] for w in self.wips_of(r))
                if reduced < -EPS:
                    self.add(c, r)
                    found = True
                if len(r) // 2 >= self.cap:
                    continue
                for w in np.flatnonzero(pi[:self.n] > reduced + EPS).tolist():   # π 不夠大的，加了也不會變負
                    if w not in inside:
                        new_cost, _ = self.best_insert(0, r, w)                  # 會自動記進路線庫
                        found = found or reduced + new_cost - c - pi[w] < -EPS
        return found

    # ------------------------------------------------------------ 3. 潛水
    def dive(self, noise):
        """每一步固定用量最大的 FIX 條路線，剩下的重解。回傳路線庫的位置；排不完時回傳 None。"""
        free, chosen, start = np.ones(self.n, dtype=bool), [], None
        while free.any():
            carts = self.m - len(chosen)
            _, pi, mu, cols, x, start = self.relax(free, carts, start)
            if time.time() < self.stop and self.find_routes(pi, mu, cols[x > EPS], self.stop):
                _, pi, mu, cols, x, start = self.relax(free, carts, start)
            cols, x = cols[x > EPS], x[x > EPS]
            score = x + noise * np.array([self.rng.random() for _ in x])
            fixed = 0
            for j in np.argsort(-score, kind="stable"):
                wips = [w for w in self.groups[cols[j]] if w < self.n]
                if (fixed < FIX or x[j] > 1 - EPS) and free[wips].all():
                    free[wips] = False
                    chosen.append(int(cols[j]))
                    fixed += 1
            if not fixed or len(chosen) > self.m:
                return None
        return chosen

    # ------------------------------------------------------------ 整數規劃
    def pick_routes(self, best, seconds):
        """從 reduced cost 最小的 COLUMNS 條路線，加上 best 用到的路線，挑出最好的一組。沒有更好的就回傳 best。"""
        now = [self.add(c, r) for r, c in zip(*best) if r] if sum(best[1]) < PENALTY else []
        nearby = self.relax(np.ones(self.n, dtype=bool), self.m)[5]
        js = np.union1d(nearby[:COLUMNS], now).astype(np.int64)
        cost = np.array(self.pool_cost, dtype=np.int64)[js]
        ip = solve_ip(self.groups[js], cost, self.n, self.m, seconds)
        if ip.x is None or cost[ip.x > 0.5].sum() >= sum(best[1]):
            return best
        return self.solution(js[ip.x > 0.5])

    # ------------------------------------------------------------ 主流程
    def search(self, limit):
        """limit：秒數上限。"""
        t0 = time.time()
        self.stop = t0 + limit * 0.92                     # 留 8% 給最後一次整數規劃和禁忌搜尋
        best = min((self.new_solution() for _ in range(self.pop_size)), key=lambda s: sum(s[1]))
        everything, start, stall, rounds = np.ones(self.n, dtype=bool), None, 0, 0
        self.history = [(round(time.time() - t0, 2), sum(best[1]))]
        while time.time() < self.stop and stall < self.earlier_ga_stop:       # 連續 30 輪沒有進步就停
            before = sum(best[1])
            until = min(self.stop, time.time() + limit * FIND)
            value, pi, mu, cols, x, start = self.relax(everything, self.m, start)
            while time.time() < until and self.find_routes(pi, mu, cols[x > EPS], until):
                value, pi, mu, cols, x, start = self.relax(everything, self.m, start)
            chosen = self.dive(NOISE if rounds else 0.0)
            rounds += 1
            if chosen is not None:
                sol, cost = self.tabu_search(self.solution(chosen), self.stop)
                if cost < sum(best[1]):
                    best = sol
            if rounds % 5 == 0:
                best = self.pick_routes(best, limit * IP)
            stall = 0 if sum(best[1]) < before else stall + 1
            self.history.append((round(time.time() - t0, 2), sum(best[1])))
        best = self.pick_routes(best, limit * IP)
        best, cost = self.tabu_search(best, max(t0 + limit, time.time() + 1))
        self.history.append((round(time.time() - t0, 2), cost))
        self.best_routes, self.best_fit = best[0], cost
        self.execution_time = time.time() - t0
        return {"rounds": rounds, "pool": len(self.pool_cost), "pool_lp": round(float(value), 1)}


def run(data, cap, seed, limit, out_xlsx):
    s = PoolSearch(data, seed=seed, batch_capacity=cap)
    info = s.search(limit)
    s.save_results(out_xlsx)
    r = s.analyze_results()
    r.update(info, hit_limit=r["seconds"] >= limit, history=s.history)
    r["first_hit_sec"] = next(t for t, v in s.history if v == s.best_fit)
    return r
