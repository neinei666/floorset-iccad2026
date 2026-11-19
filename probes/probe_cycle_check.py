def rels(rects):
    n = len(rects)
    edges = []
    for i in range(n):
        xi, yi, wi, hi = rects[i]
        for j in range(i+1, n):
            xj, yj, wj, hj = rects[j]
            dx = max(xj-(xi+wi), xi-(xj+wj))
            dy = max(yj-(yi+hi), yi-(yj+hj))
            if dx > 1e-9 and dx >= dy:
                edges.append((i, j) if xi < xj else (j, i))
            elif dy > 1e-9:
                edges.append((i, j) if yi < yj else (j, i))
    return edges

def has_cycle(n, edges):
    adj = {i: [] for i in range(n)}
    for a, b in edges: adj[a].append(b)
    state = [0]*n
    def dfs(u):
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1: return True
            if state[v] == 0 and dfs(v): return True
        state[u] = 2
        return False
    return any(state[u] == 0 and dfs(u) for u in range(n))

# 2x2 mosaic grid
grid = [(0,0,1,1),(1,0,1,1),(0,1,1,1),(1,1,1,1)]
# pinwheel (non-mosaic)
pin = [(0,0,2,1),(2,0,1,2),(1,2,2,1),(0,1,1,2)]
for name, r in (("2x2 grid", grid), ("pinwheel", pin)):
    e = rels(r)
    print(name, "edges", e, "cycle:", has_cycle(len(r), e))
