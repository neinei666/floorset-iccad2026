// Deterministic simulated annealing on rows. The model's decoded rows and
// pinned coordinates are inputs. No baseline data is used in this library.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;

namespace {
constexpr int N = 160;
constexpr double eps = 1e-9;
struct Rect {
    double x, y, w, h;
    double r() const { return x + w; }
    double t() const { return y + h; }
};
struct Edge {
    int i, j;
    double w;
};
struct Row {
    double scale = 1.;
    int n = 0;
    int a[N];
};
struct State {
    Row row[N];
    double width, ratio;
};
// Progressive searches start with wire length and tighten packing in two
// subsequent phases. The pin-aware schedules include a continuous incentive
// to approach the furthest anchored top and right edges.
struct Schedule {
    unsigned seed;
    double temp[3], area[3], soft[3], anchor;
    int flexiblePhase;
};
constexpr Schedule plans[] = {
    {8027, {.0028, .0011, .00075}, {.12, .38, .75}, {.4, 1, 1}, 0., 2},
    {93560, {.0016, .00075, .00040}, {.06, .21, .52}, {.22, .8, 1}, .38, 1},
    {9623, {.00145, .00075, .00040}, {.055, .28, .58}, {.35, .8, 1}, .95, 0},
    {22113, {.00115, .00051, .00024}, {.035, .16, .39}, {.17, .72, 1}, .42, 1}};
struct Solver {
    const Schedule *plan = nullptr;
    bool aimW = false, aimH = false;
    int phase = 0;
    int n, nr, denom, steps;
    // 0 = v10b; 1 = v11 fast; 2 = v11; 3 = independent v12 candidate with edge stacking from the
    // start.
    int refine = 0;
    vector<int> movableSides;
    State winner{};
    double record = 1e20;
    void remember(const State &s, double cost) {
        record = cost;
        copy(p, p + n, best);
        winner.width = s.width;
        winner.ratio = s.ratio;
        for (int k = 0; k < nr; k++) {
            winner.row[k].scale = s.row[k].scale;
            winner.row[k].n = s.row[k].n;
            copy_n(s.row[k].a, s.row[k].n, winner.row[k].a);
        }
    }
    int mask[N], master[N], group[N];
    bool lock[N], pinned[N], shape[N]{};
    double area[N], x[N], y[N], minW = 0, minH = 0, baseWL, baseA;
    Rect ref[N], p[N], best[N];
    vector<int> pins, freeblocks, groups[N], clusterIds, sides, sideList[16];
    vector<Edge> edges, terms;
    const double *pads;
    mt19937 gen{314159};
    int rnd(int len) { return int((uint64_t(gen()) * len) >> 32); }
    double uniform() { return (gen() + .5) * 2.3283064365386963e-10; }
    double wire() {
        for (int i = 0; i < n; i++) {
            x[i] = p[i].x + p[i].w * .5;
            y[i] = p[i].y + p[i].h * .5;
        }
        double z = 0;
        for (auto e : edges)
            z += e.w * (abs(x[e.i] - x[e.j]) + abs(y[e.i] - y[e.j]));
        for (auto e : terms)
            z += e.w * (abs(x[e.j] - pads[2 * e.i]) + abs(y[e.j] - pads[2 * e.i + 1]));
        return z;
    }

    // For every group count components in the positive-length contact graph.
    int violations(double w, double h) {
        int v = 0;
        for (int i : sides) {
            auto &b = p[i];
            int m = mask[i];
            if (((m & 1) && abs(b.x) >= 1e-6) || ((m & 2) && abs(b.r() - w) >= 1e-6) ||
                ((m & 4) && abs(b.t() - h) >= 1e-6) || ((m & 8) && abs(b.y) >= 1e-6))
                v++;
        }
        int parent[N];
        for (int g : clusterIds) {
            auto &ids = groups[g];
            v += int(ids.size()) - 1;
            for (int i : ids) {
                parent[i] = i;
                for (int j : ids) {
                    if (j == i)
                        break;
                    auto &a = p[i];
                    auto &b = p[j];
                    double dx = min(a.r(), b.r()) - max(a.x, b.x);
                    if (dx < 0)
                        continue;
                    double dy = min(a.t(), b.t()) - max(a.y, b.y);
                    if (dy < 0 || (dx == 0 && dy == 0))
                        continue;
                    int u = i, t = j;
                    while (u != parent[u])
                        u = parent[u];
                    while (t != parent[t])
                        t = parent[t];
                    if (u != t) {
                        parent[u] = t;
                        v--;
                    }
                }
            }
        }
        return v;
    }
    // Log of the score proxy scaled by the v9c seed. MIB sizes are tied
    // throughout the walk so that their constant penalty can be omitted.
    double cost(double w, double h) {
        if (plan) {
            const double over = (aimW ? (w - minW) / w : 0) + (aimH ? (h - minH) / h : 0);
            const double packing = w * h / baseA + plan->anchor * over;
            return .5 * (wire() / baseWL + plan->area[phase] * packing) +
                   plan->soft[phase] * 2. * violations(w, h) / denom;
        }
        return log(.5 * (wire() / baseWL + w * h / baseA)) + 2. * violations(w, h) / denom;
    }

    // Pack left to right. Raise the row if a pinned obstacle consumes space.
    // A row may be wider than the trial width; the cost uses the actual bbox.
    double decode(const State &s, bool stack = false) {
        double W = s.width, bottom = 0, right = minW;
        int obstacles[N];
        for (int k = 0; k < nr; k++) {
            auto &r = s.row[k];
            double fw = 0, height = 0, fa = 0;
            for (int z = 0; z < r.n; z++) {
                int i = r.a[z];
                if (shape[i]) {
                    p[i].w = ref[i].w * s.ratio;
                    p[i].h = ref[i].h / s.ratio;
                }
                if (lock[i]) {
                    fw += p[i].w;
                    height = max(height, p[i].h);
                } else
                    fa += area[i];
            }
            double room = W * r.scale - fw;
            if (fa > 0)
                height = max(height, fa / max(.25 * W, room));
            int count = 0;
            // The set of obstacles is monotone as height grows.
            for (int trial = 0; trial < 3; trial++) {
                count = 0;
                double occupied = 0, last = 0;
                for (int i : pins)
                    if (p[i].y < bottom + height - eps && p[i].t() > bottom + eps) {
                        obstacles[count++] = i;
                        occupied += max(0., min(W, p[i].r()) - max(last, p[i].x));
                        last = max(last, p[i].r());
                    }
                double newh = max(height, fa / max(.25 * W, room - occupied));
                if (newh == height || trial == 2)
                    break;
                height = newh;
            }
            double cursor = 0;
            for (int z = 0; z < r.n; z++) {
                int i = r.a[z];
                Rect &b = p[i];
                // A pair of adjacent free blocks that need the same edge
                // may share a column. Their joint area determines the width.
                int mate = -1;
                if (stack && z + 1 < r.n && !lock[i]) {
                    int j = r.a[z + 1];
                    if (!lock[j] && ((z == 0 && (mask[i] & mask[j] & 1)) ||
                                     (z + 2 == r.n && (mask[i] & mask[j] & 2))))
                        mate = j;
                }
                if (!lock[i]) {
                    b.h = height;
                    b.w = (area[i] + (mate < 0 ? 0. : area[mate])) / height;
                }
                b.y = bottom;
                if (k == nr - 1 && (mask[i] & 4) && height > b.h + eps)
                    b.y = bottom + height - b.h;
                for (int q = 0; q < count; q++) {
                    auto &a = p[obstacles[q]];
                    if (a.x >= cursor + b.w - eps)
                        break;
                    if (a.r() > cursor + eps && a.y < b.t() - eps && a.t() > b.y + eps)
                        cursor = a.r();
                }
                b.x = cursor;
                cursor = b.r();
                if (mate >= 0) {
                    int low = i, high = mate;
                    if ((mask[i] & 4) || (mask[mate] & 8))
                        swap(low, high);
                    double width = b.w;
                    p[low] = {b.x, bottom, width, area[low] / width};
                    p[high] = {b.x, p[low].t(), width, area[high] / width};
                    z++;
                }
            }
            bottom += height;
            right = max(right, cursor);
        }
        double high = max(bottom, minH);
        for (int k = 0; k < nr; k++) {
            auto &r = s.row[k];
            if (!r.n)
                continue;
            int i = r.a[r.n - 1];
            auto &b = p[i];
            if (!(mask[i] & 2) || right - b.r() < eps)
                continue;
            int peer = -1;
            if (stack && r.n >= 2) {
                int j = r.a[r.n - 2];
                if (p[j].x == b.x && p[j].w == b.w && (mask[j] & 2))
                    peer = j;
            }
            double nx = right - b.w;
            bool ok = true;
            for (int j : pins) {
                auto &a = p[j];
                if (a.r() > nx + eps && a.x < right - eps &&
                    a.t() > (peer < 0 ? b.y : min(b.y, p[peer].y)) + eps &&
                    a.y < (peer < 0 ? b.t() : max(b.t(), p[peer].t())) - eps) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                b.x = nx;
                if (peer >= 0)
                    p[peer].x = nx;
            }
        }
        return cost(right, high);
    }

    // Turn a rectangular pair of soft blocks into a horizontal or vertical cut.
    // For blocks with slack, also try each end of their available interval.
    // Never expand the chosen envelope.
    void polish_geometry() {
        copy(best, best + n, p);
        double W = 0, H = 0;
        for (int i = 0; i < n; i++) {
            W = max(W, p[i].r());
            H = max(H, p[i].t());
        }
        double cur = cost(W, H);
        for (int pass = 0; pass < 3; pass++) {
            double before = cur;
            for (int i : freeblocks) {
                for (int j : freeblocks) {
                    if (j <= i || lock[i] || lock[j])
                        continue;
                    Rect a = p[i], b = p[j];
                    bool horizontal = a.y == b.y && a.h == b.h && (a.r() == b.x || b.r() == a.x);
                    bool vertical = a.x == b.x && a.w == b.w && (a.t() == b.y || b.t() == a.y);
                    if (!horizontal && !vertical)
                        continue;
                    double x0 = min(a.x, b.x), y0 = min(a.y, b.y);
                    double w = max(a.r(), b.r()) - x0, h = max(a.t(), b.t()) - y0;
                    Rect ai = a, bj = b;
                    for (int axis = 0; axis < 2; axis++)
                        for (int k : {i, j}) {
                            int l = k == i ? j : i;
                            if (axis == 0) {
                                p[k] = {x0, y0, area[k] / h, h};
                                p[l] = {p[k].r(), y0, area[l] / h, h};
                            } else {
                                p[k] = {x0, y0, w, area[k] / w};
                                p[l] = {x0, p[k].t(), w, area[l] / w};
                            }
                            double t = cost(W, H);
                            if (t < cur - 1e-10) {
                                cur = t;
                                ai = p[i];
                                bj = p[j];
                            }
                        }
                    p[i] = ai;
                    p[j] = bj;
                }
                for (int axis = 0; axis < 2; axis++) {
                    Rect a = p[i];
                    double lo = 0, hi = (axis ? H - a.h : W - a.w);
                    for (int j = 0; j < n; j++)
                        if (j != i) {
                            auto &b = p[j];
                            if (axis == 0) {
                                if (min(b.t(), a.t()) <= max(b.y, a.y) + eps)
                                    continue;
                                if (b.r() <= a.x + eps)
                                    lo = max(lo, b.r());
                                if (b.x >= a.r() - eps)
                                    hi = min(hi, b.x - a.w);
                            } else {
                                if (min(b.r(), a.r()) <= max(b.x, a.x) + eps)
                                    continue;
                                if (b.t() <= a.y + eps)
                                    lo = max(lo, b.t());
                                if (b.y >= a.t() - eps)
                                    hi = min(hi, b.y - a.h);
                            }
                        }
                    if (hi - lo < 1e-7)
                        continue;
                    Rect save = a;
                    for (double z : {lo, hi, (lo + hi) * .5}) {
                        if (axis)
                            p[i].y = z;
                        else
                            p[i].x = z;
                        double t = cost(W, H);
                        if (t < cur - 1e-10) {
                            cur = t;
                            save = p[i];
                        }
                    }
                    p[i] = save;
                }
            }
            if (before == cur)
                break;
        }
        copy(p, p + n, best);
    }

    void run(State &s) {
        copy(ref, ref + n, p);
        copy(p, p + n, best);
        double W = 0, H = 0;
        for (int i = 0; i < n; i++) {
            W = max(W, p[i].r());
            H = max(H, p[i].t());
        }
        baseWL = max(1e-15, wire());
        baseA = W * H;
        record = cost(W, H);
        s.width = W;
        s.ratio = 1;
        if (refine)
            remember(s, record);

        if (refine >= 3) {
            if (minW > .68 * W && minW <= W && any_of(pins.begin(), pins.end(), [&](int i) {
                    return (mask[i] & 2) && ref[i].r() == minW;
                }))
                s.width = minW;
            if (plan) {
                for (int i : pins) {
                    aimW |= (mask[i] & 2) && ref[i].r() == minW;
                    aimH |= (mask[i] & 4) && ref[i].t() == minH;
                }
            }
            gen.seed(plan ? plan->seed : 8027);
        }
        double cur = decode(s, refine >= 3);
        if (cur < record || refine >= 3) {
            remember(s, cur);
        }
        // row and rank maps, updated only after accepted moves
        int row[N], rank[N];
        auto index = [&](int k) {
            auto &r = s.row[k];
            for (int u = 0; u < r.n; u++) {
                row[r.a[u]] = k;
                rank[r.a[u]] = u;
            }
        };
        for (int k = 0; k < nr; k++)
            index(k);
        // Perturb width, shared aspect ratio, or row membership. Prefer
        // putting disconnected peers side by side and swapping like edges.
        double temp = plan          ? plan->temp[0]
                      : refine == 3 ? .0022
                                    : .0035,
               rate = pow(.000075 / temp, 1. / steps);

        const int budget = plan          ? steps / 2
                           : refine == 3 ? 3300
                           : refine >= 2 ? 5500
                           : refine == 1 ? 1800
                                         : 0;
        const int widthSteps = plan ? steps / 2 : refine == 3 ? 6500 : refine >= 2 ? 11000 : 0;
        // Each refinement starts at the best state so far. Geometry changes
        // only in the following passes. Keep the original best legal layout.
        for (int iter = 0; iter < steps + budget + widthSteps; iter++, temp *= rate) {
            bool polish = iter >= steps || refine >= 3;
            if (iter == steps) {
                if (plan) {
                    phase = 1;
                    record = 1e20;
                }
                s = winner;
                for (int k = 0; k < nr; k++)
                    index(k);
                temp = plan ? plan->temp[1] : refine == 3 ? .0011 : .0017;
                rate = pow(.000035 / temp, 1. / budget);
                cur = decode(s, true);
                if (cur < record)
                    remember(s, cur);
            }
            if (iter == steps + budget) {
                if (plan) {
                    phase = 2;
                    record = 1e20;
                }
                s = winner;
                gen.seed(refine == 7 ? 8114 : 4171);
                for (int k = 0; k < nr; k++)
                    index(k);
                temp = plan ? plan->temp[2] : refine == 3 ? .00075 : .00115;
                rate = pow(.000045 / temp, 1. / widthSteps);
                cur = decode(s, true);
                if (cur < record)
                    remember(s, cur);
            }
            double oldW = s.width, oldR = s.ratio;
            int a = -1, b = -1;
            Row oldA, oldB;
            int op = rnd(100);
            if (refine == 7 && op >= 66 && op < 85) {
                // Move a short contiguous run, allowing connected groups to move together.
                int i = freeblocks[rnd(freeblocks.size())];
                int j = freeblocks[rnd(freeblocks.size())];
                a = row[i];
                b = row[j];
                if (a == b || mask[i] || mask[j])
                    continue;
                auto &ra = s.row[a];
                auto &rb = s.row[b];
                int u = rank[i], v = rank[j];
                auto span = [&](const Row &r, int &k) {
                    int g = group[r.a[k]], end = k + 1;
                    if (g) {
                        while (k > 0 && group[r.a[k - 1]] == g && !mask[r.a[k - 1]])
                            k--;
                        while (end < r.n && group[r.a[end]] == g && !mask[r.a[end]])
                            end++;
                    } else if (rnd(3) == 0 && end < r.n && !mask[r.a[end]])
                        end++;
                    return end - k;
                };
                int la = span(ra, u), lb = op >= 72 ? span(rb, v) : 0;
                if (la == ra.n && lb == 0)
                    continue;
                oldA = ra;
                oldB = rb;
                auto replace = [](Row &dst, const Row &src, int x, int cnt, const Row &alt, int y,
                                  int m) {
                    copy_n(alt.a + y, m, dst.a + x);
                    copy(src.a + x + cnt, src.a + src.n, dst.a + x + m);
                    dst.n = src.n + m - cnt;
                };
                replace(ra, oldA, u, la, oldB, v, lb);
                replace(rb, oldB, v, lb, oldA, u, la);
            } else if ((refine >= 5) ? (phase >= plan->flexiblePhase && op >= 85)
                                     : (iter >= steps + budget && op >= 82)) {
                a = b = rnd(nr);
                oldA = oldB = s.row[a];
                if (op >= 98 && nr >= 4) {
                    b = clamp(a + rnd(5) - 2, 1, nr - 2);
                    if (a < 1 || a >= nr - 1 || a == b)
                        continue;
                    oldB = s.row[b];
                    swap(s.row[a], s.row[b]);
                } else {
                    double factor = s.row[a].scale;
                    if (rnd(10) == 0)
                        factor = 1.;
                    else
                        factor = clamp(factor * exp((uniform() - .5) * (op < 90 ? .09 : .01)), .75,
                                       1.15);
                    s.row[a].scale = factor;
                }
            } else if (op < 9) {
                s.width =
                    clamp(s.width * exp((uniform() - .5) * (refine >= 5 ? (op < 3 ? .18 : .022)
                                                                        : (op < 3 ? .20 : .035))),
                          .65 * W, 1.4 * W);
                if (!pins.empty() && rnd(refine >= 6 ? (aimW ? 3 : 8) : 7) == 0 && minW > .65 * W)
                    s.width = minW;
            } else if (op < 14) {
                s.ratio = clamp(s.ratio * exp((uniform() - .5) * .22), .52, 1.85);
            } else {
                int i = freeblocks[rnd(freeblocks.size())];
                int j = freeblocks[rnd(freeblocks.size())];
                bool edge =
                    polish && op >= 35 && op < (refine == 7 ? 45 : 56) && !movableSides.empty();
                if (edge) {
                    i = movableSides[rnd(movableSides.size())];
                    int k = rnd(nr);
                    if (mask[i] & 8)
                        k = 0;
                    if (mask[i] & 4)
                        k = nr - 1;
                    if (mask[i] & 1)
                        j = s.row[k].a[0];
                    else if (mask[i] & 2)
                        j = s.row[k].a[s.row[k].n - 1];
                    else
                        j = s.row[k].a[rnd(s.row[k].n)];
                } else if (op < (plan ? 25 : 35) && !clusterIds.empty()) {
                    auto &g = groups[clusterIds[rnd(clusterIds.size())]];
                    i = g[rnd(g.size())];
                    j = g[rnd(g.size())];
                    if (pinned[i] || pinned[j])
                        continue;
                } else if (mask[i] && rnd(3)) {
                    auto &v = sideList[mask[i]];
                    j = v[rnd(v.size())];
                } else if (op < 72) {
                    int k = row[i] + rnd(5) - 2;
                    if (k < 0 || k >= nr || !s.row[k].n)
                        continue;
                    j = s.row[k].a[rnd(s.row[k].n)];
                }
                if (i == j)
                    continue;
                a = row[i];
                b = row[j];
                auto &ra = s.row[a];
                auto &rb = s.row[b];
                int u = rank[i], v = rank[j];
                oldA = ra;
                oldB = rb;
                if (!edge && op >= 35 && (mask[i] || rnd(2))) {
                    if (mask[i] != mask[j] && rnd(10))
                        continue;
                    swap(ra.a[u], rb.a[v]);
                } else {
                    if (a != b && ra.n < 2)
                        continue;
                    if (!edge && mask[i] && a != b && (mask[i] & 12))
                        continue;
                    if (a == b && u < v)
                        v--;
                    for (int t = u; t < ra.n - 1; t++)
                        ra.a[t] = ra.a[t + 1];
                    ra.n--;
                    v += rnd(2);
                    if (mask[i] & 1)
                        v = 0;
                    else if (mask[i] & 2)
                        v = rb.n;
                    else if (rb.n) {
                        if (mask[rb.a[0]] & 1)
                            v = max(v, 1);
                        if (mask[rb.a[rb.n - 1]] & 2)
                            v = min(v, rb.n - 1);
                    }
                    for (int t = rb.n; t > v; t--)
                        rb.a[t] = rb.a[t - 1];
                    rb.a[v] = i;
                    rb.n++;
                }
            }
            double next = decode(s, polish);
            if (next < record) {
                remember(s, next);
            }
            if (next <= cur || uniform() < exp((cur - next) / temp)) {
                cur = next;
                if (a >= 0) {
                    index(a);
                    if (b != a)
                        index(b);
                }
            } else {
                s.width = oldW;
                s.ratio = oldR;
                if (a >= 0) {
                    s.row[a] = oldA;
                    s.row[b] = oldB;
                }
            }
        }
    }
};
} // namespace

static int solve_rows(int refine, int n, int nr, int steps, const double *data, const int *rows,
                      int nb, const double *bb, int np, const double *pb, int nt,
                      const double *pins, double *out) {
    if (n < 2 || n > N || nr < 1 || nr > n || steps <= 0)
        return 0;
    Solver z{};
    State s{};
    z.refine = refine;
    if (refine >= 4)
        z.plan = &plans[refine - 4];
    z.n = n;
    z.nr = nr;
    z.steps = steps;
    z.pads = pins;
    bool anchored[N]{};
    int size[N]{};
    for (int i = 0; i < n; i++) {
        auto d = data + 10 * i;
        int m = int(d[3]), g = int(d[4]), code = int(d[5]);
        if (m < 0 || m >= N || g < 0 || g >= N || code < 0 || code >= 16)
            return 0;
        z.area[i] = d[0] * ((refine >= 6 && !m && !d[1] && !d[2]) ? .9905 : 1.);
        z.pinned[i] = d[2] != 0;
        z.lock[i] = d[1] != 0 || z.pinned[i] || m;
        z.master[i] = m;
        z.group[i] = g;
        z.mask[i] = code;
        z.ref[i] = {d[6], d[7], d[8], d[9]};
        if (m) {
            if (d[1] || d[2])
                anchored[m] = true;
            size[m]++;
        }
        if (g)
            z.groups[g].push_back(i);
        if (code)
            z.sides.push_back(i);
        if (z.pinned[i]) {
            z.pins.push_back(i);
            z.minW = max(z.minW, z.ref[i].r());
            z.minH = max(z.minH, z.ref[i].t());
        } else {
            if (code)
                z.movableSides.push_back(i);
            z.freeblocks.push_back(i);
            z.sideList[code].push_back(i);
        }
    }
    if (z.freeblocks.empty())
        return 0;
    sort(z.pins.begin(), z.pins.end(), [&](int i, int j) { return z.ref[i].x < z.ref[j].x; });
    z.denom = z.sides.size();
    bool seen[N]{};
    int off = 0;
    for (int k = 0; k < nr; k++) {
        int len = rows[off++];
        if (len < 1 || len > n)
            return 0;
        for (int j = 0; j < len; j++) {
            int i = rows[off++];
            if (i < 0 || i >= n || z.pinned[i] || seen[i])
                return 0;
            seen[i] = true;
            s.row[k].a[j] = i;
        }
        s.row[k].n = len;
    }
    for (int i : z.freeblocks)
        if (!seen[i])
            return 0;
    for (int i = 1; i < N; i++) {
        if (size[i])
            z.denom += size[i] - 1;
        if (z.groups[i].size() > 1) {
            z.clusterIds.push_back(i);
            z.denom += z.groups[i].size() - 1;
        }
    }
    z.denom = max(z.denom, 1);
    for (int i = 0; i < n; i++)
        z.shape[i] = z.master[i] && !anchored[z.master[i]];
    for (int i = 0; i < nb; i++, bb += 3)
        if (bb[0] >= 0 && bb[1] >= 0 && bb[0] < n && bb[1] < n)
            z.edges.push_back({int(bb[0]), int(bb[1]), bb[2]});
    for (int i = 0; i < np; i++, pb += 3)
        if (pb[0] >= 0 && pb[1] >= 0 && pb[0] < nt && pb[1] < n)
            z.terms.push_back({int(pb[0]), int(pb[1]), pb[2]});
    z.run(s);
    if (refine)
        z.polish_geometry();
    for (int i = 0; i < n; i++) {
        auto b = z.best[i];
        out[4 * i] = b.x;
        out[4 * i + 1] = b.y;
        out[4 * i + 2] = b.w;
        out[4 * i + 3] = b.h;
    }
    return 1;
}

extern "C" int search_rows(int n, int nr, int steps, const double *data, const int *rows, int nb,
                           const double *bb, int np, const double *pb, int nt, const double *pins,
                           double *out) {
    return solve_rows(0, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_v11(int n, int nr, int steps, const double *data, const int *rows,
                               int nb, const double *bb, int np, const double *pb, int nt,
                               const double *pins, double *out) {
    return solve_rows(2, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_fast(int n, int nr, int steps, const double *data, const int *rows,
                                int nb, const double *bb, int np, const double *pb, int nt,
                                const double *pins, double *out) {
    return solve_rows(1, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_alt(int n, int nr, int steps, const double *data, const int *rows,
                               int nb, const double *bb, int np, const double *pb, int nt,
                               const double *pins, double *out) {
    return solve_rows(3, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_wire(int n, int nr, int steps, const double *data, const int *rows,
                                int nb, const double *bb, int np, const double *pb, int nt,
                                const double *pins, double *out) {
    return solve_rows(4, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_anchor(int n, int nr, int steps, const double *data, const int *rows,
                                  int nb, const double *bb, int np, const double *pb, int nt,
                                  const double *pins, double *out) {
    return solve_rows(5, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_dense(int n, int nr, int steps, const double *data, const int *rows,
                                 int nb, const double *bb, int np, const double *pb, int nt,
                                 const double *pins, double *out) {
    return solve_rows(6, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}

extern "C" int search_rows_groups(int n, int nr, int steps, const double *data, const int *rows,
                                  int nb, const double *bb, int np, const double *pb, int nt,
                                  const double *pins, double *out) {
    return solve_rows(7, n, nr, steps, data, rows, nb, bb, np, pb, nt, pins, out);
}
