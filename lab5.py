import argparse
import math
import random
import heapq
from collections import Counter

from lab1 import analyze, print_report
from lab2 import Parser, build, to_str, draw, evaluate, variables, FUNCS, same, count_ops

SYSTEMS = ["matrix", "vliw", "dataflow", "pipe-const", "pipe-static", "pipe-dynamic", "vector"]
TITLES = {
    "matrix": "Матрична система",
    "vliw": "VLIW",
    "dataflow": "Dataflow",
    "pipe-const": "Конвеєр, постійний такт",
    "pipe-static": "Конвеєр, статична перебудова такту",
    "pipe-dynamic": "Конвеєр, динамічна перебудова такту",
    "vector": "Векторна система",
}
DEFAULT_TIMES = {"+": 1, "-": 1, "*": 2, "/": 4, "neg": 1, "func": 5}
DEFAULT_EXPR = "a-b*(k-t)-(f-g)*(f-5.9-q)-(f+g)/(d+q-w)"
EPS = 1e-9


def fmt(x):
    return f"{round(x, 4):g}"


# ----------------------------------------------------------------------------
# Завдання (операції дерева) та їх параметри
# ----------------------------------------------------------------------------
class Task:
    """Одна операція дерева паралельної форми."""

    def __init__(self, idx, node, deps, key, time):
        self.idx = idx
        self.node = node
        self.deps = deps          # операції, результати яких потрібні
        self.users = []           # операції, які споживають результат
        self.key = key            # '+', '-', '*', '/', 'neg' або ім'я функції
        self.time = time
        self.level = node.height  # ярус дерева
        self.prio = 0             # довжина найдовшого шляху до кореня (з собою)
        self.name = ""
        self.text = ""
        self.cls = classify(node)


def classify(node):
    """Клас операційного пристрою."""
    if node.kind == "func":
        return "func"
    if node.kind == "neg":
        return "add"
    return {"+": "add", "-": "add", "*": "mul", "/": "div"}[node.value]


def op_key(node):
    if node.kind == "neg":
        return "neg"
    if node.kind == "func":
        return node.value.lower()
    return node.value


def op_time(node, times):
    key = op_key(node)
    if key in times:
        return times[key]
    if node.kind == "func":
        return times["func"]
    raise KeyError(key)


def build_tasks(tree, times):
    memo, order = {}, []

    def visit(n):
        if n.kind == "leaf":
            return None
        if id(n) in memo:
            return memo[id(n)]
        deps = []
        for c in n.children:
            d = visit(c)
            if d is not None and d not in deps:
                deps.append(d)
        t = Task(len(order), n, deps, op_key(n), op_time(n, times))
        memo[id(n)] = t
        order.append(t)
        for d in deps:
            d.users.append(t)
        return t

    visit(tree)
    # імена t1, t2, ... як у лабораторній № 2 (за ярусами)
    for k, t in enumerate(sorted(order, key=lambda t: (t.node.height, t.idx)), 1):
        t.name = f"t{k}"

    def ref(c):
        return c.value if c.kind == "leaf" else memo[id(c)].name

    for t in order:
        n = t.node
        if n.kind == "bin":
            t.text = f"{ref(n.children[0])} {n.value} {ref(n.children[1])}"
        elif n.kind == "neg":
            t.text = f"-{ref(n.children[0])}"
        else:
            t.text = f"{n.value}({ref(n.children[0])})"
    for t in reversed(order):
        t.prio = t.time + max((u.prio for u in t.users), default=0)
    return order


# ----------------------------------------------------------------------------
# Результат моделювання
# ----------------------------------------------------------------------------
class Result:
    def __init__(self, system, P, events, params, exclusive=True, notes=()):
        self.system = system
        self.P = P
        self.events = events              # (task, ресурс, початок, кінець)
        self.Tp = max(e[3] for e in events)
        self.params = params
        self.exclusive = exclusive        # чи ресурс виконує одну операцію одночасно
        self.notes = list(notes)


# ----------------------------------------------------------------------------
# 1. Матрична система
# ----------------------------------------------------------------------------
def sim_matrix(tasks, a):
    R, C = a.rows, a.cols
    P = R * C

    def dist(p, q):
        r1, c1 = divmod(p, C)
        r2, c2 = divmod(q, C)
        dr, dc = abs(r1 - r2), abs(c1 - c2)
        if a.topology == "torus":
            dr, dc = min(dr, R - dr), min(dc, C - dc)
        return dr + dc

    free = [0.0] * P
    place, fin, events = {}, {}, []
    missing = {t: len(t.deps) for t in tasks}
    ready = [(-t.prio, t.idx, t) for t in tasks if not t.deps]
    heapq.heapify(ready)
    transfers, comm_time = 0, 0.0
    while ready:
        _, _, t = heapq.heappop(ready)
        best = None
        for p in range(P):
            est = free[p]
            for d in t.deps:
                est = max(est, fin[d] + a.hop * dist(place[d], p))
            key = (est + t.time, est, p)
            if best is None or key < best:
                best = key
        end, st, p = best
        for d in t.deps:
            if place[d] != p:
                transfers += 1
                comm_time += a.hop * dist(place[d], p)
        place[t], fin[t], free[p] = p, end, end
        events.append((t, f"ПЕ({p // C},{p % C})", st, end))
        for u in t.users:
            missing[u] -= 1
            if missing[u] == 0:
                heapq.heappush(ready, (-u.prio, u.idx, u))
    params = f"{R}x{C} {a.topology}, час передачі за один перехід = {fmt(a.hop)}"
    notes = [f"Міжпроцесорних передач: {transfers}, сумарний час передач: {fmt(comm_time)}"]
    return Result("matrix", P, events, params, True, notes)


# ----------------------------------------------------------------------------
# 2. VLIW
# ----------------------------------------------------------------------------
def sim_vliw(tasks, a):
    slots = a.slots
    for t in tasks:
        if slots.get(t.cls, 0) <= 0:
            raise SystemExit(f"VLIW: у слові немає слота '{t.cls}', а в виразі є така операція")
    done, events, words = set(), [], []
    now = 0.0
    while len(done) < len(tasks):
        ready = sorted((t for t in tasks if t not in done and all(d in done for d in t.deps)),
                       key=lambda t: (-t.prio, t.idx))
        used, word = Counter(), []
        for t in ready:
            if used[t.cls] < slots[t.cls]:
                events.append((t, f"{t.cls}{used[t.cls] + 1}", now, now + t.time))
                used[t.cls] += 1
                word.append(t)
        dur = max(t.time for t in word)
        words.append((now, dur, word))
        done.update(word)
        now += dur
    params = "слоти: " + ", ".join(f"{k}={v}" for k, v in slots.items())
    notes = [f"Командних слів: {len(words)}"]
    for i, (st, dur, w) in enumerate(words, 1):
        notes.append(f"  слово {i}: [{fmt(st)}; {fmt(st + dur)}) " + ", ".join(t.name for t in w))
    return Result("vliw", sum(slots.values()), events, params, True, notes)


# ----------------------------------------------------------------------------
# 3. Dataflow
# ----------------------------------------------------------------------------
def sim_dataflow(tasks, a):
    P, token = a.procs, a.token
    free = [0.0] * P
    fin, events = {}, []
    pending = {t: len(t.deps) for t in tasks}
    heap = [(0.0, t.idx, t) for t in tasks if not t.deps]
    heapq.heapify(heap)
    while heap:
        rt, _, t = heapq.heappop(heap)       # токени надійшли, операція готова
        p = min(range(P), key=lambda i: (free[i], i))
        st = max(rt, free[p])
        end = st + t.time
        free[p], fin[t] = end, end
        events.append((t, f"ПЕ{p + 1}", st, end))
        for u in t.users:
            pending[u] -= 1
            if pending[u] == 0:
                heapq.heappush(heap, (max(fin[d] for d in u.deps) + token, u.idx, u))
    params = f"{P} ПЕ, затримка токена = {fmt(token)}"
    notes = ["Планування динамічне: за порядком надходження операндів, без пріоритетів"]
    return Result("dataflow", P, events, params, True, notes)


# ----------------------------------------------------------------------------
# 4-5. Конвеєри
# ----------------------------------------------------------------------------
def sim_pipe(tasks, a, mode):
    """Постійний (const) та динамічно перебудовуваний (dynamic) такт."""
    L = a.stages
    tmax = max(t.time for t in tasks)
    if mode == "const":
        tau = lambda t: tmax / L
        lat = lambda t: tmax                      # L * tau
        params = f"{L} шарів, постійний такт = {fmt(tmax / L)}, затримка операції = {fmt(tmax)}"
    else:
        tau = lambda t: t.time / L
        lat = lambda t: t.time
        params = f"{L} шарів, такт операції = t(op)/{L}, затримка операції = t(op)"
    fin, issued = {}, set()
    prev, prev_issue = None, 0.0
    events = []
    while len(issued) < len(tasks):
        best = None
        for t in tasks:
            if t in issued or any(d not in fin for d in t.deps):
                continue
            if prev is None:
                gap = 0.0
            elif mode == "const":
                gap = tau(t)
            else:
                gap = max(tau(prev), tau(t))
            e = max([prev_issue + gap] + [fin[d] for d in t.deps])
            key = (e, -t.prio, t.idx)
            if best is None or key < best[0]:
                best = (key, t)
        (e, _, _), t = best
        fin[t] = e + lat(t)
        events.append((t, "конвеєр", e, fin[t]))
        issued.add(t)
        prev, prev_issue = t, e
    notes = ["Нова операція надходить у конвеєр не частіше, ніж раз на такт"]
    return Result("pipe-" + mode, L, events, params, False, notes)


def sim_pipe_static(tasks, a):
    L = a.stages
    done, events = set(), []
    now, cur, reconfs = 0.0, None, 0
    batches = []
    while len(done) < len(tasks):
        ready = [t for t in tasks if t not in done and all(d in done for d in t.deps)]
        # конфігурація конвеєра визначається такою парою: пристрій + час операції (такт)
        cfg = lambda t: (t.cls, t.time)
        keys = sorted({cfg(t) for t in ready})
        if cur in keys:
            k = cur
        else:
            k = max(keys, key=lambda k: max(t.prio for t in ready if cfg(t) == k))
        if cur is not None and k != cur:
            now += a.reconf
            reconfs += 1
        batch = sorted((t for t in ready if cfg(t) == k), key=lambda t: (-t.prio, t.idx))
        tau = batch[0].time / L
        for j, t in enumerate(batch):
            st = now + j * tau
            events.append((t, "конвеєр", st, st + L * tau))
        batches.append((f"{k[0]}, t={fmt(k[1])}", len(batch), now, now + (L + len(batch) - 1) * tau))
        now += (L + len(batch) - 1) * tau        # злив конвеєра
        cur = k
        done.update(batch)
    params = f"{L} шарів, такт операції = t(op)/{L}, перебудова = {fmt(a.reconf)}"
    notes = [f"Перебудов конвеєра: {reconfs} (сумарно {fmt(reconfs * a.reconf)})",
             "Пакети однотипних операцій (тип: кількість, інтервал):"]
    for k, n, s, e in batches:
        notes.append(f"  {k} x{n}: [{fmt(s)}; {fmt(e)})")
    return Result("pipe-static", L, events, params, False, notes)


# ----------------------------------------------------------------------------
# 7. Векторна система
# ----------------------------------------------------------------------------
def sim_vector(tasks, a):
    units = a.units
    for t in tasks:
        if units.get(t.cls, 0) <= 0:
            raise SystemExit(f"Векторна: немає пристрою '{t.cls}', а в виразі є така операція")
    now, events, notes = 0.0, [], []
    for lvl in sorted({t.level for t in tasks}):
        groups = {}
        for t in tasks:
            if t.level == lvl:
                groups.setdefault(t.cls, []).append(t)
        tier = 0.0
        for cls, g in sorted(groups.items()):
            k, tg = units[cls], max(t.time for t in g)
            dur = a.startup + math.ceil(len(g) / k) * tg
            for j, t in enumerate(g):
                st = now + a.startup + (j // k) * tg
                events.append((t, f"{cls}{j % k + 1}", st, st + t.time))
            tier = max(tier, dur)
            notes.append(f"  ярус {lvl}: вектор '{cls}' довжиною {len(g)} на {k} пристр. = {fmt(dur)}")
        now += tier
    params = "пристрої: " + ", ".join(f"{k}={v}" for k, v in units.items()) + \
             f", запуск вектора = {fmt(a.startup)}"
    return Result("vector", sum(units.values()), events, params, True,
                  ["Ярус виконується як набір векторних інструкцій (по типу операції):"] + notes)


def simulate(system, tasks, a):
    if system == "matrix":
        return sim_matrix(tasks, a)
    if system == "vliw":
        return sim_vliw(tasks, a)
    if system == "dataflow":
        return sim_dataflow(tasks, a)
    if system == "pipe-const":
        return sim_pipe(tasks, a, "const")
    if system == "pipe-dynamic":
        return sim_pipe(tasks, a, "dynamic")
    if system == "pipe-static":
        return sim_pipe_static(tasks, a)
    return sim_vector(tasks, a)


# ----------------------------------------------------------------------------
# Перевірка коректності розкладу
# ----------------------------------------------------------------------------
def apply_op(node, args):
    if node.kind == "neg":
        return -args[0]
    if node.kind == "func":
        return FUNCS[node.value.lower()](args[0])
    a, b = args
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else math.inf}[node.value]


def run_model(res, tree, env):
    """Виконує операції в порядку розкладу і повертає значення кореня."""
    vals = {}
    for t, _, st, en in sorted(res.events, key=lambda e: (e[3], e[2], e[0].idx)):
        args = []
        for c in t.node.children:
            if c.kind == "leaf":
                args.append(env[c.value] if c.value in env else float(c.value))
            else:
                dep = next(d for d in t.deps if d.node is c)
                if dep not in vals:
                    raise RuntimeError("операнд ще не обчислено")
                args.append(vals[dep])
        vals[t] = apply_op(t.node, args)
    root = max(res.events, key=lambda e: e[3])[0]
    return vals[root]


def check(res, tasks, tree):
    """Повертає (ok, повідомлення)."""
    if len(res.events) != len(tasks) or {e[0] for e in res.events} != set(tasks):
        return False, "не всі операції заплановано"
    fin = {e[0]: e[3] for e in res.events}
    for t, _, st, en in res.events:
        if abs((en - st) - t.time) > EPS and res.exclusive:
            return False, f"{t.name}: тривалість не збігається з часом операції"
        for d in t.deps:
            if st < fin[d] - EPS:
                return False, f"{t.name} стартує раніше завершення {d.name}"
    if res.exclusive:
        by = {}
        for t, r, st, en in res.events:
            by.setdefault(r, []).append((st, en, t.name))
        for r, lst in by.items():
            lst.sort()
            for x, y in zip(lst, lst[1:]):
                if y[0] < x[1] - EPS:
                    return False, f"{r}: накладання {x[2]} і {y[2]}"
    names = variables(tree)
    rnd = random.Random(1)
    ok_runs = 0
    for _ in range(30):
        env = {v: rnd.uniform(1, 3) for v in names}
        try:
            ref = evaluate(tree, env)
            got = run_model(res, tree, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        except RuntimeError as e:
            return False, str(e)
        if not same(ref, got):
            return False, "числовий результат моделі не збігається з обчисленням дерева"
        ok_runs += 1
        if ok_runs == 5:
            break
    return True, f"залежності, ресурси й значення виразу перевірено ({ok_runs} наб.)"


# ----------------------------------------------------------------------------
# Виведення
# ----------------------------------------------------------------------------
def lanes_of(res):
    if res.exclusive:
        by = {}
        for e in res.events:
            by.setdefault(e[1], []).append(e)
        return sorted(by.items())
    lanes = []
    for e in sorted(res.events, key=lambda e: (e[2], e[0].idx)):
        for lane in lanes:
            if lane[-1][3] <= e[2] + EPS:
                lane.append(e)
                break
        else:
            lanes.append([e])
    return [(f"стадія-{i}", ln) for i, ln in enumerate(lanes, 1)]


def print_gantt(res):
    Tp = res.Tp
    scale = max(1, min(4, int(100 // max(Tp, 1))))
    width = int(round(Tp * scale))
    if width > 160:
        return
    lanes = lanes_of(res)
    lab_w = max(len(n) for n, _ in lanes)
    step = 5 if Tp <= 60 else 10
    ruler = [" "] * (width + 6)
    for x in range(0, int(Tp) + 1, step):
        s = str(x)
        for i, ch in enumerate(s):
            if x * scale + i < len(ruler):
                ruler[x * scale + i] = ch
    print("  Діаграма Ганта (t1.. - номери операцій):")
    print("  " + " " * lab_w + " " + "".join(ruler).rstrip())
    for name, evs in lanes:
        row = ["."] * width
        for t, _, st, en in evs:
            a0 = int(round(st * scale))
            b0 = min(width, max(a0 + 1, int(round(en * scale))))
            row[a0:b0] = list(t.name.ljust(b0 - a0, "=")[:b0 - a0])
        print("  " + name.ljust(lab_w) + " " + "".join(row))


def metrics(res, T1):
    S = T1 / res.Tp
    return S, S / res.P


def report(res, T1, Tcp, tasks, tree, brief=False, gantt=True):
    S, E = metrics(res, T1)
    ok, msg = check(res, tasks, tree)
    if not brief:
        print(f"\n=== {TITLES[res.system]} ===")
        print(f"Параметри: {res.params}")
        for t, r, st, en in sorted(res.events, key=lambda e: (e[2], e[0].idx)):
            print(f"  [{fmt(st):>6} ; {fmt(en):>6}]  {r:<10} {t.name:<4} = {t.text}   (t={fmt(t.time)})")
        for n in res.notes:
            print("  " + n)
        if gantt:
            print_gantt(res)
        print(f"  T1 (послідовно) = {fmt(T1)};  Tp = {fmt(res.Tp)};  P = {res.P}")
        print(f"  Коефіцієнт прискорення S = T1/Tp = {S:.3f}")
        print(f"  Ефективність E = S/P = {E:.3f} ({E * 100:.1f}%)")
        print(f"  Перевірка моделі: {'OK' if ok else 'ПОМИЛКА'} - {msg}")
    return S, E, ok



# ----------------------------------------------------------------------------
# Графічне виведення (--plot / --save-plot)
# ----------------------------------------------------------------------------
def plot_result(res, T1, tasks, tree, expr, S, E, path=None, show=True):
    """Малює граф операцій, діаграму Ганта та показники (matplotlib)."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig = plt.figure(figsize=(14, 7.5))
    fig.canvas.manager.set_window_title(f"ЛР5: {TITLES[res.system]}") if show else None
    ax_g = fig.add_axes((0.02, 0.30, 0.42, 0.62))
    ax_t = fig.add_axes((0.50, 0.30, 0.48, 0.62))
    ax_s = fig.add_axes((0.03, 0.01, 0.94, 0.25))
    for ax in (ax_g, ax_s):
        ax.axis("off")

    # граф операцій: вузол - номер, час та знак; ребро - залежність за даними
    xs, leaves = {}, [0]

    def place(n):
        if n.kind != "leaf" and n.children:
            for c in n.children:
                place(c)
            xs[id(n)] = sum(xs[id(c)] for c in n.children) / len(n.children)
        else:
            xs[id(n)] = leaves[0]
            leaves[0] += 1

    place(tree)
    pos = {t.name: (xs[id(t.node)], t.level) for t in tasks}
    for t in tasks:
        for d in t.deps:
            ax_g.annotate("", xy=pos[t.name], xytext=pos[d.name],
                          arrowprops=dict(arrowstyle="->", shrinkA=14, shrinkB=14, color="black"))
    for t in tasks:
        ax_g.text(*pos[t.name], f"{t.name[1:]}\n{fmt(t.time)}[{t.key}]", ha="center", va="center", fontsize=9,
                  bbox=dict(boxstyle="circle", facecolor="#c8f5c0", edgecolor="black"))
    top = max(t.level for t in tasks)
    for lvl in range(1, top + 1):
        ax_g.text(-0.9, lvl, f"ярус {lvl}", va="center", fontsize=8, color="gray")
    ax_g.set_xlim(-1.2, max(leaves[0], 2))
    ax_g.set_ylim(top + 0.7, 0.3)
    ax_g.set_title("Граф операцій")

    # діаграма Ганта за ресурсами (ПЕ, слоти, стадії)
    colors = {"add": "#a9d6f5", "mul": "#f5c9a9", "div": "#b9e4a9", "func": "#f1a9c9"}
    lanes = lanes_of(res)
    for i, (name, evs) in enumerate(lanes):
        ax_t.add_patch(Rectangle((0, i), res.Tp, 1, facecolor="white", edgecolor="#cccccc"))
        for t, _, st, en in evs:
            ax_t.add_patch(Rectangle((st, i + 0.1), en - st, 0.8, facecolor=colors[t.cls], edgecolor="black"))
            ax_t.text((st + en) / 2, i + 0.5, t.name, ha="center", va="center", fontsize=8)
    ax_t.set_xlim(0, res.Tp)
    ax_t.set_ylim(len(lanes), 0)
    ax_t.set_yticks([i + 0.5 for i in range(len(lanes))])
    ax_t.set_yticklabels([n for n, _ in lanes], fontsize=8)
    ax_t.set_xlabel("такти")
    ax_t.set_title("Діаграма Ганта (синій +/-, помаранчевий *, зелений /, рожевий - функції)", fontsize=10)

    # показники та коефіцієнти завантаження
    lines = [f"Система: {TITLES[res.system]}  ({res.params})",
             f"Вираз: {expr}",
             f"Операцій: {len(tasks)};  T1 = {fmt(T1)};  Tp = {fmt(res.Tp)};  P = {res.P}",
             f"S = T1/Tp = {fmt(T1)} / {fmt(res.Tp)} = {S:.3f};   E = S/P = {S:.3f} / {res.P} = {E:.3f}"]
    if res.exclusive:
        load = ",  ".join(f"{n} = {sum(en - st for _, _, st, en in evs) / res.Tp:.2f}" for n, evs in lanes)
        lines.append("Завантаження ресурсів Cef: " + load)
    ax_s.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10, wrap=True)
    if path:
        fig.savefig(path, dpi=140)
        print(f"  Рисунок збережено: {path}")
    if show:
        plt.show()
    plt.close(fig)


def print_summary(rows, T1, Tcp):
    print("\n=== Порівняння систем ===")
    print(f"T1 (одним процесором, без конвеєризації) = {fmt(T1)};  "
          f"довжина критичного шляху (нижня межа Tp за відсутності накладних витрат) = {fmt(Tcp)}")
    print(f"{'Система':<38}{'P':>3}{'Tp':>9}{'S':>9}{'E':>9}{'E, %':>8}  Перевірка")
    for title, P, Tp, S, E, ok in rows:
        print(f"{title:<38}{P:>3}{fmt(Tp):>9}{S:>9.3f}{E:>9.3f}{E * 100:>8.1f}  {'OK' if ok else 'ПОМИЛКА'}")


# ----------------------------------------------------------------------------
# Основна логіка
# ----------------------------------------------------------------------------
def parse_kv(text, what):
    out = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"{what}: очікується ключ=значення, отримано '{part}'")
        k, v = part.rsplit("=", 1)
        try:
            out[k.strip()] = float(v)
        except ValueError:
            raise SystemExit(f"{what}: '{v}' - не число")
    return out


def get_times(a):
    times = dict(DEFAULT_TIMES)
    times.update({k.lower() if k.isalpha() else k: v for k, v in parse_kv(a.times, "--times").items()})
    return times


def prepare(expr):
    tokens, errors, stats = analyze(expr)
    if errors:
        print_report(expr, errors, stats)
        print("Вираз містить помилки, побудова дерева неможлива.")
        return None
    return build(Parser(tokens).parse())


def process(expr, a):
    tree = prepare(expr)
    if tree is None:
        return
    times = get_times(a)
    tasks = build_tasks(tree, times)
    print(f"\n{'#' * 78}\nВхідний вираз:     {expr}")
    print(f"Паралельна форма:  {to_str(tree)}")
    if not tasks:
        print("Вираз не містить операцій - моделювати нічого.")
        return
    if not a.brief:
        print()
        for row in draw(tree)[0]:
            print("   " + row.rstrip())
        print()
        print("Час виконання операцій: " + ", ".join(f"'{k}'={fmt(v)}" for k, v in times.items()))
        for lvl in sorted({t.level for t in tasks}):
            print(f"Ярус {lvl}: " + ";  ".join(f"{t.name} = {t.text}" for t in tasks if t.level == lvl))
    T1 = sum(t.time for t in tasks)
    Tcp = max(t.prio for t in tasks)
    print(f"Кількість операцій: {len(tasks)}; T1 = {fmt(T1)}; критичний шлях = {fmt(Tcp)}")
    systems = SYSTEMS if a.system == "all" else [a.system]
    rows = []
    for s in systems:
        res = simulate(s, tasks, a)
        S, E, ok = report(res, T1, Tcp, tasks, tree, a.brief, not a.no_gantt)
        rows.append((TITLES[s], res.P, res.Tp, S, E, ok))
        if a.plot or a.save_plot:
            path = None
            if a.save_plot:
                path = a.save_plot if len(systems) == 1 else f"{a.save_plot.rsplit('.', 1)[0]}_{s}.png"
            plot_result(res, T1, tasks, tree, expr, S, E, path, show=a.plot)
    if len(rows) > 1 or a.brief:
        print_summary(rows, T1, Tcp)


def make_parser():
    p = argparse.ArgumentParser(description="ЛР5: модель ПКС (час виконання, прискорення, ефективність)")
    p.add_argument("exprs", nargs="*", help=f"арифметичні вирази (типовий: {DEFAULT_EXPR})")
    p.add_argument("--system", choices=SYSTEMS + ["all"], default="matrix", help="тип ПКС (типово - matrix, варіант 23)")
    p.add_argument("--times", default="", help="час операцій, напр. --times=+=1,-=1,*=2,/=4,neg=1,func=5,sin=6")
    p.add_argument("--rows", type=int, default=3, help="матрична: рядків (варіант 23: 3)")
    p.add_argument("--cols", type=int, default=3, help="матрична: стовпців (варіант 23: 3)")
    p.add_argument("--topology", choices=["mesh", "torus"], default="torus", help="матрична: топологія (варіант 23: torus)")
    p.add_argument("--hop", type=float, default=1.0, help="матрична: час передачі за один перехід")
    p.add_argument("--slots", default="add=2,mul=1,div=1,func=1", help="VLIW: слоти слова")
    p.add_argument("--procs", type=int, default=4, help="dataflow: кількість ПЕ")
    p.add_argument("--token", type=float, default=1.0, help="dataflow: затримка токена")
    p.add_argument("--stages", type=int, default=4, help="конвеєр: кількість шарів L")
    p.add_argument("--reconf", type=float, default=2.0, help="конвеєр зі статичною перебудовою: час перебудови")
    p.add_argument("--units", default="add=2,mul=1,div=1,func=1", help="векторна: кількість пристроїв")
    p.add_argument("--startup", type=float, default=1.0, help="векторна: час запуску векторної інструкції")
    p.add_argument("--brief", action="store_true", help="лише зведена таблиця")
    p.add_argument("--no-gantt", action="store_true", help="без діаграми Ганта")
    p.add_argument("--all-tests", action="store_true", help="усі тестові вирази з lab2")
    p.add_argument("--plot", action="store_true", help="показати рисунок: граф, діаграма Ганта, показники")
    p.add_argument("--save-plot", default="", metavar="ФАЙЛ", help="зберегти рисунок у файл (напр. res.png) без показу вікна")
    p.add_argument("-i", action="store_true", help="інтерактивний ввід виразів")
    return p


def main():
    from lab2 import TEST_CASES
    a = make_parser().parse_args()
    a.slots = {k: int(v) for k, v in parse_kv(a.slots, "--slots").items()}
    a.units = {k: int(v) for k, v in parse_kv(a.units, "--units").items()}
    if min(a.rows, a.cols, a.procs, a.stages) < 1:
        raise SystemExit("Кількість процесорів/шарів має бути додатною")
    if a.i:
        while True:
            try:
                expr = input("\nВираз (порожній рядок - вихід): ")
            except EOFError:
                break
            if not expr.strip():
                break
            process(expr, a)
        return
    exprs = a.exprs or (TEST_CASES if a.all_tests else [DEFAULT_EXPR])
    for e in exprs:
        process(e, a)


if __name__ == "__main__":
    main()