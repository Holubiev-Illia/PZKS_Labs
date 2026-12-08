"""Лабораторна робота №6.
Вибір оптимального способу розпаралелювання алгоритму обчислення виразу (АВ)
на заданій ПКС з урахуванням її параметрів.

Вхідні дані: множина еквівалентних графів паралельних форм (лаб. 2-4):
  lab3 - винесення спільних множників, lab4 - розкриття дужок (і їх поєднання).
Моделі ПКС (лаб. 5): матрична, VLIW, dataflow, конвеєри (постійний / статичний /
динамічний такт) та векторна система - параметри задаються як у lab5.
За замовчуванням (варіант 23): матрична система 3x3 (9 процесорів), топологія тор;
інші системи: --system <назва> або --system all.

Для кожної форми визначається Tp на ПКС, коефіцієнти прискорення S = T1/Tp та
ефективності E = S/P (T1 - послідовний час тієї ж форми), а також S0, E0 відносно
вихідного послідовного АВ (T1 вихідної форми). Оптимальна форма - з мінімальним Tp
(далі - менший T1, менше операцій, ярусів).
Окремо виконується направлений (best-first) пошук форми, адекватної ПКС.
"""
import csv
import heapq
from itertools import chain, count

import lab3
import lab4
import lab5
from lab1 import analyze, print_report
from lab2 import Parser, to_str
from lab3 import characterize, check_equivalence, equivalent_forms, sum_str, MAX_FORMS
from lab5 import (SYSTEMS, TITLES, build_tasks, simulate, check, report, fmt,
                  get_times, parse_kv, make_parser)

TEST_CASES = [
    "a-b*(k-t)-(f-g)*(f-5.9-q)-(f+g)/(d+q-w)",          # вираз з варіанта: вихідна форма вже оптимальна
    "a*x+a*y+b*x+b*y",
    "a*b*c + a*b*d + a*e + f*b",
    "a-b*k+b*t-f*f*5.9+f*q+g*f*5.9-g*q-f/(d+q-w)-g/(d+q-w)",
    "a-b*(k-t+(f-g)*(f*5.9-q)+(w-y*(m-1))/p)-(x-3)*(x+3)/(d+q-w)",
]


# --------------------------------------------------------------------------
# Множина еквівалентних форм
# --------------------------------------------------------------------------
def combined_moves(s):
    """Перетворення лаб. 3 (винесення множників) та лаб. 4 (розкриття дужок)."""
    return chain(lab3.moves(s), lab4.moves(s))


def all_forms(original, limit=MAX_FORMS):
    """Унікальні (за записом) форми: вихідна, лаб.3, лаб.4 та їх поєднання."""
    s0 = lab3.to_sum(original)
    found = {sum_str(s0): s0}
    for neigh in (lab3.moves, lab4.moves, combined_moves):
        for s in equivalent_forms(s0, neigh, limit):
            found.setdefault(sum_str(s), s)
    base = lab4.to_sum(original)
    found.setdefault(sum_str(base), base)
    return s0, list(found.values())


# --------------------------------------------------------------------------
# Моделювання форми на ПКС
# --------------------------------------------------------------------------
def evaluate_form(form, system, a, times):
    tasks = build_tasks(form["tree"], times)
    if not tasks:
        return None
    res = simulate(system, tasks, a)
    r = dict(form)
    r.update(tasks=tasks, res=res, T1=sum(t.time for t in tasks),
             Tcp=max(t.prio for t in tasks), Tp=res.Tp, P=res.P)
    r["S"] = r["T1"] / r["Tp"]
    r["E"] = r["S"] / r["P"]
    return r


def add_reference(rs):
    t1_orig = rs[0]["T1"]
    for r in rs:
        r["S0"] = t1_orig / r["Tp"]
        r["E0"] = r["S0"] / r["P"]


def best_key(r):
    return (round(r["Tp"], 9), round(r["T1"], 9), r["ops"], r["height"])


def directed_search(s0, evaluate, budget=150, patience=25):
    """Best-first пошук; оцінка вузла - Tp, отриманий моделюванням на ПКС."""
    cache, tie = {}, count()

    def ev(s):
        k = sum_str(s)
        if k not in cache:
            cache[k] = evaluate(characterize(s))
        return cache[k]

    start = ev(s0)
    heap = [(best_key(start), next(tie), s0)]
    best, stale, steps = start, 0, 0
    expanded = set()
    while heap and len(cache) < budget and stale < patience:
        _, _, s = heapq.heappop(heap)
        k = sum_str(s)
        if k in expanded:
            continue
        expanded.add(k)
        improved = False
        for n in combined_moves(s):
            if len(cache) >= budget:
                break
            known = sum_str(n) in cache
            r = ev(n)
            if not known:
                heapq.heappush(heap, (best_key(r), next(tie), n))
            if best_key(r) < best_key(best):
                best, improved, steps = r, True, steps + 1
        stale = 0 if improved else stale + 1
    return best, len(cache), steps


# --------------------------------------------------------------------------
# Виведення
# --------------------------------------------------------------------------
def print_table(rs, best_i, top):
    print(f"{'№':>4} {'Опер.':>6} {'Ярусів':>7} {'T1':>6} {'Tкр':>6} {'Tp':>7} "
          f"{'S':>6} {'E':>6} {'S0':>6} {'E0':>6}  Форма")
    idx = list(range(len(rs)))
    if top:
        idx = sorted(sorted(idx, key=lambda i: (best_key(rs[i]), i))[:top] + [0])
        idx = sorted(set(idx))
    for i in idx:
        r = rs[i]
        mark = (" (вихідна)" if i == 0 else "") + ("  <== ОПТИМАЛЬНА" if i + 1 == best_i else "")
        print(f"{i + 1:>4} {r['ops']:>6} {r['height']:>7} {fmt(r['T1']):>6} {fmt(r['Tcp']):>6} "
              f"{fmt(r['Tp']):>7} {r['S']:>6.2f} {r['E']:>6.2f} {r['S0']:>6.2f} {r['E0']:>6.2f}  "
              f"{r['text']}{mark}")
    if len(idx) < len(rs):
        print(f"     ... показано {len(idx)} з {len(rs)} форм (повна таблиця - без --top або у CSV)")


def process(expr, a, times, csv_rows):
    tokens, errors, stats = analyze(expr)
    if errors:
        print_report(expr, errors, stats)
        print("Вираз містить помилки, побудова форм неможлива.")
        return
    original = Parser(tokens).parse()
    s0, forms_s = all_forms(original)
    forms = [characterize(s) for s in forms_s]
    bad_eq = check_equivalence(original, forms)

    print("\n" + "#" * 110)
    print(f"Вхідний вираз: {expr}")
    print(f"Еквівалентних форм АВ (лаб.3 + лаб.4): {len(forms)}"
          + (" (досягнуто ліміту пошуку)" if len(forms) >= MAX_FORMS else ""))
    print("Еквівалентність форм (обчисленням): "
          + ("усі форми дають те саме значення" if not bad_eq else "НЕ еквівалентні: " + "; ".join(bad_eq)))
    print("Час операцій: " + ", ".join(f"'{k}'={fmt(v)}" for k, v in times.items()))

    systems = SYSTEMS if a.system == "all" else [a.system]
    summary = []
    for system in systems:
        rs = [evaluate_form(f, system, a, times) for f in forms]
        if rs[0] is None:
            print("Вираз не містить операцій - моделювати нічого.")
            return
        add_reference(rs)
        best_i, best = min(enumerate(rs, 1), key=lambda x: (best_key(x[1]), x[0]))
        ties = [i for i, r in enumerate(rs, 1) if best_key(r) == best_key(best)]
        bad = [r["text"] for r in rs if not check(r["res"], r["tasks"], r["tree"])[0]]
        f0 = rs[0]

        print("\n" + "=" * 110)
        print(f"{TITLES[system]}   [{rs[0]['res'].params}]")
        print("=" * 110)
        if not a.brief:
            print_table(rs, best_i, a.top)
            print()
        print(f"Оптимальна форма: №{best_i}  {best['text']}"
              + (f"   (рівноцінні: {', '.join('№' + str(i) for i in ties if i != best_i)})"
                 if len(ties) > 1 else ""))
        print(f"  Tp = {fmt(best['Tp'])}, S = {best['S']:.3f}, E = {best['E']:.3f} | "
              f"відносно вихідного АВ: S0 = {best['S0']:.3f}, E0 = {best['E0']:.3f}")
        print(f"  Вихідна форма: T1 = {fmt(f0['T1'])}, Tp = {fmt(f0['Tp'])}, "
              f"S = {f0['S']:.3f}, E = {f0['E']:.3f}; виграш Tp: {f0['Tp'] / best['Tp']:.3f}x")

        def ev(f):
            return evaluate_form(f, system, a, times)
        found, n_eval, steps = directed_search(s0, ev)
        hit = best_key(found) == best_key(best)
        print(f"  Направлений пошук: оцінено {n_eval} з {len(rs)} форм, Tp = {fmt(found['Tp'])} "
              f"({'= глобальному оптимуму' if hit else 'гірше глобального, Tp=' + fmt(best['Tp'])}); "
              f"кроків покращення: {steps}")
        print(f"  Перевірка розкладів (залежності, ресурси, значення виразу): "
              + ("OK для всіх форм" if not bad else "ПОМИЛКА: " + "; ".join(bad)))
        if a.detail:
            print(f"\n  --- Найкраща форма: дерево і розклад ---")
            lab3.print_tree(best)
            report(best["res"], best["T1"], best["Tcp"], best["tasks"], best["tree"],
                   brief=False, gantt=not a.no_gantt)

        summary.append((TITLES[system], best["P"], best_i, best["text"], f0["Tp"], best["Tp"],
                        best["S"], best["E"], hit, n_eval, len(rs)))
        if csv_rows is not None:
            for i, r in enumerate(rs, 1):
                csv_rows.append([expr, TITLES[system], r["P"], i, r["ops"], r["height"], fmt(r["T1"]),
                                 fmt(r["Tcp"]), fmt(r["Tp"]), f"{r['S']:.4f}", f"{r['E']:.4f}",
                                 f"{r['S0']:.4f}", f"{r['E0']:.4f}", int(i == best_i), r["text"]])

    if len(summary) > 1:
        print("\n" + "=" * 110)
        print(f"Зведена таблиця оптимальних форм для виразу: {expr}")
        print("=" * 110)
        print(f"{'Система':<38}{'P':>3} {'№':>4} {'Tp вих.':>8} {'Tp опт.':>8} {'S':>7} {'E':>7} "
              f"{'Пошук':>9}  Оптимальна форма")
        for title, P, i, text, tp0, tp, S, E, hit, ne, nf in summary:
            print(f"{title:<38}{P:>3} {i:>4} {fmt(tp0):>8} {fmt(tp):>8} {S:>7.3f} {E:>7.3f} "
                  f"{('так ' if hit else 'ні ') + str(ne) + '/' + str(nf):>9}  {text}")
        print("(Пошук: чи направлений пошук знайшов глобальний оптимум; оцінено форм / усього)")


def main():
    ap = make_parser()
    ap.description = "ЛР6: вибір оптимальної форми АВ для заданої ПКС (моделі з ЛР5)"
    ap.add_argument("--top", type=int, default=None, help="у таблиці лише N найкращих форм (+ вихідна)")
    ap.add_argument("--detail", action="store_true", help="дерево та розклад найкращої форми (формат ЛР5)")
    ap.add_argument("--csv", help="зберегти повні таблиці форм у CSV")
    a = ap.parse_args()
    a.slots = {k: int(v) for k, v in parse_kv(a.slots, "--slots").items()}
    a.units = {k: int(v) for k, v in parse_kv(a.units, "--units").items()}
    if min(a.rows, a.cols, a.procs, a.stages) < 1:
        raise SystemExit("Кількість процесорів/шарів має бути додатною")
    times = get_times(a)
    rows = [] if a.csv else None

    if a.i:
        while True:
            try:
                expr = input("\nВираз (порожній рядок - вихід): ")
            except EOFError:
                break
            if not expr.strip():
                break
            process(expr, a, times, rows)
    else:
        for expr in (a.exprs or TEST_CASES):
            process(expr, a, times, rows)

    if a.csv and rows:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh, delimiter=";")
            w.writerow(["expr", "system", "P", "no", "ops", "levels", "T1", "Tcrit", "Tp", "S", "E",
                        "S0", "E0", "optimal", "form"])
            w.writerows(rows)
        print(f"\nТаблицю збережено: {a.csv}")


if __name__ == "__main__":
    main()
