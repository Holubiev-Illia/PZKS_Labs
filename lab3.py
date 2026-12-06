import sys
import math
import random
from collections import Counter, deque

from lab1 import analyze, print_report
from lab2 import Parser, collect, build, to_str, draw, tiers, count_ops, evaluate, variables

COST = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 1, "func": 5}
MAX_FORMS = 300


def to_sum(node):
    parts = []
    collect(node, False, ("+", "-"), parts)
    return tuple(to_term(raw, -1 if inv else 1) for inv, raw in parts)


def to_term(node, sign):
    parts = []
    collect(node, False, ("*", "/"), parts)
    num, den = [], []
    for inv, f in parts:
        while f.kind == "neg":
            sign = -sign
            f = f.children[0]
        (den if inv else num).append(to_factor(f))
    return normalize_term((sign, tuple(num), tuple(den)))


def to_factor(node):
    if node.kind == "leaf":
        return ("leaf", node.value)
    if node.kind == "func":
        return ("func", node.value, to_sum(node.children[0]))
    return ("paren", to_sum(node))


def normalize_term(term):
    sign, num, den = term
    new_num, new_den = [], []
    for target, other, factors in ((new_num, new_den, num), (new_den, new_num, den)):
        for f in factors:
            if f[0] == "paren" and len(f[1]) == 1:
                s, n, d = f[1][0]
                sign *= s
                target.extend(n)
                other.extend(d)
            else:
                target.append(f)
    return sign, tuple(new_num), tuple(new_den)


def sum_str(s):
    out = []
    for i, (sign, num, den) in enumerate(s):
        body = term_str(num, den)
        if i == 0:
            out.append(("-" if sign < 0 else "") + body)
        else:
            out.append(("-" if sign < 0 else "+") + body)
    return "".join(out)


def term_str(num, den):
    text = "*".join(factor_str(f) for f in num) if num else "1"
    for f in den:
        text += "/" + factor_str(f)
    return text


def factor_str(f):
    if f[0] == "leaf":
        return f[1]
    if f[0] == "func":
        return f"{f[1]}({sum_str(f[2])})"
    return f"({sum_str(f[1])})"


def remove_one(factors, items):
    rest = list(factors)
    for k in items:
        rest.remove(k)
    return tuple(rest)


def factor_group(s, group, num_common, den_common):
    members = [s[i] for i in group]
    flip = all(t[0] < 0 for t in members)
    inner = tuple(
        normalize_term(((-t[0] if flip else t[0]), remove_one(t[1], num_common), remove_one(t[2], den_common)))
        for t in members)
    new_term = normalize_term((-1 if flip else 1, tuple(num_common) + (("paren", inner),), tuple(den_common)))
    result = []
    for i, t in enumerate(s):
        if i == group[0]:
            result.append(new_term)
        elif i not in group:
            result.append(t)
    return tuple(result)


def common(multisets):
    c = multisets[0]
    for m in multisets[1:]:
        c = c & m
    return list(c.elements())


def contains(factors, part):
    have = Counter(factors)
    return all(have[k] >= v for k, v in Counter(part).items())


def top_moves(s):
    if len(s) < 2:
        return
    for side in (1, 2):
        candidates = set()
        for t in s:
            for f in t[side]:
                if f != ("leaf", "1"):
                    candidates.add((f,))
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                c = common([Counter(s[i][side]), Counter(s[j][side])])
                c = [f for f in c if f != ("leaf", "1")]
                if c:
                    candidates.add(tuple(sorted(c, key=factor_str)))
        for chosen in sorted(candidates, key=lambda c: (len(c), [factor_str(f) for f in c])):
            group = [i for i, t in enumerate(s) if contains(t[side], chosen)]
            if len(group) < 2:
                continue
            if side == 1:
                yield factor_group(s, group, list(chosen), [])
            else:
                yield factor_group(s, group, [], list(chosen))


def moves(s):
    yield from top_moves(s)
    for i, (sign, num, den) in enumerate(s):
        for side, factors in ((1, num), (2, den)):
            for j, f in enumerate(factors):
                if f[0] == "leaf":
                    continue
                inner = f[2] if f[0] == "func" else f[1]
                for new_inner in moves(inner):
                    nf = (f[0], f[1], new_inner) if f[0] == "func" else ("paren", new_inner)
                    lst = list(factors)
                    lst[j] = nf
                    term = (sign, tuple(lst), den) if side == 1 else (sign, num, tuple(lst))
                    yield s[:i] + (normalize_term(term),) + s[i + 1:]


def equivalent_forms(s0, neighbours, limit=MAX_FORMS):
    seen = {sum_str(s0): s0}
    queue = deque([s0])
    while queue and len(seen) < limit:
        s = queue.popleft()
        for n in neighbours(s):
            key = sum_str(n)
            if key not in seen:
                seen[key] = n
                queue.append(n)
                if len(seen) >= limit:
                    break
    return list(seen.values())


def cost_of(n):
    if n.kind == "leaf":
        return 0
    if n.kind == "bin":
        return COST[n.value]
    return COST[n.kind]


def times(n):
    if n.kind == "leaf":
        return 0, 0
    child = [times(c) for c in n.children]
    own = cost_of(n)
    return own + sum(c[0] for c in child), own + max(c[1] for c in child)


def parse(text):
    tokens, errors, stats = analyze(text)
    return Parser(tokens).parse()


def characterize(s):
    text = sum_str(s)
    source = parse(text)
    tree = build(source)
    t1, tp = times(tree)
    return {"text": text, "source": source, "tree": tree, "ops": count_ops(tree),
            "height": tree.height, "t1": t1, "tp": tp}


def check_equivalence(original, forms):
    names = variables(original)
    rnd = random.Random(1)
    envs = []
    while len(envs) < 5:
        env = {v: rnd.uniform(1, 3) for v in names}
        try:
            envs.append((env, evaluate(original, env)))
        except (ValueError, ZeroDivisionError, OverflowError):
            pass
    bad = []
    for f in forms:
        for env, expected in envs:
            try:
                got = evaluate(f["source"], env)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            if not math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9):
                bad.append(f["text"])
                break
    return bad


def print_tree(f):
    print(f"Паралельна форма:  {to_str(f['tree'])}")
    print()
    for row in draw(f["tree"])[0]:
        print("   " + row.rstrip())
    print()
    for h, ops in tiers(f["tree"]):
        print(f"Ярус {h}: " + ";  ".join(ops))


def run(expr, neighbours, title, show_all=False):
    tokens, errors, stats = analyze(expr)
    if errors:
        print_report(expr, errors, stats)
        print("Вираз містить помилки, побудова еквівалентних форм неможлива.")
        return None
    original = Parser(tokens).parse()
    s0 = to_sum(original)
    forms = [characterize(s) for s in equivalent_forms(s0, neighbours)]
    print("=" * 100)
    print(f"Вхідний вираз: {expr}")
    print(f"{title}: {len(forms)}" + (" (досягнуто ліміту)" if len(forms) >= MAX_FORMS else ""))
    print("=" * 100)
    print(f"{'№':>4} {'Опер.':>6} {'Ярусів':>7} {'T1':>5} {'Tp':>5}  Форма")
    for i, f in enumerate(forms, 1):
        mark = " (вихідна)" if i == 1 else ""
        print(f"{i:>4} {f['ops']:>6} {f['height']:>7} {f['t1']:>5} {f['tp']:>5}  {f['text']}{mark}")
    best_i, best = min(enumerate(forms, 1), key=lambda p: (p[1]["tp"], p[1]["ops"], p[1]["height"], p[0]))
    print()
    print(f"Найкраща форма: №{best_i}  {best['text']}")
    print(f"Порівняно з вихідною: операцій {forms[0]['ops']} -> {best['ops']}, ярусів {forms[0]['height']} -> "
          f"{best['height']}, T1 {forms[0]['t1']} -> {best['t1']}, Tp {forms[0]['tp']} -> {best['tp']}")
    print()
    for i, f in enumerate(forms, 1):
        if show_all or i == best_i:
            if show_all:
                print(f"--- Форма №{i}")
            print_tree(f)
            print()
    bad = check_equivalence(original, forms)
    if bad:
        print("НЕ еквівалентні вихідному виразу: " + "; ".join(bad))
    else:
        print(f"Перевірка обчисленням: усі отримані форми ({len(forms)}) дають те саме значення, що й вихідний вираз")
    print()
    return forms


TEST_CASES = [
    "a*b + a*c",
    "a*b*c + a*b*d + a*e + f*b",
    "2*x*y - 2*x*z + x/w - y*z/w",
    "a*b + a*c + b*c + b*d",
    "-a*b - a*c + d*sin(x*y + x*z)",
    "a-b*c+k",
    "A - B*c - L*k*2 + D*t/d*y - H + Q*3 - J*(w-1)/r + P",
    "A-B*c-J*(d*t*j-u*t+c*r-1+w-k/q+m*(n-k*s+z*(y+u*p-y/r-5)+x+t/2))/r+P",
    "a + b*c + d + e*f*g + h*i + j*(k + L + m*(n-p*q+r) - s*t)",
    "exp(sin(a+b/2-pi)+a*cos(a*pi+b*pi/3-w+k*t)-5+log(2.72)/T-1)+2048+a+b*c+log(t-1)-2*log(Q)-8*d/dt*exp(t/2+H)-sin(a)/cos(a)",
    "a*b+*c",
]


def main(neighbours=moves, title="Кількість еквівалентних форм (винесення спільного множника)", tests=TEST_CASES):
    args = sys.argv[1:]
    show_all = "-a" in args
    args = [a for a in args if a != "-a"]
    if "-i" in args:
        while True:
            try:
                expr = input("\nВираз (порожній рядок - вихід): ")
            except EOFError:
                break
            if not expr.strip():
                break
            run(expr, neighbours, title, show_all)
        return
    for expr in (args or tests):
        run(expr, neighbours, title, show_all)


if __name__ == "__main__":
    main()
