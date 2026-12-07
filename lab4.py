import sys

from lab1 import analyze, print_report
from lab2 import Parser, collect
from lab3 import (normalize_term, sum_str, equivalent_forms, characterize,
                  check_equivalence, print_tree, MAX_FORMS)

ONE = ("leaf", "1")


def is_additive(n):
    return n.kind == "neg" or (n.kind == "bin" and n.value in "+-")


def to_sum(node):
    out = []

    def walk(n, sign):
        if n.kind == "bin" and n.value in "+-":
            walk(n.children[0], sign)
            add(n.children[1], sign if n.value == "+" else -sign)
        elif n.kind == "neg":
            add(n.children[0], -sign)
        else:
            add(n, sign)

    def add(n, sign):
        if is_additive(n):
            out.append(normalize_term((sign, (("paren", to_sum(n)),), ())))
        else:
            out.append(to_term(n, sign))

    walk(node, 1)
    return tuple(out)


def to_term(node, sign):
    parts = []
    collect(node, False, ("*", "/"), parts)
    num, den = [], []
    for inv, f in parts:
        while f.kind == "neg" and not is_additive(f.children[0]):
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


def clean(term):
    sign, num, den = normalize_term(term)
    if len(num) > 1:
        rest = tuple(f for f in num if f != ONE)
        num = rest or (ONE,)
    return sign, num, den


def multiply_into(paren_sum, sign, before, den, after=()):
    return tuple(clean((sign * s, tuple(before) + n + tuple(after), tuple(den) + d)) for s, n, d in paren_sum)


def product_of(sums):
    result = ((1, (), ()),)
    for s in sums:
        result = tuple(clean((a[0] * b[0], a[1] + b[1], a[2] + b[2])) for a in result for b in s)
    return result


def without(seq, index):
    return seq[:index] + seq[index + 1:]


def term_moves(term, full_only=False):
    sign, num, den = term
    for j, f in enumerate(num):
        if f[0] != "paren":
            continue
        others = without(num, j)
        yield multiply_into(f[1], sign, num[:j], den, num[j + 1:])
        if full_only:
            return
        if len(others) + len(den) >= 2:
            for k, g in enumerate(others):
                if g[0] == "paren":
                    continue
                inner = multiply_into(f[1], 1, (g,), ())
                yield (clean((sign, without(others, k) + (("paren", inner),), den)),)
            for k, g in enumerate(den):
                if g[0] == "paren":
                    continue
                inner = multiply_into(f[1], 1, (), (g,))
                yield (clean((sign, others + (("paren", inner),), without(den, k))),)
        for k in range(j + 1, len(num)):
            if num[k][0] == "paren":
                merged = ("paren", product_of([f[1], num[k][1]]))
                rest = tuple(x for i, x in enumerate(num) if i not in (j, k))
                yield (clean((sign, rest + (merged,), den)),)
    if full_only:
        return
    parens = [i for i, f in enumerate(den) if f[0] == "paren"]
    for a in range(len(parens)):
        for b in range(a + 1, len(parens)):
            i, k = parens[a], parens[b]
            merged = ("paren", product_of([den[i][1], den[k][1]]))
            rest = tuple(x for n, x in enumerate(den) if n not in (i, k))
            yield (clean((sign, num, rest + (merged,))),)


def replace_term(s, i, new_terms):
    return s[:i] + tuple(new_terms) + s[i + 1:]


def nested_moves(s, top):
    for i, (sign, num, den) in enumerate(s):
        for side, factors in ((1, num), (2, den)):
            for j, f in enumerate(factors):
                if f[0] == "leaf":
                    continue
                inner = f[2] if f[0] == "func" else f[1]
                for new_inner in top(inner):
                    nf = (f[0], f[1], new_inner) if f[0] == "func" else ("paren", new_inner)
                    lst = list(factors)
                    lst[j] = nf
                    term = (sign, tuple(lst), den) if side == 1 else (sign, num, tuple(lst))
                    yield replace_term(s, i, [clean(term)])


def moves(s):
    for i, term in enumerate(s):
        for new_terms in term_moves(term):
            yield replace_term(s, i, new_terms)
    yield from nested_moves(s, moves)


def first_full_move(s):
    for new in nested_moves(s, lambda inner: [m] if (m := first_full_move(inner)) else []):
        return new
    parens_in_den = [(i, t) for i, t in enumerate(s) if sum(f[0] == "paren" for f in t[2]) >= 2]
    for i, (sign, num, den) in parens_in_den:
        sums = [f[1] for f in den if f[0] == "paren"]
        rest = tuple(f for f in den if f[0] != "paren")
        return replace_term(s, i, [clean((sign, num, rest + (("paren", product_of(sums)),)))])
    for i, term in enumerate(s):
        for new_terms in term_moves(term, full_only=True):
            return replace_term(s, i, new_terms)
    return None


def expansion_chain(s):
    chain = [s]
    while True:
        nxt = first_full_move(chain[-1])
        if nxt is None:
            return chain
        chain.append(nxt)


def run(expr, show_all=False):
    tokens, errors, stats = analyze(expr)
    if errors:
        print_report(expr, errors, stats)
        print("Вираз містить помилки, побудова еквівалентних форм неможлива.")
        return None
    original = Parser(tokens).parse()
    s0 = to_sum(original)
    chain = expansion_chain(s0)
    found = {sum_str(s): s for s in chain}
    for s in equivalent_forms(s0, moves):
        if len(found) >= MAX_FORMS:
            break
        found.setdefault(sum_str(s), s)
    forms = [characterize(s) for s in found.values()]

    print("=" * 100)
    print(f"Вхідний вираз: {expr}")
    print("=" * 100)
    print("Послідовне розкриття дужок:")
    for i, s in enumerate(chain):
        print(f"  крок {i}: {sum_str(s)}")
    if len(chain) == 1:
        print("  дужок, які можна розкрити, немає")
    print()
    print(f"Кількість еквівалентних форм (розкриття дужок): {len(forms)}"
          + (" (досягнуто ліміту)" if len(forms) >= MAX_FORMS else ""))
    print(f"{'№':>4} {'Опер.':>6} {'Ярусів':>7} {'T1':>5} {'Tp':>5}  Форма")
    for i, f in enumerate(forms, 1):
        mark = " (вихідна)" if i == 1 else (" (дужки розкрито повністю)" if i == len(chain) else "")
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
    "a*(b+c)",
    "(a+b)*(c+d)",
    "x-(y-(z-w))",
    "a*b*(c-d)/e",
    "(a+b)/(c+d)/(e+f)",
    "2*(x+y)*sin(a*(b+c))",
    "a-b*(k-t)-(f-g)*(f-5.9-q)-(f+g)/(d+q-w)",
    "a-b*c+k",
    "A - B*c - L*k*2 + D*t/d*y - H + Q*3 - J*(w-1)/r + P",
    "A-B*c-J*(d*t*j-u*t+c*r-1+w-k/q+m*(n-k*s+z*(y+u*p-y/r-5)+x+t/2))/r+P",
    "a + b*c + d + e*f*g + h*i + j*(k + L + m*(n-p*q+r) - s*t)",
    "exp(sin(a+b/2-pi)+a*cos(a*pi+b*pi/3-w+k*t)-5+log(2.72)/T-1)+2048+a+b*c+log(t-1)-2*log(Q)-8*d/dt*exp(t/2+H)-sin(a)/cos(a)",
    "a*(b+c",
]


def main():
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
            run(expr, show_all)
        return
    for expr in (args or TEST_CASES):
        run(expr, show_all)


if __name__ == "__main__":
    main()
