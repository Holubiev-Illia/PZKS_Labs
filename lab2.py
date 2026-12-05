import sys
import math
import random
import heapq
from itertools import count

from lab1 import analyze, print_report, TokenType


class Node:
    def __init__(self, kind, value, children=()):
        self.kind = kind
        self.value = value
        self.children = list(children)
        self.height = 0 if not self.children else 1 + max(c.height for c in self.children)

    @staticmethod
    def leaf(v):
        return Node("leaf", v)

    @staticmethod
    def bin(op, a, b):
        return Node("bin", op, [a, b])

    @staticmethod
    def neg(a):
        return Node("neg", "-", [a])

    @staticmethod
    def func(name, a):
        return Node("func", name, [a])


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self):
        t = self.tokens[self.i]
        self.i += 1
        return t

    def parse(self):
        node = self.expr()
        return node

    def expr(self):
        node = self.term()
        while self.peek() and self.peek().type == TokenType.OP and self.peek().value in "+-":
            op = self.take().value
            node = Node.bin(op, node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek() and self.peek().type == TokenType.OP and self.peek().value in "*/":
            op = self.take().value
            node = Node.bin(op, node, self.factor())
        return node

    def factor(self):
        t = self.peek()
        if t.type == TokenType.OP and t.value in "+-":
            self.take()
            inner = self.factor()
            return Node.neg(inner) if t.value == "-" else inner
        return self.primary()

    def primary(self):
        t = self.take()
        if t.type in (TokenType.NUMBER, TokenType.ID):
            return Node.leaf(t.value)
        if t.type == TokenType.FUNC:
            self.take()
            arg = self.expr()
            self.take()
            return Node.func(t.value, arg)
        node = self.expr()
        self.take()
        return node


def is_additive(n):
    return n.kind == "neg" or (n.kind == "bin" and n.value in "+-")


def is_multiplicative(n):
    return n.kind == "bin" and n.value in "*/"


def collect(n, inv, ops, out):
    same, other = ops
    if n.kind == "bin" and n.value == same:
        collect(n.children[0], inv, ops, out)
        collect(n.children[1], inv, ops, out)
    elif n.kind == "bin" and n.value == other:
        collect(n.children[0], inv, ops, out)
        collect(n.children[1], not inv, ops, out)
    elif ops == ("+", "-") and n.kind == "neg":
        collect(n.children[0], not inv, ops, out)
    else:
        out.append((inv, n))


def balance(items, same, other):
    order = count()
    heap = [(node.height, next(order), node, inv) for node, inv in items]
    heapq.heapify(heap)
    while len(heap) > 1:
        ha, ia, a, inv_a = heapq.heappop(heap)
        hb, ib, b, inv_b = heapq.heappop(heap)
        if ib < ia:
            a, b, inv_a, inv_b = b, a, inv_b, inv_a
        if inv_a == inv_b:
            node, inv = Node.bin(same, a, b), inv_a
        elif inv_b:
            node, inv = Node.bin(other, a, b), False
        else:
            node, inv = Node.bin(other, b, a), False
        heapq.heappush(heap, (node.height, next(order), node, inv))
    _, _, node, inv = heap[0]
    return node, inv


def build_signed(n):
    if n.kind == "leaf":
        return n, False
    if n.kind == "func":
        return Node.func(n.value, build(n.children[0])), False
    if is_additive(n):
        parts = []
        collect(n, False, ("+", "-"), parts)
        items = []
        for inv, raw in parts:
            node, negative = build_signed(raw)
            items.append((node, inv != negative))
        return balance(items, "+", "-")
    parts = []
    collect(n, False, ("*", "/"), parts)
    items, sign = [], False
    for inv, raw in parts:
        node, negative = build_signed(raw)
        sign ^= negative
        items.append((node, inv))
    node, inv = balance(items, "*", "/")
    if inv:
        node = Node.bin("/", Node.leaf("1"), node)
    return node, sign


def negate(n):
    if n.kind == "neg":
        return n.children[0]
    if n.kind == "bin":
        a, b = n.children
        if n.value == "-":
            return Node.bin("-", b, a)
        if n.value == "+":
            low, high = (a, b) if a.height <= b.height else (b, a)
            return Node.bin("-", negate(low), high)
        if a.height <= b.height:
            return Node.bin(n.value, negate(a), b)
        return Node.bin(n.value, a, negate(b))
    return Node.neg(n)


def build(n):
    node, negative = build_signed(n)
    return negate(node) if negative else node


PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def prec(n):
    if n.kind == "bin":
        return PREC[n.value]
    if n.kind == "neg":
        return 3
    return 4


def to_str(n):
    if n.kind == "leaf":
        return n.value
    if n.kind == "func":
        return f"{n.value}({to_str(n.children[0])})"
    if n.kind == "neg":
        c = n.children[0]
        s = to_str(c)
        return f"-({s})" if prec(c) < 3 else f"-{s}"
    a, b = n.children
    p = PREC[n.value]
    sa, sb = to_str(a), to_str(b)
    if prec(a) <= p or a.kind == "neg":
        sa = f"({sa})"
    if prec(b) <= p or b.kind == "neg":
        sb = f"({sb})"
    return f"{sa}{n.value}{sb}"


def label(n):
    return n.value


def draw(n):
    if n.kind == "leaf":
        s = n.value
        return [s], len(s), len(s) // 2
    if len(n.children) == 1:
        lines, w, m = draw(n.children[0])
        lab = label(n)
        start = max(0, m - len(lab) // 2)
        w2 = max(w, start + len(lab))
        top = (" " * start + lab).ljust(w2)
        mid = (" " * m + "│").ljust(w2)
        return [top, mid] + [l.ljust(w2) for l in lines], w2, m
    left, lw, lm = draw(n.children[0])
    right, rw, rm = draw(n.children[1])
    lab = label(n)
    gap = max(3, len(lab) + 2)
    rpos = lw + gap + rm
    root = (lm + rpos) // 2
    width = lw + gap + rw
    line = [" "] * width
    line[lm] = "┌"
    for k in range(lm + 1, rpos):
        line[k] = "─"
    line[rpos] = "┐"
    start = root - len(lab) // 2
    for k, ch in enumerate(lab):
        line[start + k] = ch
    rows = ["".join(line)]
    for k in range(max(len(left), len(right))):
        l = left[k] if k < len(left) else " " * lw
        r = right[k] if k < len(right) else " " * rw
        rows.append(l + " " * gap + r)
    return rows, width, root


def tiers(root):
    by_tier = {}

    def visit(n):
        for c in n.children:
            visit(c)
        if n.kind != "leaf":
            by_tier.setdefault(n.height, []).append(n)

    visit(root)
    names = {}
    counter = count(1)
    for h in sorted(by_tier):
        for n in by_tier[h]:
            names[id(n)] = f"t{next(counter)}"

    def ref(n):
        return n.value if n.kind == "leaf" else names[id(n)]

    result = []
    for h in sorted(by_tier):
        ops = []
        for n in by_tier[h]:
            if n.kind == "bin":
                ops.append(f"{names[id(n)]} = {ref(n.children[0])} {n.value} {ref(n.children[1])}")
            elif n.kind == "neg":
                ops.append(f"{names[id(n)]} = -{ref(n.children[0])}")
            else:
                ops.append(f"{names[id(n)]} = {n.value}({ref(n.children[0])})")
        result.append((h, ops))
    return result


FUNCS = {
    "sin": math.sin, "cos": math.cos, "tg": math.tan, "ctg": lambda x: 1 / math.tan(x),
    "exp": math.exp, "ln": math.log, "lg": math.log10, "sqrt": math.sqrt, "abs": abs,
}


def evaluate(n, env):
    if n.kind == "leaf":
        return env[n.value] if n.value in env else float(n.value)
    if n.kind == "neg":
        return -evaluate(n.children[0], env)
    if n.kind == "func":
        return FUNCS[n.value.lower()](evaluate(n.children[0], env))
    a, b = (evaluate(c, env) for c in n.children)
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b if b else math.inf}[n.value]


def variables(n):
    if n.kind == "leaf":
        return set() if n.value[0].isdigit() else {n.value}
    return set().union(*(variables(c) for c in n.children))


def same(x, y):
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def verify(source, tree):
    names = variables(source)
    if not names:
        x, y = evaluate(source, {}), evaluate(tree, {})
        verdict = "збігаються" if same(x, y) else "НЕ збігаються"
        return f"Значення: вихідний вираз = {x:g}, паралельна форма = {y:g} ({verdict})"
    rnd = random.Random(0)
    checks = 0
    for _ in range(50):
        env = {v: rnd.uniform(1, 3) for v in names}
        try:
            x, y = evaluate(source, env), evaluate(tree, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            continue
        if not same(x, y):
            return "Перевірка еквівалентності: НЕ збігається"
        checks += 1
        if checks == 10:
            break
    return f"Перевірка еквівалентності на {checks} наборах випадкових значень змінних: збігається"


def count_ops(n):
    return (0 if n.kind == "leaf" else 1) + sum(count_ops(c) for c in n.children)


def process(expr):
    tokens, errors, stats = analyze(expr)
    if errors:
        print_report(expr, errors, stats)
        print("Вираз містить помилки, побудова дерева неможлива.")
        return None
    source = Parser(tokens).parse()
    tree = build(source)
    print(f"\nВхідний вираз:     {expr}")
    print(f"Паралельна форма:  {to_str(tree)}")
    print()
    for row in draw(tree)[0]:
        print("   " + row.rstrip())
    print()
    levels = tiers(tree)
    for h, ops in levels:
        print(f"Ярус {h}: " + ";  ".join(ops))
    width = max((len(ops) for _, ops in levels), default=0)
    print()
    print(f"Кількість операцій: {count_ops(tree)}")
    print(f"Висота дерева: {source.height} (вихідний вираз) -> {tree.height} (паралельна форма)")
    print(f"Максимальна ширина ярусу: {width}")
    print(verify(source, tree))
    print("-" * 70)
    return tree


TEST_CASES = [
    "A/S/D/F/G/H",
    "A-S-D-F-G-H",
    "(A+B)+C/D+G+(K/L+M+N)",
    "a+b+c+d+e+f+g+h",
    "a-b-c-d-e-f-g-h",
    "a/b/c/d/e/f/g/h",
    "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j",
    "a+(b+c+d+(e+f)+g)+h",
    "a-((b-c-d)-(e-f)-g)-h",
    "5040/8/7/6/5/4/3/2",
    "10-9-8-7-6-5-4-3-2-1",
    "64-(32-16)-8-(4-2-1)",
    "a-b*(k-t)-(f-g)*(f-5.9-q)-(f+g)/(d+q-w)",
    "-a*b + sin(x+y*z) - c/(d-e)",
    "23+1.3.4-56(dfk+6)",
    "(a+b)(c-d)",
]


def main():
    args = sys.argv[1:]
    if "-i" in args:
        while True:
            try:
                expr = input("\nВираз (порожній рядок - вихід): ")
            except EOFError:
                break
            if not expr.strip():
                break
            process(expr)
        return
    for expr in (args or TEST_CASES):
        process(expr)


if __name__ == "__main__":
    main()
