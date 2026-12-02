import re
import sys
from enum import Enum, auto


class TokenType(Enum):
    NUMBER = auto()
    ID = auto()
    FUNC = auto()
    OP = auto()
    LPAREN = auto()
    RPAREN = auto()
    UNKNOWN = auto()
    EOF = auto()


FUNCTIONS = {"sin", "cos", "tg", "ctg", "exp", "ln", "lg", "sqrt", "abs"}


class Token:
    def __init__(self, type, value, pos, error=None):
        self.type = type
        self.value = value
        self.pos = pos
        self.error = error

    def __repr__(self):
        return f"{self.type.name}({self.value})"


class Lexer:
    TOKEN_RE = re.compile(r"\s+|[+\-*/]|\(|\)|[^\s+\-*/()]+")
    NUMBER_RE = re.compile(r"\d+(\.\d+)?")
    ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

    def __init__(self, text):
        self.text = text

    def tokenize(self):
        tokens = []
        for m in self.TOKEN_RE.finditer(self.text):
            value, pos = m.group(), m.start()
            if value.isspace():
                continue
            if value in "+-*/":
                tokens.append(Token(TokenType.OP, value, pos))
            elif value == "(":
                tokens.append(Token(TokenType.LPAREN, value, pos))
            elif value == ")":
                tokens.append(Token(TokenType.RPAREN, value, pos))
            else:
                tokens.append(self.classify_word(value, pos))
        tokens.append(Token(TokenType.EOF, "", len(self.text)))
        return tokens

    def classify_word(self, w, pos):
        if self.NUMBER_RE.fullmatch(w):
            return Token(TokenType.NUMBER, w, pos)
        if self.ID_RE.fullmatch(w):
            kind = TokenType.FUNC if w.lower() in FUNCTIONS else TokenType.ID
            return Token(kind, w, pos)

        bad = [c for c in w if not (c.isalnum() or c in "_.")]
        if bad and len(bad) == len(w):
            return Token(TokenType.UNKNOWN, w, pos, f"Недопустимий символ '{w}'")
        if bad:
            msg = f"Недопустимий символ '{bad[0]}' у лексемі '{w}'"
        elif any(c.isalpha() and not c.isascii() for c in w):
            msg = f"Ім'я '{w}' містить недопустимі літери (дозволено лише латиницю)"
        elif w[0].isdigit() or w[0] == ".":
            if re.fullmatch(r"[\d.]+", w):
                if w.count(".") > 1:
                    msg = f"Некоректна константа '{w}': більше однієї десяткової крапки"
                elif w.endswith("."):
                    msg = f"Некоректна константа '{w}': після крапки немає цифр"
                else:
                    msg = f"Некоректна константа '{w}': перед крапкою немає цифр"
            else:
                msg = f"Некоректне ім'я '{w}': ім'я змінної не може починатися з цифри"
        else:
            msg = f"Некоректне ім'я змінної '{w}': недопустима крапка в імені"
        kind = TokenType.NUMBER if (w[0].isdigit() or w[0] == ".") else TokenType.ID

        return Token(kind, w, pos, msg)


class State(Enum):
    START = "S0"
    OPERAND = "S1"
    OPERATOR = "S2"
    LPAREN = "S3"
    FUNC = "S4"


class Sym(Enum):
    OPERAND = "операнд"
    FUNC = "функція"
    ADD = "+ -"
    MUL = "* /"
    LPAREN = "("
    RPAREN = ")"
    END = "кінець"


START_ERR = "StatementStartError"
END_ERR = "StatementEndError"
CONTENT_ERR = "StatementContentError"
BRACKETS_ERR = "BracketsError"
IDENT_ERR = "InvalidIdentifier"

ERROR_NAMES = {
    START_ERR: "Початок виразу",
    END_ERR: "Кінець виразу",
    CONTENT_ERR: "Середина виразу",
    BRACKETS_ERR: "Дужки",
    IDENT_ERR: "Імена / константи / символи",
}


S, Y = State, Sym
TRANSITIONS = {
    (S.START, Y.OPERAND): (S.OPERAND, None),
    (S.START, Y.FUNC):    (S.FUNC, None),
    (S.START, Y.ADD):     (S.OPERATOR, None),
    (S.START, Y.MUL):     (S.OPERATOR, (START_ERR, "Вираз не може починатися з операції '{cur}'")),
    (S.START, Y.LPAREN):  (S.LPAREN, None),
    (S.START, Y.RPAREN):  (S.START, (START_ERR, "Вираз не може починатися із закритої дужки")),
    (S.START, Y.END):     (S.START, (START_ERR, "Порожній вираз")),

    (S.OPERAND, Y.OPERAND): (S.OPERAND, (CONTENT_ERR, "Пропущено операцію між '{prev}' та '{cur}'")),
    (S.OPERAND, Y.FUNC):    (S.FUNC, (CONTENT_ERR, "Пропущено операцію між '{prev}' та функцією '{cur}'")),
    (S.OPERAND, Y.ADD):     (S.OPERATOR, None),
    (S.OPERAND, Y.MUL):     (S.OPERATOR, None),
    (S.OPERAND, Y.LPAREN):  (S.LPAREN, (CONTENT_ERR, "Пропущено операцію між '{prev}' та '('")),
    (S.OPERAND, Y.RPAREN):  (S.OPERAND, None),
    (S.OPERAND, Y.END):     (S.OPERAND, None),

    (S.OPERATOR, Y.OPERAND): (S.OPERAND, None),
    (S.OPERATOR, Y.FUNC):    (S.FUNC, None),
    (S.OPERATOR, Y.ADD):     (S.OPERATOR, (CONTENT_ERR, "Подвійна операція '{prev}{cur}'")),
    (S.OPERATOR, Y.MUL):     (S.OPERATOR, (CONTENT_ERR, "Подвійна операція '{prev}{cur}'")),
    (S.OPERATOR, Y.LPAREN):  (S.LPAREN, None),
    (S.OPERATOR, Y.RPAREN):  (S.OPERAND, (CONTENT_ERR, "Пропущено операнд між '{prev}' та ')'")),
    (S.OPERATOR, Y.END):     (S.OPERATOR, (END_ERR, "Вираз не може закінчуватися операцією '{prev}'")),

    (S.LPAREN, Y.OPERAND): (S.OPERAND, None),
    (S.LPAREN, Y.FUNC):    (S.FUNC, None),
    (S.LPAREN, Y.ADD):     (S.OPERATOR, None),
    (S.LPAREN, Y.MUL):     (S.OPERATOR, (CONTENT_ERR, "Операція '{cur}' одразу після відкритої дужки")),
    (S.LPAREN, Y.LPAREN):  (S.LPAREN, None),
    (S.LPAREN, Y.RPAREN):  (S.OPERAND, (BRACKETS_ERR, "Порожні дужки '()'")),
    (S.LPAREN, Y.END):     (S.LPAREN, (END_ERR, "Вираз не може закінчуватися відкритою дужкою")),

    (S.FUNC, Y.LPAREN):  (S.LPAREN, None),
    (S.FUNC, Y.END):     (S.FUNC, (END_ERR, "Вираз не може закінчуватися ім'ям функції '{prev}'")),
}

FUNC_ERR = (CONTENT_ERR, "Після функції '{prev}' очікується '('")


def symbol_of(token):
    t = token.type
    if t in (TokenType.NUMBER, TokenType.ID):
        return Sym.OPERAND
    if t == TokenType.FUNC:
        return Sym.FUNC
    if t == TokenType.OP:
        return Sym.ADD if token.value in "+-" else Sym.MUL
    if t == TokenType.LPAREN:
        return Sym.LPAREN
    if t == TokenType.RPAREN:
        return Sym.RPAREN
    if t == TokenType.EOF:
        return Sym.END
    return None


class Validator:
    def __init__(self, tokens):
        self.tokens = tokens
        self.errors_list = []
        self.error_stats = {key: 0 for key in ERROR_NAMES}
        self.trace = []

    def add_error(self, pos, message, error_type):
        self.errors_list.append((pos, error_type, message))
        self.error_stats[error_type] += 1

    def validate(self):
        state = State.START
        stack = []
        prev = None

        for token in self.tokens:
            if token.error:
                self.add_error(token.pos, token.error, IDENT_ERR)
            sym = symbol_of(token)
            if sym is None:
                continue

            new_state, err = self.step(state, sym, token, prev)
            if err:
                self.add_error(token.pos, err[1].format(prev=prev.value if prev else "", cur=token.value), err[0])
            self.trace.append((state, token, new_state))

            if sym == Sym.LPAREN:
                stack.append(token.pos)
            elif sym == Sym.RPAREN and state != State.START:
                if stack:
                    stack.pop()
                else:
                    self.add_error(token.pos, "Закрита дужка без відповідної відкритої "
                                              "(неправильний порядок дужок)", BRACKETS_ERR)
            elif sym == Sym.END:
                if state == State.LPAREN and stack:
                    stack.pop()
                for p in stack:
                    self.add_error(p, "Відкрита дужка не закрита", BRACKETS_ERR)
                if state == State.START and prev is not None:
                    self.errors_list = [e for e in self.errors_list if e[2] != "Порожній вираз"]
                    self.error_stats[START_ERR] -= 1
                    self.add_error(token.pos, "Вираз не містить жодного операнда", START_ERR)

            state = new_state
            prev = token

        self.errors_list.sort(key=lambda e: e[0])
        return self.errors_list, self.error_stats

    @staticmethod
    def step(state, sym, token, prev):
        if (state, sym) in TRANSITIONS:
            return TRANSITIONS[(state, sym)]

        new_state, _ = TRANSITIONS[(State.OPERAND, sym)] if sym in (Sym.ADD, Sym.MUL, Sym.RPAREN) \
            else TRANSITIONS[(State.OPERATOR, sym)]
        return new_state, FUNC_ERR


def analyze(expression):
    tokens = Lexer(expression).tokenize()
    errors, stats = Validator(tokens).validate()
    return tokens[:-1], errors, stats


def print_tokens(tokens):
    print("  Лексеми:")
    print(f"    {'№':>3}  {'Тип':<8} {'Значення':<12} Позиція")
    for i, t in enumerate(tokens, 1):
        mark = "  <- помилка" if t.error else ""
        print(f"    {i:>3}  {t.type.name:<8} {t.value:<12} {t.pos + 1}{mark}")


def print_report(expression, errors_list, error_stats):
    print(f"\nВхідний вираз: \"{expression}\"")
    if errors_list:
        pointer = [" "] * (len(expression) + 1)
        for pos, _, _ in errors_list:
            pointer[pos] = "^"
        print(f"Помилки:        {''.join(pointer).rstrip()}")
        for pos, kind, msg in errors_list:
            print(f" -> поз. {pos + 1:>2} [{ERROR_NAMES[kind]}]: {msg}")
        print(f"Усього помилок: {len(errors_list)}")
    else:
        print(" -> Помилок не знайдено. Вираз коректний.")

    stats = ", ".join(f"{ERROR_NAMES[k]}: {v}" for k, v in error_stats.items())
    print(f"Статистика: {stats}")
    print("-" * 70)


def print_transition_table():
    syms = list(Sym)
    print(f"{'Стан':<16}" + "".join(f"{s.value:<12}" for s in syms))
    for st in State:
        row = f"{st.value + ' ' + st.name:<16}"
        for sy in syms:
            nxt, err = Validator.step(st, sy, None, None)
            cell = nxt.value + ("*" if err else "")
            row += f"{cell:<12}"
        print(row)
    print("* - перехід із фіксацією помилки")


TEST_CASES = [

    "2 * (a + b) - 4 / sin(x)",
    "-a + (-b * c) / (d - 5.9)",
    "a-b*(k-t)-(f-g)*(f-5.9-q)-(f+g)/(d+q-w)",

    "* / 5.5.5 ( 6 7 ) (",
    "23+1.3.4-56(dfk+6)",
    "cos(54) + ()",
    "(9+c)(5-3)",
    "*a + nb -",
    "((a+b)",
    "1.2.3 + $var ++ a 5",
    ") a ( () ) *",
    "(*a) + b(c+d)",
    "2ab + 5. + x_1 + .7",
    "a + sin x - cos",
    "a,b + c^2 + змінна",
    "(a+b))*(c",
    "a + (b - )",
    "",
]


def main():
    args = sys.argv[1:]
    show_tokens = "-t" in args
    args = [a for a in args if a != "-t"]

    if "--table" in args:
        print_transition_table()
        return
    if "-i" in args:
        while True:
            try:
                expr = input("\nВираз (порожній рядок - вихід): ")
            except EOFError:
                break
            if not expr.strip():
                break
            tokens, errors, stats = analyze(expr)
            print_report(expr, errors, stats)
            if show_tokens:
                print_tokens(tokens)
        return

    for expr in (args or TEST_CASES):
        tokens, errors, stats = analyze(expr)
        print_report(expr, errors, stats)
        if show_tokens:
            print_tokens(tokens)


if __name__ == "__main__":
    main()
