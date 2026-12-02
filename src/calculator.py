import sympy as sp

def calculate_expression(expression: str):
    allowed = set("0123456789.+-*/()^ ")
    if not expression or any(ch not in allowed for ch in expression):
        raise ValueError("Use only numbers, parentheses and + - * / ^ operators.")
    expr = sp.sympify(expression.replace("^", "**"), evaluate=True)
    if expr.free_symbols:
        raise ValueError("Use a numeric expression without variables.")
    return str(sp.N(expr, 12))
