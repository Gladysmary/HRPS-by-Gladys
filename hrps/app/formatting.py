"""Display formatting (NFR3): currency with the right sign, plain-language labels."""

import json
import math

SYMBOLS = {"NGN": "₦", "USD": "$"}
STATUS_LABELS = {"forecast": "Forecast", "projection": "Projection (actual + forecast)",
                 "incomplete": "Incomplete (part of period not forecast)"}
PERIOD_LABELS = {"M": "Monthly", "Q": "Quarterly", "A": "Annual"}


def money(value, currency="NGN", compact=False):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    sign = SYMBOLS.get(currency, "")
    if compact:
        for size, suffix in ((1e9, "bn"), (1e6, "m"), (1e3, "k")):
            if abs(value) >= size:
                return f"{sign}{value / size:,.1f}{suffix}"
    return f"{sign}{value:,.0f}"


def number(value, digits=2):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:,.{digits}f}"


def register(app):
    app.jinja_env.filters["money"] = money
    app.jinja_env.filters["number"] = number
    app.jinja_env.filters["fromjson"] = json.loads
    app.jinja_env.globals["STATUS_LABELS"] = STATUS_LABELS
    app.jinja_env.globals["PERIOD_LABELS"] = PERIOD_LABELS
