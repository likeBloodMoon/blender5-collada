# SPDX-FileCopyrightText: 2026 Blender5-Collada Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Safe recursive-descent evaluator for BeamNG jbeam $=... expressions (no eval/Lua).

Supports the observed grammar in BeamNG flexbodies/props/modifiers:
  - String literals ('...' and "..."), numbers, true / false / nil
  - Concatenation (..), arithmetic (+, -, *, /, %), unary (-, +, not)
  - Comparisons (==, ~=, <, >, <=, >=)
  - Short-circuit logical operators (and, or) following Lua truthiness (only False and None are falsy)
  - Variables: $components.a.b, $var_name, indexing [expr]
  - Safe built-ins: round, floor, ceil, abs, min, max, clamp, sign, case, tostring, tonumber, random
  - Non-random expansion of random(n) / random(a, b) into all candidate integer values
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ExprError",
    "eval_bool_expr",
    "eval_mesh_expr",
    "eval_modifier_expr",
    "eval_slot_var_expr",
    "eval_string_expr",
    "extract_string_literals",
]


class ExprError(ValueError):
    """Raised when a jbeam expression cannot be parsed or safely evaluated."""


@dataclass(frozen=True)
class _RandomCandidates:
    """Marker representing a finite set of integer outputs from random(...)."""

    values: tuple[int, ...]


_TOK_RE = re.compile(
    r"""
    \s*(?:
      (?P<STR>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
    | (?P<NUM>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
    | (?P<OP>\.\.|==|~=|<=|>=|[+\-*/%^<>()\[\].,])
    | (?P<VAR>\$[A-Za-z0-9_]+)
    | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<BAD>.)
    )
    """,
    re.VERBOSE,
)

_STR_LIT_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")


def _unescape_str(raw: str) -> str:
    inner = raw[1:-1]
    if "\\" not in inner:
        return inner
    out: list[str] = []
    i = 0
    n = len(inner)
    esc_map = {"n": "\n", "r": "\r", "t": "\t", "\\": "\\", "'": "'", '"': '"'}
    while i < n:
        c = inner[i]
        if c == "\\" and i + 1 < n:
            out.append(esc_map.get(inner[i + 1], inner[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def extract_string_literals(expr_str: str) -> list[str]:
    """Extract all quoted string literals from an expression in source order (deduplicated)."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _STR_LIT_RE.finditer(expr_str):
        val = _unescape_str(m.group(0))
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def _lua_truthy(val: Any) -> bool:
    return val is not False and val is not None


def _lua_to_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return str(val)


def _lua_round(x: Any) -> int:
    fx = float(x)
    return int(math.floor(fx + 0.5)) if fx >= 0 else int(math.ceil(fx - 0.5))


class _ExprParser:
    def __init__(
        self,
        src: str,
        vars_dict: dict[str, Any],
        components_dict: dict[str, Any],
        *,
        expand_random: bool = True,
        eval_stack: frozenset[str] = frozenset(),
    ) -> None:
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        n = len(src)
        while pos < n:
            m = _TOK_RE.match(src, pos)
            if not m:
                break
            pos = m.end()
            kind = m.lastgroup
            if kind is None:
                continue
            text = m.group(kind)
            if kind == "BAD":
                raise ExprError(f"Unexpected token {text!r}")
            self.tokens.append((kind, text))
        self.i = 0
        self.vars = vars_dict
        self.components = components_dict
        self.expand_random = expand_random
        self._eval_stack = eval_stack

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def _consume(self, expected_kind: str | None = None, expected_val: str | None = None) -> tuple[str, str]:
        tok = self._peek()
        if tok is None:
            raise ExprError("Unexpected end of expression")
        if expected_kind is not None and tok[0] != expected_kind:
            raise ExprError(f"Expected {expected_kind}, got {tok[1]!r}")
        if expected_val is not None and tok[1] != expected_val:
            raise ExprError(f"Expected {expected_val!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self) -> Any:
        val = self._parse_or()
        if self._peek() is not None:
            raise ExprError(f"Trailing token {self._peek()[1]!r}")
        return val

    def _parse_or(self, active: bool = True) -> Any:
        left = self._parse_and(active)
        while self._peek() == ("IDENT", "or"):
            self._consume()
            rhs_active = active and (isinstance(left, _RandomCandidates) or not _lua_truthy(left))
            right = self._parse_and(rhs_active)
            if not active:
                continue
            if not rhs_active:
                continue
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                left = self._combine_candidates(left, right, lambda a, b: a if _lua_truthy(a) else b)
            else:
                left = left if _lua_truthy(left) else right
        return left if active else None

    def _parse_and(self, active: bool = True) -> Any:
        left = self._parse_cmp(active)
        while self._peek() == ("IDENT", "and"):
            self._consume()
            rhs_active = active and (isinstance(left, _RandomCandidates) or _lua_truthy(left))
            right = self._parse_cmp(rhs_active)
            if not active:
                continue
            if not rhs_active:
                continue
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                left = self._combine_candidates(left, right, lambda a, b: b if _lua_truthy(a) else a)
            else:
                left = right if _lua_truthy(left) else left
        return left if active else None

    def _parse_cmp(self, active: bool = True) -> Any:
        left = self._parse_concat(active)
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("==", "~=", "<", ">", "<=", ">="):
            op = self._consume()[1]
            right = self._parse_concat(active)
            if active:
                left = self._apply_cmp(op, left, right)
        return left if active else None

    @staticmethod
    def _cmp_scalar(op: str, a: Any, b: Any) -> bool:
        if op == "==":
            if type(a) is bool or type(b) is bool:
                return type(a) is type(b) and a == b
            return a == b
        if op == "~=":
            return not _ExprParser._cmp_scalar("==", a, b)
        if a is None or b is None:
            return False
        fa, fb = float(a), float(b)
        if op == "<":
            return fa < fb
        if op == ">":
            return fa > fb
        if op == "<=":
            return fa <= fb
        if op == ">=":
            return fa >= fb
        raise ExprError(f"Unsupported comparison operator {op!r}")

    def _apply_cmp(self, op: str, left: Any, right: Any) -> Any:
        if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
            return self._combine_candidates(left, right, lambda a, b: self._cmp_scalar(op, a, b))
        return self._cmp_scalar(op, left, right)

    def _parse_concat(self, active: bool = True) -> Any:
        left = self._parse_add(active)
        while self._peek() == ("OP", ".."):
            self._consume()
            right = self._parse_add(active)
            if not active:
                continue
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                left = self._combine_candidates(left, right, lambda a, b: _lua_to_str(a) + _lua_to_str(b))
            else:
                left = _lua_to_str(left) + _lua_to_str(right)
        return left if active else None

    def _parse_add(self, active: bool = True) -> Any:
        left = self._parse_mul(active)
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._consume()[1]
            right = self._parse_mul(active)
            if not active:
                continue
            if op == "+":
                fn = lambda a, b: float(a) + float(b)  # noqa: E731
            else:
                fn = lambda a, b: float(a) - float(b)  # noqa: E731
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                left = self._combine_candidates(left, right, fn)
            else:
                if left is None or right is None:
                    raise ExprError(f"Arithmetic {op!r} on nil")
                left = fn(left, right)
        return left if active else None

    def _parse_mul(self, active: bool = True) -> Any:
        left = self._parse_unary(active)
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("*", "/", "%"):
            op = self._consume()[1]
            right = self._parse_unary(active)
            if not active:
                continue
            if op == "*":
                fn = lambda a, b: float(a) * float(b)  # noqa: E731
            elif op == "/":
                fn = lambda a, b: float(a) / float(b)  # noqa: E731
            else:
                fn = lambda a, b: float(a) % float(b)  # noqa: E731
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                left = self._combine_candidates(left, right, fn)
            else:
                if left is None or right is None:
                    raise ExprError(f"Arithmetic {op!r} on nil")
                left = fn(left, right)
        return left if active else None

    def _parse_unary(self, active: bool = True) -> Any:
        tok = self._peek()
        if tok == ("IDENT", "not"):
            self._consume()
            val = self._parse_unary(active)
            if not active:
                return None
            if isinstance(val, _RandomCandidates):
                return _RandomCandidates(tuple(not _lua_truthy(v) for v in val.values))  # type: ignore[arg-type]
            return not _lua_truthy(val)
        if tok == ("OP", "-"):
            self._consume()
            val = self._parse_unary(active)
            if not active:
                return None
            if isinstance(val, _RandomCandidates):
                return _RandomCandidates(tuple(-float(v) for v in val.values))  # type: ignore[arg-type]
            if val is None:
                raise ExprError("Unary '-' on nil")
            return -float(val)
        if tok == ("OP", "+"):
            self._consume()
            return self._parse_unary(active)
        return self._parse_pow(active)

    @staticmethod
    def _safe_pow(a: Any, b: Any) -> float:
        if a is None or b is None:
            raise ExprError("Arithmetic '^' on nil")
        fa, fb = float(a), float(b)
        if abs(fb) > 1000.0:
            raise ExprError(f"Exponent {fb} out of safe bounds")
        if fa < 0.0 and not fb.is_integer():
            raise ExprError(f"Negative base {fa} with fractional exponent {fb}")
        try:
            res = fa**fb
        except (ValueError, OverflowError, ZeroDivisionError) as exc:
            raise ExprError(f"Power error: {exc}") from exc
        if not math.isfinite(res):
            raise ExprError("Non-finite power result")
        return float(res)

    def _parse_pow(self, active: bool = True) -> Any:
        left = self._parse_primary(active)
        if self._peek() == ("OP", "^"):
            self._consume()
            # Lua '^' is right-associative and allows unary minus on the RHS (e.g. 2^-3, 2^3^2)
            right = self._parse_unary(active)
            if not active:
                return None
            if isinstance(left, _RandomCandidates) or isinstance(right, _RandomCandidates):
                return self._combine_candidates(left, right, self._safe_pow)
            return self._safe_pow(left, right)
        return left if active else None

    def _parse_primary(self, active: bool = True) -> Any:
        tok = self._peek()
        if tok is None:
            raise ExprError("Unexpected end of expression")
        kind, text = tok
        if kind == "STR":
            self._consume()
            return _unescape_str(text) if active else None
        if kind == "NUM":
            self._consume()
            if not active:
                return None
            return int(text) if text.isdigit() else float(text)
        if kind == "OP" and text == "(":
            self._consume()
            val = self._parse_or(active)
            self._consume("OP", ")")
            return val
        if kind == "VAR":
            self._consume()
            return self._resolve_var_chain(text, active)
        if kind == "IDENT":
            self._consume()
            if text == "true":
                return True if active else None
            if text == "false":
                return False if active else None
            if text == "nil":
                return None
            if text == "pi":
                return math.pi if active else None
            if text == "math" and self._peek() == ("OP", "."):
                self._consume("OP", ".")
                attr = self._consume("IDENT")[1]
                if attr == "pi":
                    return math.pi if active else None
                if self._peek() == ("OP", "("):
                    return self._parse_call(attr, active)
                if not active:
                    return None
                raise ExprError(f"Unknown identifier 'math.{attr}'")
            if self._peek() == ("OP", "("):
                return self._parse_call(text, active)
            if not active:
                return None
            raise ExprError(f"Unknown identifier {text!r}")
        raise ExprError(f"Unexpected token {text!r}")

    def _resolve_var_chain(self, root_name: str, active: bool = True) -> Any:
        val: Any = None
        if active:
            if root_name == "$components":
                val = self.components
            else:
                val = self.vars.get(root_name)
                if val is None and root_name.startswith("$"):
                    val = self.vars.get(root_name[1:])
        while True:
            tok = self._peek()
            if tok == ("OP", "."):
                self._consume()
                attr_tok = self._consume()
                if attr_tok[0] not in ("IDENT", "VAR"):
                    raise ExprError(f"Expected attribute name after '.', got {attr_tok[1]!r}")
                if active:
                    val = val.get(attr_tok[1]) if isinstance(val, dict) else None
            elif tok == ("OP", "["):
                self._consume()
                idx = self._parse_or(active)
                self._consume("OP", "]")
                if active:
                    if isinstance(val, dict):
                        val = val.get(idx)
                    elif isinstance(val, list) and isinstance(idx, (int, float)):
                        i1 = int(idx) - 1  # Lua 1-based indexing
                        val = val[i1] if 0 <= i1 < len(val) else None
                    else:
                        val = None
            else:
                break
        if active and isinstance(val, str):
            stripped = val.strip()
            if stripped.startswith("$="):
                if stripped in self._eval_stack or len(self._eval_stack) >= 8:
                    return None
                val = _ExprParser(
                    _strip_expr_prefix(stripped),
                    self.vars,
                    self.components,
                    expand_random=self.expand_random,
                    eval_stack=self._eval_stack | {stripped},
                ).parse()
        return val if active else None

    def _parse_call(self, func_name: str, active: bool = True) -> Any:
        self._consume("OP", "(")
        args: list[Any] = []
        if self._peek() != ("OP", ")"):
            while True:
                args.append(self._parse_or(active))
                if self._peek() == ("OP", ","):
                    self._consume()
                    continue
                break
        self._consume("OP", ")")
        if not active:
            return None

        if func_name == "random":
            if not self.expand_random:
                if len(args) == 0:
                    return 0
                if len(args) == 1:
                    return 0
                if len(args) == 2:
                    return int(float(args[0]))
                raise ExprError(f"random() expects 0..2 args, got {len(args)}")
            if len(args) == 0:
                return _RandomCandidates((0, 1))
            if len(args) == 1:
                hi = int(float(args[0]))
                if hi < 0 or hi > 64:
                    raise ExprError(f"random({hi}) out of safe expansion bounds")
                # Expand 0..hi so both round(random(n)) (0..n) and random(n) (1..n) are covered
                return _RandomCandidates(tuple(range(0, hi + 1)))
            if len(args) == 2:
                lo = int(float(args[0]))
                hi = int(float(args[1]))
                if hi < lo or (hi - lo) > 64:
                    raise ExprError(f"random({lo}, {hi}) out of safe expansion bounds")
                return _RandomCandidates(tuple(range(lo, hi + 1)))
            raise ExprError(f"random() expects 0..2 args, got {len(args)}")

        unary_math_fns = {
            "round": _lua_round,
            "floor": lambda x: int(math.floor(float(x))),
            "ceil": lambda x: int(math.ceil(float(x))),
            "abs": lambda x: abs(float(x)),
            "sign": lambda x: (1 if float(x) > 0 else (-1 if float(x) < 0 else 0)),
            "tostring": _lua_to_str,
            "tonumber": lambda x: float(x) if x is not None else None,
            "sin": lambda x: math.sin(float(x)),
            "cos": lambda x: math.cos(float(x)),
            "tan": lambda x: math.tan(float(x)),
            "asin": lambda x: math.asin(max(-1.0, min(1.0, float(x)))),
            "acos": lambda x: math.acos(max(-1.0, min(1.0, float(x)))),
            "atan": lambda x: math.atan(float(x)),
            "sqrt": lambda x: math.sqrt(float(x)),
            "exp": lambda x: math.exp(float(x)),
            "rad": lambda x: math.radians(float(x)),
            "radians": lambda x: math.radians(float(x)),
            "deg": lambda x: math.degrees(float(x)),
            "degrees": lambda x: math.degrees(float(x)),
            "square": lambda x: float(x) * float(x),
        }
        if func_name in unary_math_fns:
            if len(args) != 1:
                raise ExprError(f"{func_name}() expects 1 arg")
            fn = unary_math_fns[func_name]
            a0 = args[0]

            def _call_safe(v: Any) -> Any:
                try:
                    return fn(v)
                except (ValueError, OverflowError, TypeError) as exc:
                    raise ExprError(f"{func_name}() error: {exc}") from exc

            if isinstance(a0, _RandomCandidates):
                vals: list[Any] = []
                seen_u: set[tuple[type, Any]] = set()
                for v in a0.values:
                    rv = _call_safe(v)
                    key = (type(rv), rv)
                    if key not in seen_u:
                        seen_u.add(key)
                        vals.append(rv)
                return _RandomCandidates(tuple(vals))  # type: ignore[arg-type]
            return _call_safe(a0)

        if func_name == "log" and len(args) in (1, 2):
            try:
                fx = float(args[0])
                if fx <= 0.0:
                    raise ExprError("log() domain error")
                if len(args) == 2:
                    return math.log(fx, float(args[1]))
                return math.log(fx)
            except (ValueError, OverflowError, ZeroDivisionError) as exc:
                raise ExprError(f"log() error: {exc}") from exc

        if func_name == "atan2" and len(args) == 2:
            return math.atan2(float(args[0]), float(args[1]))

        if func_name == "pow" and len(args) == 2:
            return self._safe_pow(args[0], args[1])

        if func_name in ("min", "max") and args:
            fn = min if func_name == "min" else max
            if any(isinstance(a, _RandomCandidates) for a in args):
                raise ExprError(f"{func_name}() on random candidates not supported")
            return fn(float(a) for a in args)

        if func_name == "clamp" and len(args) == 3:
            v, lo, hi = float(args[0]), float(args[1]), float(args[2])
            return max(lo, min(hi, v))

        if func_name == "case" and len(args) >= 2:
            sel = args[0]
            choices = args[1:]
            if isinstance(sel, bool):
                idx = 0 if sel else 1
            else:
                idx = int(math.floor(float(sel))) - 1
            return choices[idx] if 0 <= idx < len(choices) else choices[-1]

        raise ExprError(f"Unsupported function {func_name!r}")

    MAX_TOTAL_CANDIDATES = 256

    @staticmethod
    def _combine_candidates(left: Any, right: Any, fn) -> _RandomCandidates:
        lvals = left.values if isinstance(left, _RandomCandidates) else (left,)
        rvals = right.values if isinstance(right, _RandomCandidates) else (right,)
        out: list[Any] = []
        seen: set[tuple[type, Any]] = set()
        limit = _ExprParser.MAX_TOTAL_CANDIDATES
        for a in lvals:
            for b in rvals:
                v = fn(a, b)
                key = (type(v), v)
                if key not in seen:
                    if len(out) >= limit:
                        raise ExprError(f"random() candidate count exceeds limit ({limit})")
                    seen.add(key)
                    out.append(v)
        return _RandomCandidates(tuple(out))  # type: ignore[arg-type]


def _strip_expr_prefix(expr_str: str) -> str:
    s = expr_str.strip()
    if s.startswith("$="):
        return s[2:].strip()
    return s


def _format_jbeam_affix(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    _depth: int,
) -> str:
    """Format a ``$prefix`` or ``$suffix`` variable value to a Lua-compatible string."""
    if val is None or val is False:
        return ""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return _lua_to_str(val)
    if isinstance(val, str):
        if val.startswith("$") and _depth < 8:
            ev = resolve_jbeam_string(val, vars_dict, components_dict, _depth=_depth + 1)
            return ev or ""
        return val
    return ""


def resolve_jbeam_string(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    *,
    _depth: int = 0,
) -> str | None:
    """Resolve a BeamNG jbeam string placeholder (``$.``, ``$=``, or ``$var``).

    Semantics verified against ``lua/common/jbeam/variables.lua`` (``resolveJbeamVarString``,
    lines 70-85):
      - ``$.name`` expands to ``(vars['$prefix'] or '') .. name .. (vars['$suffix'] or '')``
        for the current slot instance's variable scope, giving repeated template parts
        (blocks, logs, axles, containers) distinct node IDs, groups, and breakGroups.
      - ``$=expr`` evaluates a jbeam expression and converts strings/numbers via Lua rules.
      - ``$var`` (excluding merge prefixes ``$+``, ``$<``, ``$>``, ``$*``) looks up ``vars[val]``.
    """
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    if s.startswith("$."):
        prefix = _format_jbeam_affix(vars_dict.get("$prefix"), vars_dict, components_dict, _depth)
        suffix = _format_jbeam_affix(vars_dict.get("$suffix"), vars_dict, components_dict, _depth)
        out = f"{prefix}{s[2:]}{suffix}".strip()
        return out or None
    if s.startswith("$="):
        try:
            res = _ExprParser(s[2:].strip(), vars_dict, components_dict, expand_random=False).parse()
        except (ExprError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            return None
        if isinstance(res, str) and res.strip():
            return res.strip()
        if isinstance(res, (int, float)) and not isinstance(res, bool):
            try:
                if math.isfinite(float(res)):
                    return _lua_to_str(res)
            except OverflowError:
                return None
        return None
    if s.startswith("$") and len(s) >= 2 and s[1] not in ("+", "<", ">", "*") and _depth < 8:
        if s in vars_dict:
            v = vars_dict[s]
            if isinstance(v, str):
                return resolve_jbeam_string(v, vars_dict, components_dict, _depth=_depth + 1)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return _lua_to_str(v)
            return None
    return s


def eval_mesh_expr(
    expr_str: str,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    known_meshes: set[str],
) -> tuple[list[str], bool, list[str]]:
    """Safely evaluate a BeamNG mesh-name expression.

    Returns ``(candidates, is_multi_candidate, warnings)``:
      - Normal deterministic result: ``([mesh_name], False, [])`` (or ``([], False, [])`` if nil/empty)
      - ``random(...)`` expansion: ``([cand1, cand2, ...], True, [])`` filtered to ``known_meshes``
      - Fallback on evaluation failure: extracts all string literals in ``known_meshes``,
        sets ``is_multi_candidate=True``, and includes a warning with the expression text.
    """
    stripped = expr_str.strip()
    if stripped.startswith("$."):
        resolved = resolve_jbeam_string(stripped, vars_dict, components_dict)
        return ([resolved], False, []) if resolved else ([], False, [])
    if stripped.startswith("$") and not stripped.startswith("$="):
        resolved = resolve_jbeam_string(stripped, vars_dict, components_dict)
        if resolved and not resolved.startswith("$"):
            return [resolved], False, []
    body = _strip_expr_prefix(expr_str)
    try:
        val = _ExprParser(body, vars_dict, components_dict).parse()
    except (ExprError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        lits = [lit for lit in extract_string_literals(expr_str) if lit in known_meshes]
        return lits, True, [f"Could not evaluate mesh expression {expr_str!r} ({exc}); using literal candidates"]

    if isinstance(val, _RandomCandidates):
        cands: list[str] = []
        seen: set[str] = set()
        for item in val.values:
            if isinstance(item, str) and item and item in known_meshes and item not in seen:
                seen.add(item)
                cands.append(item)
        if not cands:
            # If known_meshes is empty (e.g. unit test without mesh index) keep all string values
            if not known_meshes:
                for item in val.values:
                    if isinstance(item, str) and item and item not in seen:
                        seen.add(item)
                        cands.append(item)
        if not cands:
            return [], True, [f"Mesh expression {expr_str!r} produced no matching mesh candidates"]
        return cands, True, []

    if val is None or val is False or val == "":
        return [], False, []
    if isinstance(val, str):
        return [val], False, []
    lits = [lit for lit in extract_string_literals(expr_str) if lit in known_meshes]
    return lits, True, [f"Mesh expression {expr_str!r} evaluated to non-string {val!r}"]


def _to_finite_float(val: Any) -> tuple[float | None, str | None]:
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return None, f"Invalid numeric value {val!r}: overflowed float range"
    if not math.isfinite(f):
        return None, f"Invalid numeric value {val!r}: not finite"
    return f, None


def eval_modifier_expr(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
) -> tuple[float | None, str | None]:
    """Safely evaluate a numeric modifier value (or $= expression). Returns (float_or_None, warning)."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return _to_finite_float(val)
    if not isinstance(val, str):
        return None, None
    s = val.strip()
    if not s:
        return None, None
    if s.startswith("$="):
        body = s[2:].strip()
        try:
            res = _ExprParser(body, vars_dict, components_dict, expand_random=False).parse()
            if isinstance(res, _RandomCandidates):
                res = res.values[0] if res.values else None
            if isinstance(res, (int, float)) and not isinstance(res, bool):
                f, w = _to_finite_float(res)
                if f is not None:
                    return f, None
                return None, f"Modifier expression {val!r} overflowed or was non-finite"
            return None, f"Modifier expression {val!r} evaluated to non-number {res!r}"
        except (ExprError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError) as exc:
            return None, f"Could not evaluate modifier expression {val!r}: {exc}"
    if s.startswith("$"):
        v = vars_dict.get(s)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return _to_finite_float(v)
        if isinstance(v, str) and v.strip().startswith("$="):
            return eval_modifier_expr(v, vars_dict, components_dict)
        return None, f"Unresolved modifier variable {val!r}"
    try:
        f = float(s)
    except (ValueError, OverflowError):
        return None, f"Non-numeric modifier value {val!r}"
    if not math.isfinite(f):
        return None, f"Non-finite modifier value {val!r}"
    return f, None


def eval_string_expr(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    *,
    _depth: int = 0,
) -> str | None:
    """Safely evaluate a string expression ($=..., $.name, or $var) to a single non-empty string."""
    return resolve_jbeam_string(val, vars_dict, components_dict, _depth=_depth)


def eval_bool_expr(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
    *,
    _depth: int = 0,
) -> bool:
    """Safely evaluate a BeamNG boolean modifier (e.g. row ``disable``) strictly matching ``== true``."""
    if val is True:
        return True
    if val is False or val is None:
        return False
    if not isinstance(val, str):
        return False
    s = val.strip()
    if not s:
        return False
    if s.startswith("$="):
        try:
            res = _ExprParser(s[2:].strip(), vars_dict, components_dict, expand_random=False).parse()
        except (ExprError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            return False
        return res is True
    if s.startswith("$") and _depth < 8 and s in vars_dict:
        return eval_bool_expr(vars_dict[s], vars_dict, components_dict, _depth=_depth + 1)
    return False


def eval_slot_var_expr(
    val: Any,
    vars_dict: dict[str, Any],
    components_dict: dict[str, Any],
) -> Any:
    """Pre-evaluate a slot-scoped variable entry (``$=``, ``$.``, or ``$var``) against parent scope.

    Returns the evaluated scalar (int/float/bool/str) on success, or the original ``val``
    unchanged if it is not a resolvable expression or references a variable not yet defined.
    """
    if not isinstance(val, str):
        return val
    s = val.strip()
    if s.startswith("$."):
        resolved = resolve_jbeam_string(s, vars_dict, components_dict)
        return resolved if resolved is not None else ""
    if s.startswith("$="):
        try:
            res = _ExprParser(s[2:].strip(), vars_dict, components_dict, expand_random=False).parse()
        except (ExprError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError):
            return val
        if res is None or isinstance(res, _RandomCandidates):
            return val
        if isinstance(res, float) and res.is_integer():
            return int(res)
        return res
    if s.startswith("$") and len(s) >= 2 and s[1] not in ("+", "<", ">", "*"):
        if s in vars_dict:
            return vars_dict[s]
    return val
