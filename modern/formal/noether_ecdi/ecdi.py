"""Reference expressions for the optional local ECDI correction.

Run with Noether, outside GraPHIC's dependency-free Lean project.
"""

from noether import Bounded, Equivalent, Rounded, prove


@prove(
    Bounded(lo=0, hi=1, given={"mach": (0, None)}),
    shapes={"mach": ()},
)
def compact_mach(mach):
    return mach / (mach + 300.0)


def weighted_average(left, right, t):
    return (1.0 - t) * left + t * right


@prove(
    Bounded(lo=0.5, hi=1.5, given={"left": (0.5, 1.5), "right": (0.5, 1.5), "t": (0, 1)}),
    Equivalent(to=weighted_average),
    shapes={"left": (), "right": (), "t": ()},
)
def interpolate_knot(left, right, t):
    return left + (right - left) * t


@prove(
    Rounded(Bounded(lo=0, given={"rate": (0, None), "multiplier": (0, None)})),
    shapes={"rate": "n", "multiplier": "n"},
)
def corrected_frequency(rate, multiplier):
    return rate * multiplier


# The configured interval is unconstrained except by the two input bounds.
_ALPHA_RANGE = (lambda lower: lower, lambda upper: upper)


@prove(
    Bounded(
        lo=_ALPHA_RANGE[0],
        hi=_ALPHA_RANGE[1],
        given={"previous": _ALPHA_RANGE, "target": _ALPHA_RANGE, "rate": (0, 1)},
    ),
    shapes={"previous": (), "target": (), "rate": (), "lower": (), "upper": ()},
)
def relax_alpha(previous, target, rate, lower, upper):
    return (1.0 - rate) * previous + rate * target


# Negative control. At left=0.5, right=1.5, t=1 the reversed slope yields -0.5.
@prove(
    Bounded(lo=0.5, hi=1.5, given={"left": (0.5, 1.5), "right": (0.5, 1.5), "t": (0, 1)}),
    shapes={"left": (), "right": (), "t": ()},
    expect_fail=["reversed_slope_bounded"],
)
def reversed_slope(left, right, t):
    return left + (left - right) * t
