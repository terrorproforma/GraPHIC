"""Exercise the Noether kernels against the CPU closure with synthetic test inputs."""

import jax
import jax.numpy as jnp
import numpy as np

from ecdi import compact_mach, corrected_frequency, interpolate_knot, relax_alpha, reversed_slope
from cft_revival.pic2d.ecdi_closure import LocalECDIConfig, compute_local_ecdi_alpha_cpu
from cft_revival.pic2d.models import EV_J, XENON_MASS_KG


def check_reference():
    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(31)
    # Synthetic knot extremes exercise both slope signs and every segment.
    knots = (1.0, 0.5, 1.5, 0.5, 1.0)
    requested = np.concatenate(([0, 100, 300, 900], np.geomspace(1e-3, 1e6, 256)))
    b = np.full_like(requested, 0.01)
    zero = np.zeros_like(b)
    electric = requested * np.sqrt(10 * EV_J / XENON_MASS_KG) * b
    worst = 0.0
    for rate in (0.2, 1.0):
        config = LocalECDIConfig(
            enabled=True, mach_correction=knots, relaxation_factor=rate, reference_te_ev=10
        )
        prev = rng.uniform(config.alpha_min, config.alpha_max, size=b.shape)
        diag = {}
        actual = compute_local_ecdi_alpha_cpu(
            np.full_like(b, 1e17), electric, zero, zero, b,
            config=config, alpha_prev=prev, diagnostics=diag,
        )
        np.testing.assert_allclose(diag["mach"], requested, rtol=1e-14)
        np.testing.assert_array_equal(diag["active"], True)
        u = 4 * jax.vmap(compact_mach)(jnp.asarray(diag["mach"]))
        index = jnp.minimum(jnp.floor(u).astype(int), 3)
        np.testing.assert_array_equal(np.unique(index), np.arange(4))
        k = jnp.asarray(knots)
        multiplier = jax.vmap(interpolate_knot)(k[index], k[index + 1], u - index)
        corrected = corrected_frequency(jnp.asarray(diag["nu_base_s"]), multiplier)
        np.testing.assert_array_equal(corrected >= 0.0, True)
        lo, hi = config.alpha_min, config.alpha_max
        target = jnp.clip(multiplier * diag["alpha_base_unclipped"], lo, hi)
        expected = jax.vmap(relax_alpha, in_axes=(0, 0, None, None, None))(
            prev, target, rate, lo, hi
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-16)
        worst = max(worst, float(jnp.max(jnp.abs(expected - actual))))
    np.testing.assert_equal(reversed_slope(0.5, 1.5, 1.0), -0.5)
    print(f"{2 * len(requested)} CPU/JAX comparisons, max absolute difference {worst:.3g}")


if __name__ == "__main__":
    check_reference()
