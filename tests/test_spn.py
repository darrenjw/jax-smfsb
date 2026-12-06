# test_spn.py

import jsmfsb
import jax
import jax.numpy as jnp
import pytest
from jsmfsb._util import n_steps


def test_spn():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    x1 = step(k0, lv.m, 0, 1)
    assert x1.shape == (2,)
    assert jnp.min(x1) >= 0


def test_pts():
    lv = jsmfsb.models.lv()
    step = lv.step_poisson(0.001)
    k0 = jax.random.key(42)
    x1 = step(k0, lv.m, 0, 1)
    assert x1.shape == (2,)
    assert jnp.min(x1) > 0.0


def test_euler():
    lv = jsmfsb.models.lv()
    step = lv.step_euler(0.001)
    k0 = jax.random.key(42)
    x1 = step(k0, lv.m, 0, 1)
    assert x1.shape == (2,)
    assert jnp.min(x1) > 0.0


def test_cle():
    lv = jsmfsb.models.lv()
    step = lv.step_cle(0.001)
    k0 = jax.random.key(42)
    x1 = step(k0, lv.m, 0, 1)
    assert x1.shape == (2,)
    assert jnp.min(x1) > 0.0


# regression tests

# a clock: one species increasing at unit rate, so the state counts elapsed time
clock = jsmfsb.Spn(["c"], ["tick"], [[0]], [[1]], lambda x, t: jnp.array([1.0]), [0])


def test_str():
    s = str(jsmfsb.models.lv())
    assert "Prey" in s and "Predator" in s


@pytest.mark.parametrize("dt", [0.1, 0.01, 0.25, 0.001, 0.05])
@pytest.mark.parametrize("deltat", [1.0, 2.5, 10.0])
def test_n_steps_exact_multiples(deltat, dt):
    assert int(n_steps(jnp.float32(deltat), jnp.float32(dt))) == round(deltat / dt)


def test_n_steps_rounds_up_otherwise():
    assert int(n_steps(0.15, 0.1)) == 2
    assert int(n_steps(0.12, 0.1)) == 2
    assert int(n_steps(0.0, 0.1)) == 0


@pytest.mark.parametrize("dt", [0.1, 0.01, 0.25, 0.001])
def test_euler_step_count(dt):
    x1 = clock.step_euler(dt)(jax.random.key(0), clock.m, 0.0, 1.0)
    assert jnp.allclose(x1, 1.0, rtol=1e-4)


def test_fixed_step_zero_deltat():
    k0 = jax.random.key(0)
    lv = jsmfsb.models.lv()
    for step in [lv.step_euler(), lv.step_cle(), lv.step_poisson()]:
        assert jnp.all(step(k0, lv.m, 0.0, 0.0) == lv.m)


def test_fixed_step_time_argument():
    # hazard equal to time, so x(1) = 1/2 under Euler with a small step
    tclock = jsmfsb.Spn(["c"], ["tick"], [[0]], [[1]], lambda x, t: jnp.array([t]), [0])
    x1 = tclock.step_euler(0.001)(jax.random.key(0), tclock.m, 0.0, 1.0)
    assert jnp.allclose(x1, 0.5, atol=1e-3)


def test_cle_variance():
    # pure death from 100 at rate 0.5 to t=1: var is about 100 e^-0.5 (1 - e^-0.5)
    dm = jsmfsb.Spn(["X"], ["d"], [[1]], [[0]], lambda x, t: 0.5 * x, [100])
    step = dm.step_cle()
    out = jax.vmap(lambda k: step(k, dm.m, 0.0, 1.0))(
        jax.random.split(jax.random.key(1), 4000)
    )
    assert abs(out.var() - 23.9) < 3


# eof
