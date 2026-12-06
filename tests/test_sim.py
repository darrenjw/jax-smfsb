# test_sim.py

import jax
import jax.numpy as jnp
import jsmfsb


def test_simts():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    out = jsmfsb.sim_time_series(k0, lv.m, 0, 10, 0.1, step)
    assert out.shape == (101, 2)
    assert (out[0, :] == lv.m).all()


def test_simts2():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    out = jsmfsb.sim_time_series(k0, lv.m, 0, 5, 1, step)
    assert out.shape == (6, 2)
    assert (out[0, :] == lv.m).all()
    assert out[4, 1] >= 0


def test_simtimes():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    out = jsmfsb.sim_times(k0, lv.m, 0, jnp.array([0.0, 2, 5, 10]), step)
    assert out.shape == (4, 2)
    assert (out[0, :] == lv.m).all()
    assert out[3, 1] >= 0


def test_simsample():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    out = jsmfsb.sim_sample(k0, 20, lv.m, 0, 10, step)
    assert out.shape == (20, 2)


def test_simsamples():
    lv = jsmfsb.models.lv()
    step = lv.step_gillespie()
    k0 = jax.random.key(42)
    out = jsmfsb.sim_sample(k0, 20, lv.m, 0, 10, step)
    out_b = jsmfsb.sim_sample(k0, 20, lv.m, 0, 10, step, batch_size=5)
    assert jnp.all(out == out_b)


# regression tests

clock = jsmfsb.Spn(["c"], ["tick"], [[0]], [[1]], lambda x, t: jnp.array([1.0]), [0])


def test_simts_grid():
    out = jsmfsb.sim_time_series(
        jax.random.key(0), clock.m, 0, 100, 0.1, clock.step_euler()
    )
    assert out.shape == (1001, 1)
    assert jnp.allclose(out[:, 0], jnp.arange(1001) * 0.1, rtol=1e-4, atol=1e-4)


def test_simts_partial_step():
    out = jsmfsb.sim_time_series(
        jax.random.key(0), clock.m, 0, 1.05, 0.1, clock.step_euler()
    )
    assert out.shape == (11, 1)


def test_simtimes_values():
    times = jnp.array([0.5, 1, 2, 5])
    out = jsmfsb.sim_times(jax.random.key(0), clock.m, 0, times, clock.step_euler())
    assert jnp.allclose(out[:, 0], times, atol=1e-3)


# eof
