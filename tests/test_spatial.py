# test_spatial.py
# tests relating to chapter 9

import jsmfsb
import jax
import jax.numpy as jnp
import jsmfsb.models
import pytest


def test_step_gillespie_1d():
    n = 20
    x0 = jnp.zeros((2, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(n / 2)].set(lv.m)
    step_lv_1d = lv.step_gillespie_1d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_1d(k0, x0, 0, 1)
    assert x1.shape == (2, n)


def test_sim_time_series_1d():
    n = 8
    tt = 6
    x0 = jnp.zeros((2, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(n / 2)].set(lv.m)
    step_lv_1d = lv.step_gillespie_1d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    out = jsmfsb.sim_time_series_1d(k0, x0, 0, tt, 1, step_lv_1d)
    assert out.shape == (2, n, tt + 1)


def test_step_gillespie_2d():
    m = 16
    n = 20
    x0 = jnp.zeros((2, m, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(m / 2), int(n / 2)].set(lv.m)
    step_lv_2d = lv.step_gillespie_2d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_2d(k0, x0, 0, 1)
    assert x1.shape == (2, m, n)


def test_sim_time_series_2d():
    m = 16
    n = 20
    x0 = jnp.zeros((2, m, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(m / 2), int(n / 2)].set(lv.m)
    step_lv_2d = lv.step_gillespie_2d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    out = jsmfsb.sim_time_series_2d(k0, x0, 0, 5, 1, step_lv_2d)
    assert out.shape == (2, m, n, 6)


def test_step_cle_1d():
    n = 20
    x0 = jnp.zeros((2, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(n / 2)].set(lv.m)
    step_lv_1d = lv.step_cle_1d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_1d(k0, x0, 0, 1)
    assert x1.shape == (2, n)


def test_step_cle_2d():
    m = 16
    n = 20
    x0 = jnp.zeros((2, m, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(m / 2), int(n / 2)].set(lv.m)
    step_lv_2d = lv.step_cle_2d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_2d(k0, x0, 0, 1)
    assert x1.shape == (2, m, n)


def test_step_euler_1d():
    n = 20
    x0 = jnp.zeros((2, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(n / 2)].set(lv.m)
    step_lv_1d = lv.step_euler_1d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_1d(k0, x0, 0, 1)
    assert x1.shape == (2, n)


def test_step_euler_2d():
    m = 16
    n = 20
    x0 = jnp.zeros((2, m, n))
    lv = jsmfsb.models.lv()
    x0 = x0.at[:, int(m / 2), int(n / 2)].set(lv.m)
    step_lv_2d = lv.step_euler_2d(jnp.array([0.6, 0.6]))
    k0 = jax.random.key(42)
    x1 = step_lv_2d(k0, x0, 0, 1)
    assert x1.shape == (2, m, n)


# regression tests

clock = jsmfsb.Spn(["c"], ["tick"], [[0]], [[1]], lambda x, t: jnp.array([1.0]), [0])
death = jsmfsb.Spn(["X"], ["d"], [[1]], [[0]], lambda x, t: 0.5 * x, [100])
d0 = jnp.array([0.0])


@pytest.mark.parametrize("dt", [0.25, 0.1, 0.01])
def test_euler_1d_step_count(dt):
    x1 = clock.step_euler_1d(d0, dt)(jax.random.key(0), jnp.zeros((1, 5)), 0.0, 1.0)
    assert jnp.allclose(x1, 1.0, rtol=1e-4)


@pytest.mark.parametrize("dt", [0.25, 0.1, 0.01])
def test_euler_2d_step_count(dt):
    x1 = clock.step_euler_2d(d0, dt)(jax.random.key(0), jnp.zeros((1, 3, 4)), 0.0, 1.0)
    assert jnp.allclose(x1, 1.0, rtol=1e-4)


def test_spatial_traced_deltat():
    step = clock.step_euler_1d(d0, 0.1)
    x1 = jax.jit(step)(jax.random.key(0), jnp.zeros((1, 3)), 0.0, 0.5)
    assert jnp.allclose(x1, 0.5, rtol=1e-4)


def test_sim_time_series_1d_starts_at_x0():
    x0 = jnp.zeros((1, 4))
    out = jsmfsb.sim_time_series_1d(
        jax.random.key(0), x0, 0, 2, 0.5, clock.step_euler_1d(d0)
    )
    assert out.shape == (1, 4, 5)
    assert jnp.allclose(out[0, 0, :], jnp.arange(5) * 0.5, atol=1e-3)


def test_sim_time_series_2d_starts_at_x0():
    x0 = jnp.zeros((1, 2, 3))
    out = jsmfsb.sim_time_series_2d(
        jax.random.key(0), x0, 0, 2, 0.5, clock.step_euler_2d(d0)
    )
    assert out.shape == (1, 2, 3, 5)
    assert jnp.allclose(out[0, 1, 2, :], jnp.arange(5) * 0.5, atol=1e-3)


def _death_var(step, x0):
    keys = jax.random.split(jax.random.key(1), 4000)
    return jax.vmap(lambda k: step(k, x0, 0.0, 1.0))(keys).var(axis=0)


def test_cle_1d_reaction_noise():
    # without diffusion every voxel is an independent death process;
    # var at t=1 from x0 is about x0 e^-0.5 (1 - e^-0.5)
    x0 = jnp.full((1, 6), 100.0).at[0, 0].set(400.0)
    v = _death_var(death.step_cle_1d(d0), x0)[0]
    assert abs(v[0] - 95.5) < 12
    assert jnp.all(jnp.abs(v[1:] - 23.9) < 3)


def test_cle_2d_reaction_noise():
    x0 = jnp.full((1, 2, 3), 100.0).at[0, 0, 0].set(400.0)
    v = _death_var(death.step_cle_2d(d0), x0)[0]
    assert abs(v[0, 0] - 95.5) < 12
    assert jnp.all(jnp.abs(v.flatten()[1:] - 23.9) < 3)


def test_cle_1d_more_reactions_than_voxels():
    lv = jsmfsb.models.lv()
    x0 = jnp.tile(lv.m[:, None], (1, 2))
    x1 = lv.step_cle_1d(jnp.array([0.6, 0.6]))(jax.random.key(0), x0, 0.0, 1.0)
    assert x1.shape == (2, 2)


# eof
