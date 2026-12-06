# _util.py
# private helpers for time-stepping

import math

import jax
import jax.lax as jl
import jax.numpy as jnp
from jax import jit


def n_steps(deltat, dt, rtol=1e-5):
    """Number of fixed steps of size `dt` needed to advance time by `deltat`.

    `deltat/dt` is rounded to the nearest integer when it is within a relative
    tolerance `rtol` of it, so that floating point error cannot add or drop a
    step, and rounded up otherwise. Works with traced values.

    Parameters
    ----------
    deltat : float
        The amount of time to advance.
    dt : float
        The step size.
    rtol : float
        Relative tolerance for treating `deltat/dt` as an integer.

    Returns
    -------
    A JAX int32 scalar.
    """
    r = jnp.asarray(deltat / dt)
    nr = jnp.round(r)
    near = jnp.abs(r - nr) <= rtol * jnp.maximum(r, 1.0)
    return jnp.where(near, nr, jnp.ceil(r)).astype(jnp.int32)


def grid_len(t0, tt, dt, rtol=1e-9):
    """Number of whole steps of size `dt` from `t0` that fit within `tt`.

    Parameters
    ----------
    t0 : float
        Initial time.
    tt : float
        Terminal time.
    dt : float
        Step size.
    rtol : float
        Relative tolerance for treating `(tt-t0)/dt` as an integer.

    Returns
    -------
    A Python int.
    """
    r = float(tt - t0) / float(dt)
    nr = round(r)
    return int(nr if abs(r - nr) <= rtol * max(abs(r), 1.0) else math.floor(r))


def fixed_step(advance, dt):
    """Build a step function from a single fixed-size update.

    Parameters
    ----------
    advance : function
        A function `advance(key, x, t)` returning the state after one step of
        size `dt` from state `x` at time `t`.
    dt : float
        The step size.

    Returns
    -------
    A jitted function `step(key, x0, t0, deltat)` which applies `advance`
    `n_steps(deltat, dt)` times, computing each time as `t0 + i*dt` to avoid
    accumulating rounding error.
    """

    @jit
    def step(key, x0, t0, deltat):
        def body(i, state):
            key, x = state
            key, k1 = jax.random.split(key)
            return key, advance(k1, x, t0 + i * dt)

        return jl.fori_loop(0, n_steps(deltat, dt), body, (key, x0))[1]

    return step


def hazards(h, x, t):
    """Evaluate a hazard function at every voxel of a spatial state.

    Parameters
    ----------
    h : function
        A hazard function `h(x, t)` for a single voxel.
    x : array
        A state array with species on the first axis and space on the rest.
    t : float
        Current time.

    Returns
    -------
    An array of hazards with reactions on the first axis and space on the rest.
    """
    xf = x.reshape(x.shape[0], -1)
    hf = jax.vmap(lambda xi: h(xi, t), in_axes=1, out_axes=1)(xf)
    return hf.reshape((hf.shape[0],) + x.shape[1:])


# eof
