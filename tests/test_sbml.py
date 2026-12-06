# test_sbml.py
# tests relating to SBML import

import jax
import jax.numpy as jnp
import pytest
from sbmlsh import mod2sbml

import jsmfsb

dimer_sh = """
@model:3.1.1=Dimer "dimerisation"
 s=item, t=second, v=litre, e=item
@compartments
 Cell=2
@species
 Cell:S=10 s
 Cell:[C]=3
@reactions
@r=Dimerisation
 S + S -> C
 k*exp(0)*S^2 : k=0.5
@r=Dissociation
 C -> S + S
 sqrt(4)*ln(exponentiale)*C
"""


def test_shorthand_to_spn():
    m = jsmfsb.shorthand_to_spn(dimer_sh)
    assert m.p == ["S", "C"]
    assert jnp.allclose(m.m, jnp.array([10.0, 6.0]))  # concentration times volume
    assert jnp.all(m.pre == jnp.array([[2.0, 0], [0, 1]]))
    assert jnp.all(m.post == jnp.array([[0.0, 1], [2, 0]]))
    assert jnp.allclose(m.h(m.m, 0.0), jnp.array([50.0, 12.0]))


def test_sbml_model_simulates():
    m = jsmfsb.shorthand_to_spn(dimer_sh)
    x = m.step_gillespie()(jax.random.key(0), m.m, 0.0, 1.0)
    assert x[0] + 2 * x[1] == m.m[0] + 2 * m.m[1]


def test_missing_file_raises():
    with pytest.raises(OSError):
        jsmfsb.mod_to_spn("no-such-file.mod")


def test_missing_kinetic_law_raises():
    m = mod2sbml.Parser().parse(dimer_sh).getModel()
    m.getReaction(0).unsetKineticLaw()
    with pytest.raises(ValueError, match="Dimerisation"):
        jsmfsb.model_to_spn(m)


# eof
