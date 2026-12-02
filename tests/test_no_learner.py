"""Continuous learning is not in the open package, and asking for it says so."""

import pytest

import vegaml


def test_asking_for_the_learner_says_it_is_not_here():
    assert "Learner" not in vegaml.__all__
    for name in ("Learner", "Escalator"):
        with pytest.raises(AttributeError, match="not part of the open vegaml package"):
            getattr(vegaml, name)
