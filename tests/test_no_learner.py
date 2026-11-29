"""Continuous learning is not in the open package; asking for it says where to get it."""

import pytest

import vegaml


def test_asking_for_the_learner_says_where_to_get_it():
    assert "Learner" not in vegaml.__all__
    for name in ("Learner", "Escalator"):
        with pytest.raises(AttributeError, match="commercial licence"):
            getattr(vegaml, name)
