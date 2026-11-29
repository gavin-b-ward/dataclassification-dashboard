import pytest

from review.scoring import band_for_score, from_probability


@pytest.mark.parametrize('score,band', [
    (0, 'questionable'), (39, 'questionable'),
    (40, 'unsure'), (50, 'unsure'), (60, 'unsure'),
    (61, 'good'), (100, 'good'),
])
def test_score_boundaries(score, band):
    assert band_for_score(score) == band


@pytest.mark.parametrize('probability,score,band', [
    (0, 0, 'questionable'), (.39, 39, 'questionable'),
    (.3949, 39, 'questionable'), (.395, 40, 'unsure'),
    (.4, 40, 'unsure'), (.6, 60, 'unsure'),
    (.6049, 60, 'unsure'), (.605, 61, 'good'),
    (.61, 61, 'good'), (1, 100, 'good'),
])
def test_rounding_and_routing_agree(probability, score, band):
    result = from_probability(probability)
    assert result.score == score
    assert result.band == band


@pytest.mark.parametrize('value', [-1, 101, 60.5, True, None, '61'])
def test_invalid_integer_scores_are_rejected(value):
    with pytest.raises(ValueError):
        band_for_score(value)


@pytest.mark.parametrize('value', [-.01, 1.01, float('nan'), float('inf'), True, None, '.61'])
def test_invalid_or_missing_probabilities_are_not_given_fake_scores(value):
    with pytest.raises(ValueError):
        from_probability(value)
