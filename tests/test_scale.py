from boq_items_agent import scale
from boq_items_agent.models import TextAnnotation


def test_parse_dimension_text_feet_inches():
    assert scale.parse_dimension_text("12'-6\"") == 12.5
    assert scale.parse_dimension_text("10 ft") == 10.0


def test_parse_scale_note():
    assert scale.parse_scale_note("Scale 1:100") == (1.0, 100.0)


def test_scale_override():
    result = scale.calibrate_scale(None, [], scale_override=24.0)
    assert result.px_per_ft == 24.0
    assert result.confidence == 1.0

