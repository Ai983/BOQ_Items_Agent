from boq_items_agent import plan_geometry


def test_shoelace_area_square():
    square = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert plan_geometry.shoelace_area(square) == 4.0


def test_polygon_perimeter_square():
    square = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert plan_geometry.polygon_perimeter(square) == 8.0


def test_point_in_polygon():
    square = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    assert plan_geometry.point_in_polygon((1.0, 1.0), square) is True
    assert plan_geometry.point_in_polygon((3.0, 3.0), square) is False
