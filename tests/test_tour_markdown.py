"""AppTest: the tour metrics line shows literal dollar amounts, not LaTeX."""

from streamlit.testing.v1 import AppTest


def test_tour_metrics_line_renders_literal_dollars():
    ## Python 3.10 must compile and run the app (matches the live server).
    at = AppTest.from_file("application.py", default_timeout=180)
    at.run()
    assert not at.exception, at.exception

    markdown_values = [el.value for el in at.markdown]
    blob = "\n".join(markdown_values)
    assert "Tour metrics (from the computed route)" in blob

    tour_lines = [v for v in markdown_values if "Tour metrics (from the computed route)" in v]
    assert tour_lines, "expected the tour metrics markdown block"
    tour = tour_lines[0]
    ## Default sliders produce a shorter optimized tour, so the assumed-cost
    ## clause should be present and use escaped dollars (\$), not a $...$ pair.
    assert "at an assumed" in tour
    assert "\\$0.70/mile" in tour
    ## The first amount is also escaped, e.g. \$4.37, so KaTeX will not eat it.
    assert tour.count("\\$") >= 2
    assert "$0.70/mile" not in tour.replace("\\$", "")

    success_values = [el.value for el in at.success]
    success_blob = "\n".join(success_values)
    assert "at an assumed" in success_blob
    assert "\\$0.70/mile" in success_blob
