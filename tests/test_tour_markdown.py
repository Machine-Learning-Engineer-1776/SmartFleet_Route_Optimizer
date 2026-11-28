"""AppTest: dollar amounts are plain except in paired-markdown lines."""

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
    ## clause should be present and use escaped dollars (\$), not a $...$ pair
    ## that Streamlit would render as LaTeX.
    assert "at an assumed" in tour
    assert "\\$0.70/mile" in tour
    ## The first amount is also escaped, e.g. \$4.37, so KaTeX will not eat it.
    assert tour.count("\\$") >= 2
    assert "$0.70/mile" not in tour.replace("\\$", "")

    success_values = [el.value for el in at.success]
    success_blob = "\n".join(success_values)
    assert "at an assumed" in success_blob
    assert "\\$0.70/mile" in success_blob
    assert success_blob.count("\\$") >= 2

    ## st.metric values and the HTML header are not LaTeX, so they must show
    ## a plain $ with no backslash (the live page was printing \$27,000).
    metric_values = [el.value for el in at.metric]
    assert metric_values, "expected metric widgets"
    dollar_metrics = [v for v in metric_values if "$" in v or "\\" in v]
    assert dollar_metrics, "expected at least one metric with a dollar amount"
    for value in dollar_metrics:
        assert "\\" not in value, value
        assert value.startswith("$"), value
    assert any(v == "$27,000" for v in metric_values), metric_values

    html_blocks = [el.value for el in at.markdown if getattr(el, "allow_html", False)]
    html_blob = "\n".join(html_blocks)
    assert "$27K+" in html_blob
    assert "\\$27K+" not in html_blob

    ## st.info has only one dollar amount each; Streamlit 1.38 leaves a lone
    ## $ as a currency symbol, so a backslash would show up on the page.
    info_values = [el.value for el in at.info]
    cost_infos = [v for v in info_values if "Cost Savings:" in v]
    assert len(cost_infos) == 2, info_values
    for value in cost_infos:
        assert "\\" not in value, value
        assert "$" in value and "\\$" not in value
    assert any("$15,000/year" in v for v in cost_infos), cost_infos
    assert any("$12,000/year" in v for v in cost_infos), cost_infos
