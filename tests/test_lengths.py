from lengths import summarize


def test_summarize_reports_the_share_over_each_limit():
    summary = summarize([100, 600, 1500, 3000, 5000])
    assert summary["n"] == 5
    assert summary["median"] == 1500
    assert summary["over_510"] == 0.8
    assert summary["over_4094"] == 0.2
