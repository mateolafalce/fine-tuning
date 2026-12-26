import xml.etree.ElementTree as ElementTree

from scripts import plot_results


def test_reads_the_measured_values():
    results = plot_results.read_results(plot_results.RESULTS / "dpo/comparison.md")
    assert len(results) == 14
    assert results["cot", "original"] == {"tokens": 2399, "accuracy": 88.6, "low": 86.8, "high": 90.2}


def test_committed_figures_match_the_results():
    for path, content in plot_results.figures().items():
        ElementTree.fromstring(content)
        assert path.read_text() == content, f"run scripts/plot_results.py: {path.name}"
