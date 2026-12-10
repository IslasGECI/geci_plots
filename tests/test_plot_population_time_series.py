from geci_plots.helpers import read_json
from geci_plots.plot_population_time_series import plot_population_time_series
import matplotlib as plt
import pandas as pd


def test_plot_population_time_series():

    data_path = "tests/data/posterior_summary_for_tests.json"
    data_dictionary = read_json(data_path)
    data = pd.DataFrame(data_dictionary["time_series"])
    obtained = plot_population_time_series(data)
    assert isinstance(obtained, plt.axes._axes.Axes)

    expected_ylabel = "Number of individuals"
    assert obtained.get_ylabel() == expected_ylabel
    assert obtained.get_xticklabels()[0].get_text() == "Jan 2021"
    assert obtained.get_xticklabels()[-1].get_text() == "Dec 2022"

    expected_fontsize = 15
    assert obtained.get_xticklabels()[0].get_fontsize() == expected_fontsize
    assert obtained.get_yticklabels()[0].get_fontsize() == expected_fontsize
    expected_ylabel_fontsize = 20
    assert obtained.get_yaxis().get_label().get_fontsize() == expected_ylabel_fontsize

    assert "o" in obtained.get_lines()[0].get_marker()
    assert obtained.get_legend().get_texts()[0].get_text() == "Captures"
    assert "g" == obtained.get_lines()[0].get_color()

    obtained_fill_between = obtained.get_children()[2]
    assert isinstance(obtained_fill_between, plt.collections.FillBetweenPolyCollection)
    assert obtained_fill_between.get_alpha() == 0.5
    assert obtained.get_legend().get_texts()[2].get_text() == "Population size"

    assert obtained.get_legend().get_texts()[1].get_text() == "Births"
    assert "tab:red" == obtained.get_lines()[1].get_color()

    assert obtained.get_yticks()[0] == 0
    assert obtained.get_yticks()[-1] == 250
    obtained = plot_population_time_series(data, "ribbon_and_line")
    assert "darkblue" == obtained.get_lines()[2].get_color()

    obtained = plot_population_time_series(data, "line")
    plt.pyplot.savefig("prueba.png")
    assert obtained.get_legend().get_texts()[2].get_text() == "Population size"
    obtained_children = obtained.get_children()
    assert not any(
        isinstance(child, plt.collections.FillBetweenPolyCollection) for child in obtained_children
    )
