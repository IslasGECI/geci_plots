import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
import matplotlib as mpl

from pandas._testing import assert_frame_equal
from geci_plots.geci_plots import (
    annotate_heatmap,
    annotate_pie_chart,
    annotated_bar_plot_by_columns,
    annotated_bar_plot,
    calculate_values_for_age_pie_chart,
    calculate_values_for_sex_pie_chart,
    filter_by_season_and_zone,
    geci_plot,
    generate_monthly_ticks,
    heatmap,
    historic_mean_effort,
    islet_colors,
    islet_markers,
    order_magnitude,
    plot_percentage_bar_by_columns,
    plot_comparative_annual_effort_by_zone,
    plot_points_with_labels,
    prepare_cats_by_zone_and_age,
    prepare_cats_by_zone_and_sex,
    rounded_ticks_array,
    roundup,
    select_date_interval,
    sort_monthly_dataframe,
    ticks_positions_array,
)

random_state = np.random.RandomState(1)


def test_historic_mean_effort():
    test_for_data = {"Season": np.array([1, 1, 1, 1]), "Zone": [2, 2, 2, 2]}
    obtained_mean = historic_mean_effort(test_for_data, "Season")
    expected_mean = 1.0
    assert expected_mean == obtained_mean


def test_filter_by_season_and_zone():
    test_for_data = pd.DataFrame({"Season": np.array([1, 1, 1, 1]), "Zone": [2, 2, 2, 2]})
    obtained_data = filter_by_season_and_zone(test_for_data, 1, 2)
    assert_frame_equal(test_for_data, obtained_data)


def test_ticks_positions_array():
    test_tick = [1, 2, 3]
    expected_tick_position = np.array([1.0, 2.0, 3.05])
    obtained_tick_position = ticks_positions_array(test_tick)
    np.testing.assert_equal(expected_tick_position, obtained_tick_position)


def test_roundup():
    expected_rounded = 20
    multiplier = 10
    number_to_be_rounded = 11
    obtained_rounded = roundup(number_to_be_rounded, multiplier)
    assert expected_rounded == obtained_rounded


def test_order_magnitude():
    test_for_data = np.array([1.0, 30.0, 60.0])
    expected_order_magnitude = np.array(1)
    obtained_order_magnitude = order_magnitude(test_for_data)
    np.testing.assert_equal(expected_order_magnitude, obtained_order_magnitude)


def test_rounded_ticks_array():
    superior_limit = 365
    min_value = 1
    expected_rounded_ticks_array = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    obtained_rounded_ticks_array = rounded_ticks_array(superior_limit, min_value)
    np.testing.assert_equal(expected_rounded_ticks_array, obtained_rounded_ticks_array)


@pytest.mark.mpl_image_compare(tolerance=0, savefig_kwargs={"dpi": 300})
def test_heatmap():
    data_to_plot = random_state.rand(5, 5)
    x_labels = np.linspace(10, 20, 5)
    y_labels = np.linspace(10, 20, 5)
    fig, ax = plt.subplots()
    image, color_bar = heatmap(data_to_plot, x_labels, y_labels, 20, ax)
    annotate_heatmap(image, valfmt="{x:.1f}", size=15)
    return fig


@pytest.mark.mpl_image_compare(tolerance=0, savefig_kwargs={"dpi": 300})
def test_calculate_values_for_age_pie_chart():
    data_ages = pd.read_csv("tests/data/annual_age_data.csv")
    data_ages = data_ages.dropna()
    data_ages = prepare_cats_by_zone_and_age(data_ages)
    season = 2021
    fig, ax = plt.subplots()
    pie_values, pie_labels = calculate_values_for_age_pie_chart(data_ages, season)
    wedges_zones, texts = ax.pie(pie_values.sum(axis=1))
    annotate_pie_chart(ax, wedges_zones, pie_labels)
    return fig


@pytest.mark.mpl_image_compare(tolerance=0, savefig_kwargs={"dpi": 300})
def test_calculate_values_for_sex_pie_chart():
    data_ages = pd.read_csv("tests/data/annual_sex_data.csv")
    data_ages = data_ages.dropna()
    data_ages = prepare_cats_by_zone_and_sex(data_ages)
    season = 2021
    fig, ax = plt.subplots()
    obtained_pie_values, obtained_pie_labels = calculate_values_for_sex_pie_chart(data_ages, season)
    expected_pie_values = np.array([[2, 33, 3], [5, 23, 3], [14, 84, 7], [23, 13, 0], [12, 22, 1]])
    expected_pie_labels = np.array(
        [
            "Zone 1\n F:5.26% M:86.84% NI:7.89%",
            "Zone 2\n F:16.13% M:74.19% NI:9.68%",
            "Zone 3\n F:13.33% M:80.00% NI:6.67%",
            "Zone 4\n F:63.89% M:36.11% NI:0.00%",
            "Zone 5\n F:34.29% M:62.86% NI:2.86%",
        ],
        dtype="<U34",
    )
    np.testing.assert_array_equal(obtained_pie_values, expected_pie_values)
    np.testing.assert_array_equal(obtained_pie_labels, expected_pie_labels)
    wedges_zones, texts = ax.pie(obtained_pie_values.sum(axis=1))
    annotate_pie_chart(ax, wedges_zones, obtained_pie_labels)
    return fig


@pytest.mark.mpl_image_compare(tolerance=0, savefig_kwargs={"dpi": 300})
def test_plot_comparative_annual_effort_by_zone():
    data_captures = pd.read_csv("tests/data/annual_captures_data.csv")
    data_captures = data_captures[data_captures["Season"].isin([2020, 2021])]
    fig, ax = geci_plot()
    plot_comparative_annual_effort_by_zone(ax, data_captures, fontsize=25, bar_label_size=17)
    return fig


def test_sort_monthly_dataframe():
    expected_sorted_dataframe = pd.DataFrame(
        {
            "Date": pd.DatetimeIndex(["1995-05-01", "1995-06-01", "1995-07-01", "1995-12-01"]),
            "value": [3, 2, 4, 5],
        }
    )
    expected_sorted_dataframe = expected_sorted_dataframe.set_index(["Date"])
    dataframe = pd.DataFrame(
        {"Date": ["1995/Jun", "1995/May", "1995/Jul", "1995/Dic"], "value": [2, 3, 4, 5]}
    )
    obtained_sorted_dataframe = sort_monthly_dataframe(dataframe, date_format="GECI")
    pd._testing.assert_frame_equal(expected_sorted_dataframe, obtained_sorted_dataframe)
    dataframe = pd.DataFrame(
        {"Date": ["1995-06", "1995-05", "1995-07", "1995-12"], "value": [2, 3, 4, 5]}
    )
    obtained_sorted_dataframe = sort_monthly_dataframe(dataframe, date_format="ISO-8601")
    pd._testing.assert_frame_equal(expected_sorted_dataframe, obtained_sorted_dataframe)


@pytest.mark.mpl_image_compare(tolerance=0, savefig_kwargs={"dpi": 300})
def test_annotated_bar_plot():
    data_captures = pd.read_csv("tests/data/monthly_data.csv")
    data_captures = sort_monthly_dataframe(data_captures, date_format="ISO-8601")
    data_captures = data_captures.resample("MS").sum()
    data_captures = select_date_interval(data_captures, "2021-01-01")
    x_ticks = generate_monthly_ticks(data_captures)
    expected_ticks_positions = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0])
    expected_ticks_labels = np.array(
        [
            "Jan - 2021",
            "Feb - 2021",
            "Mar - 2021",
            "Apr - 2021",
            "May - 2021",
            "Jun - 2021",
            "Jul - 2021",
        ]
    )
    np.testing.assert_array_equal(x_ticks[0], expected_ticks_positions)
    np.testing.assert_array_equal(x_ticks[1].values, expected_ticks_labels)
    fig, ax = geci_plot()
    annotated_bar_plot(ax, data_captures, x_ticks, column_key="Captures", y_pos=1)
    ax2 = ax.twinx()
    obtained_ax2 = plot_points_with_labels(
        ax2, data_captures, x_ticks, column_key="Effort", y_pos=1500
    )
    obtained_texts_points_with_labels = sum(
        text.get_text().isdigit()
        for text in obtained_ax2.get_children()
        if isinstance(text, mpl.text.Text)
    )
    expected_texts_points_with_labels = 4
    assert obtained_texts_points_with_labels == expected_texts_points_with_labels
    return fig


quadrants_samples = pd.DataFrame(
    {
        "Cuadrante": [1, 2, 3],
        "Waltheria indica": [10, 30, 50],
        "Suelo": [10, 10, 10],
        "Tribulus cistoides": [80, 60, 40],
    }
).set_index("Cuadrante")


def test_annotated_bar_plot_by_columns():
    _, ax = geci_plot()
    xticks = [quadrants_samples.index, quadrants_samples.index]
    obtained_ax = annotated_bar_plot_by_columns(ax, quadrants_samples, xticks, bar_gap=1)
    assert isinstance(obtained_ax, mpl.axes._axes.Axes)
    obtained_number_of_rectangles = sum(
        [isinstance(i, mpl.patches.Rectangle) for i in obtained_ax.get_children()]
    )
    number_of_columns = len(quadrants_samples.columns)
    number_of_rows = len(quadrants_samples)
    expected_number_of_rectangles = 1 + number_of_columns * number_of_rows
    assert obtained_number_of_rectangles == expected_number_of_rectangles

    obtained_xlims = obtained_ax.get_xlim()
    expected_xlims = (0.5, 3.5)
    assert obtained_xlims == expected_xlims

    obtained_ylims = obtained_ax.get_ylim()
    expected_ylims = (0, 200)
    assert obtained_ylims == expected_ylims

    obtained_xticks = obtained_ax.get_xticks()
    expected_number_of_ticks = 4
    assert len(obtained_xticks) == expected_number_of_ticks

    first_xtick_label = obtained_ax.get_xticklabels()[0]
    expected_fontsize = 15
    assert first_xtick_label.get_fontsize() == expected_fontsize

    expected_ticks_rotation = 90.0
    assert first_xtick_label.get_rotation() == expected_ticks_rotation

    obtained_last_xtick_text = first_xtick_label.get_text()
    expected_last_xtick_text = "1"
    assert obtained_last_xtick_text == expected_last_xtick_text

    obtained_first_legend = obtained_ax.get_legend().get_texts()[0]
    assert obtained_first_legend.get_text() == "Waltheria indica"
    assert obtained_first_legend.get_fontsize() == 15


def test_percentage_bar_plot_by_columns():
    _, ax = geci_plot()
    obtained_ax = plot_percentage_bar_by_columns(ax, quadrants_samples)
    assert isinstance(obtained_ax, mpl.axes._axes.Axes)

    obtained_number_of_rectangles = sum(
        [isinstance(i, mpl.patches.Rectangle) for i in obtained_ax.get_children()]
    )
    number_of_columns = len(quadrants_samples.columns)
    number_of_rows = len(quadrants_samples)
    expected_number_of_rectangles = 1 + number_of_columns * number_of_rows
    assert obtained_number_of_rectangles == expected_number_of_rectangles

    obtained_ylims = obtained_ax.get_ylim()
    expected_ylims = (0, 110)
    assert obtained_ylims == expected_ylims

    obtained_first_legend = obtained_ax.get_legend().get_texts()[0]
    assert obtained_first_legend.get_text() == "Waltheria indica"
    assert obtained_first_legend.get_fontsize() == 11

    obtained_last_legend = obtained_ax.get_legend().get_texts()[-1]
    assert obtained_last_legend.get_text() == "Ground"

    first_xtick_label = obtained_ax.get_xticklabels()[0]
    expected_fontsize = 15
    assert first_xtick_label.get_fontsize() == expected_fontsize

    first_ytick_label = obtained_ax.get_yticklabels()[0]
    expected_fontsize = 15
    assert first_ytick_label.get_fontsize() == expected_fontsize

    expected_ticks_rotation = 90.0
    assert first_xtick_label.get_rotation() == expected_ticks_rotation

    obtained_x_label = obtained_ax.get_xlabel()
    assert obtained_x_label == "Quadrant"

    obtained_y_label = obtained_ax.get_ylabel()
    assert obtained_y_label == "Coverage (%)"


def test_geci_plot():
    obtained_fig, obtained_ax = geci_plot()
    assert obtained_fig.get_dpi() == 300
    assert obtained_ax.get_xticklabels()[0].get_fontname() == "STIXGeneral"

    expected_dpi = 310
    expected_font_family = "DejaVu Sans"
    obtained_fig, obtained_ax = geci_plot(font_family=expected_font_family, dpi=expected_dpi)
    assert obtained_fig.get_dpi() == expected_dpi
    assert obtained_ax.get_xticklabels()[0].get_fontname() == expected_font_family


def test_islet_markers():
    expected_islet_markers = {
        "Asuncion": "o",
        "Coronado": "^",
        "Morro Prieto and Zapato": "s",
        "Guadalupe": "X",
        "Natividad": "p",
        "San Benito": "h",
        "San Jeronimo": "D",
        "San Martin": "P",
        "San Roque": "*",
        "Todos Santos": ">",
    }
    assert expected_islet_markers == islet_markers


def test_islet_colors():
    expected_islet_colors = {
        "Asuncion": "black",
        "Coronado": "red",
        "Morro Prieto and Zapato": "peru",
        "Guadalupe": "gold",
        "Natividad": "green",
        "San Benito": "blue",
        "San Jeronimo": "purple",
        "San Martin": "hotpink",
        "San Roque": "lightgreen",
        "Todos Santos": "skyblue",
    }
    assert expected_islet_colors == islet_colors
