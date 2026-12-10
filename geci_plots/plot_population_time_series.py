from geci_plots import plt
import matplotlib.dates as mdates
import pandas as pd


def plot_population_time_series(data, plot_type="ribbon"):
    _, ax = plt.subplots(figsize=(14.3, 10.4))

    data["Date"] = pd.to_datetime(data["Date"])
    ax.plot(data["Date"], data["Captures"], marker="o", label="Captures", color="g")
    ax.plot(data["Date"], data["Births"], marker="o", label="Births", color="tab:red")

    plot_type_dictionary = {
        "ribbon": plot_population_size_ribbon,
        "ribbon-and-line": plot_population_size_ribbon_and_line,
        "line": plot_population_size_line,
    }
    plot_type_dictionary[plot_type](data, ax)

    fontsize = 15
    plt.ylabel("Number of individuals", fontsize=fontsize + 5)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    loc, labels = plt.xticks()
    plt.xticks(loc[1:-1], labels[1:-1], rotation=90, fontsize=fontsize)
    ticks = [ytick for ytick in plt.yticks()[0] if ytick >= 0]
    plt.yticks(ticks, fontsize=fontsize)
    plt.legend(fontsize="xx-large")

    return ax


def plot_population_size_ribbon(data, ax):
    ax.fill_between(
        data["Date"],
        data["population_size_percentile_50"],
        data["population_size_percentile_97p5"],
        label="Population size",
        alpha=0.5,
    )


def plot_population_size_ribbon_and_line(data, ax):
    plot_population_size_ribbon(data, ax)
    plot_population_size_line(data, ax, line_label=None)


def plot_population_size_line(data, ax, line_label="Population size"):
    ax.plot(data["Date"], data["population_size_percentile_90"], color="darkblue", label=line_label)
