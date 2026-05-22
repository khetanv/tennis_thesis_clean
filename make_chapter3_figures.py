import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

plt.style.use("seaborn-v0_8-whitegrid")


def add_box(ax, xy, width, height, text, fc="#EAF2FF", ec="#4C78A8", fontsize=11):
    x, y = xy
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.8, edgecolor=ec, facecolor=fc
    )
    ax.add_patch(box)
    ax.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        weight="bold"
    )
    return box


def arrow_between(ax, x1, y1, x2, y2, color="#555555"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->",
        mutation_scale=18,
        linewidth=2,
        color=color
    )
    ax.add_patch(arr)


def make_figure_3_1():
    fig, ax = plt.subplots(figsize=(16, 4.8))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 3)
    ax.axis("off")

    y = 1.1
    w = 1.9
    h = 0.8
    gap = 0.25

    labels = [
        "Raw data files",
        "Cleaning\n(01)",
        "Feature\nengineering\n(02)",
        "Model\ntraining\n(03)",
        "Walk-forward\nevaluation\n(04)",
        "Diagnostics &\nsignal map\n(05)",
        "Robustness\nchecks\n(06–09)"
    ]

    colors = [
        "#F6F6F6",
        "#E8F1FF",
        "#E6F7F1",
        "#FFF3D9",
        "#FDEBEC",
        "#F3E8FF",
        "#EAF7E5"
    ]

    edge_colors = [
        "#888888",
        "#4C78A8",
        "#2A9D8F",
        "#E9A000",
        "#D65F5F",
        "#8E63CE",
        "#5C9E31"
    ]

    x_positions = []
    x = 0.3
    for _ in labels:
        x_positions.append(x)
        x += w + gap

    for i, label in enumerate(labels):
        add_box(ax, (x_positions[i], y), w, h, label, fc=colors[i], ec=edge_colors[i], fontsize=10.5)

    for i in range(len(labels) - 1):
        arrow_between(ax, x_positions[i] + w, y + h / 2, x_positions[i + 1], y + h / 2)

    ax.text(
        7.75, 2.55,
        "Figure 3.1 — High-level overview of the methodology pipeline",
        ha="center", va="center", fontsize=16, weight="bold"
    )

    ax.text(
        7.75, 0.35,
        "Each box corresponds to one numbered Python script in the project repository.",
        ha="center", va="center", fontsize=11
    )

    plt.tight_layout()
    plt.savefig("figure_3_1_pipeline_overview.png", dpi=300, bbox_inches="tight")
    plt.close()


def make_figure_3_3():
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]
    test_years = [2018, 2019, 2021, 2022, 2023, 2024]

    fig, ax = plt.subplots(figsize=(14, 6))

    # Grey out 2020
    covid_idx = years.index(2020)
    ax.add_patch(Rectangle((covid_idx - 0.5, -0.7), 1.0, len(test_years) + 0.6,
                           facecolor="#D9D9D9", alpha=0.7, edgecolor="none"))
    ax.text(covid_idx, len(test_years) - 0.2, "2020\nexcluded\n(COVID)",
            ha="center", va="center", fontsize=10, color="#444444", weight="bold")

    bar_color = "#4C78A8"
    test_color = "#F28E2B"

    for row, test_year in enumerate(test_years):
        y = len(test_years) - 1 - row

        # training years = all years before test year, excluding 2020
        training_years = [yr for yr in years if yr < test_year and yr != 2020]
        for yr in training_years:
            x = years.index(yr)
            ax.add_patch(Rectangle((x - 0.45, y - 0.3), 0.9, 0.6,
                                   facecolor=bar_color, edgecolor="white"))

        # test year
        x_test = years.index(test_year)
        ax.add_patch(Rectangle((x_test - 0.45, y - 0.3), 0.9, 0.6,
                               facecolor=test_color, edgecolor="white"))

        ax.text(-1.15, y, f"Test {test_year}", ha="right", va="center",
                fontsize=11, weight="bold")

    ax.set_xlim(-1.5, len(years) - 0.5)
    ax.set_ylim(-0.7, len(test_years) - 0.3)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels(years, fontsize=11)
    ax.set_yticks([])
    ax.set_title("Figure 3.3 — Walk-forward validation protocol", fontsize=16, weight="bold", pad=18)

    # Legend
    train_patch = Rectangle((0, 0), 1, 1, facecolor=bar_color, edgecolor="white")
    test_patch = Rectangle((0, 0), 1, 1, facecolor=test_color, edgecolor="white")
    covid_patch = Rectangle((0, 0), 1, 1, facecolor="#D9D9D9", edgecolor="white")

    ax.legend(
        [train_patch, test_patch, covid_patch],
        ["Training years", "Test year", "Excluded year (COVID)"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=3,
        frameon=False,
        fontsize=11
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.grid(axis="x", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure_3_3_walk_forward_protocol.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    make_figure_3_1()
    make_figure_3_3()
    print("Saved:")
    print(" - figure_3_1_pipeline_overview.png")
    print(" - figure_3_3_walk_forward_protocol.png")
