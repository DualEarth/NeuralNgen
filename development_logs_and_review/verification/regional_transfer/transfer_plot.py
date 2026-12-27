"""Pass-162 route sensitivity with a typical case and two high-change events."""

import matplotlib.pyplot as plt
import numpy as np
from diagnose import PERIODS, SCRATCH
from matplotlib import dates
from mc import HERE, WORK


def main():
    col = ["#152c42", "#087c80", "#b24b26"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "text.color": col[0],
            "axes.labelcolor": col[0],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9aabba",
            "xtick.color": "#42566a",
            "ytick.color": "#42566a",
        }
    )
    rows = []
    start = PERIODS["validation"].start
    for path in sorted((SCRATCH / "e3").glob("*_reference.npz")):
        g = path.name.split("_")[0]
        with np.load(path) as d, np.load(SCRATCH / f"e3/{g}.npz") as sv, np.load(
            WORK / f"init_e3_{g}_mc5.npz"
        ) as mc:
            assert d["digest"] == sv["digest"] == mc["digest"]
            ref = sv["q"][start:]
            alt = mc["q"][0, start:]
            rows.append(
                (
                    100 * np.abs(ref - alt).sum() / ref.sum(),
                    g,
                    d["time"][start:],
                    d["observed"][start:],
                    ref,
                    alt,
                )
            )
    assert len(rows) == 41
    rows.sort(key=lambda item: item[0])
    fig, axes = plt.subplots(2, 2, figsize=(10.25, 5.8))
    ax = axes[0, 0]
    ax.set_title("A    Hourly discharge differs by basin", loc="left", pad=9)
    vals = np.array([r[0] for r in rows])
    ax.bar(
        np.arange(1, len(rows) + 1),
        vals,
        color=["#567793" if n not in (21, 40, 41) else col[2] for n in range(1, 42)],
        width=0.78,
    )
    ax.set_xlabel("Basin rank by integrated change")
    ax.set_xticks([1, 10, 21, 30, 41])
    ax.set_xlim(0, 42)
    ax.set_ylabel("Integrated change (%)")
    ax.text(
        0.04,
        0.88,
        f"Median {vals[20]:.2f}%\nMaximum {vals[-1]:.2f}%",
        transform=ax.transAxes,
        va="top",
    )
    for ax, tag, rank in zip(axes.flat[1:], "BCD", [21, 40, 41]):
        frac, g, t, y, z, m = rows[rank - 1]
        center = np.argmax(np.abs(z - m))
        sl = slice(max(0, center - 48), center + 73)
        for data, color, name, style in zip(
            (y, z, m),
            col,
            ("Observed", "Saint-Venant", "t-route segment kernel"),
            (":", "-", "--"),
        ):
            ax.plot(t[sl], data[sl], color=color, label=name, ls=style, lw=1.8)
        ax.set_title(
            f"{tag}    Gauge {g}    ·    {frac:.2f}% change", loc="left", pad=9
        )
        ax.set_ylabel("Flow (m³/s)")
        ax.set_xlabel(f"UTC date in {str(t[center])[:4]}")
        ax.xaxis.set_major_locator(dates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b %d"))
        ax.set_xlim(t[sl][0], t[sl][-1])
        ax.set_ylim(bottom=0)
    for ax in axes.flat:
        ax.grid(axis="y", color="#dce3e9", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    fig.subplots_adjust(
        hspace=0.63, wspace=0.28, bottom=0.18, top=0.95, left=0.085, right=0.975
    )
    fig.legend(
        *axes[0, 1].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.53, 0.006),
        ncol=3,
        frameon=False,
    )
    fig.savefig(HERE / "transfer.png", dpi=190, facecolor="white", bbox_inches="tight")


if __name__ == "__main__":
    main()
