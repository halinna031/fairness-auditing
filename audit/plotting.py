import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [
    ("recall", "Recall"),
    ("fwer", "FWER"),
    ("screen_recall", "Screening recall"),
    ("confirm_power", "Confirmation power"),
]

LABELS = {
    "srs": "Simple random",
    "prop_strat": "Prop. stratified",
    "equal_quota": "Equal quota",
    "two_stage": "Two-stage",
    "two_stage_random": "Two-stage (random pick)",
    "uncertain_first": "Most-uncertain-first",
}

COLORS = {
    "srs": "#7f7f7f",
    "prop_strat": "#bcbd22",
    "equal_quota": "#1f77b4",
    "two_stage": "#d62728",
    "two_stage_random": "#ff9896",
    "uncertain_first": "#2ca02c",
}


def sweep_plot(summary, x, path, title=None, log_x=False):
    fig, axes = plt.subplots(1, len(PANELS), figsize=(4 * len(PANELS), 3.3))
    for ax, (col, name) in zip(axes, PANELS):
        for method, d in summary.groupby("method", sort=False):
            if d[col].isna().all():
                continue
            d = d.sort_values(x)
            color = COLORS.get(method)
            ax.plot(d[x], d[col], marker="o", ms=3, lw=1.2, color=color,
                    label=LABELS.get(method, method))
            ok = d[col].notna() & d[col + "_se"].notna()
            ax.errorbar(d.loc[ok, x], d.loc[ok, col], yerr=d.loc[ok, col + "_se"],
                        fmt="none", capsize=2, color=color)
        if col == "fwer":
            ax.axhline(0.05, color="gray", ls="--", lw=0.8)
        if log_x:
            ax.set_xscale("log")
        ax.set_xlabel(x)
        ax.set_title(name, fontsize=10)
    axes[0].legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
