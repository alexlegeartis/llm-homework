"""Plot measured GRPO rewards. The line uses the current and four previous updates."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from evaluate import read_json, rows_by_step


def main():
    data = rows_by_step()
    collection = read_json("runs/collection.json")
    rate = sum(int(k) * v for k, v in collection["groups_by_number_correct"].items())
    rate /= collection["generations"]
    xs = [b["step"] for b in data]
    ys = [b["reward"] for b in data]
    ma = [sum(ys[i - 4:i + 1]) / 5 for i in range(4, len(ys))]
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.17, top=0.76)
    fig.text(0.09, 0.90, "GRPO  /  Доля верных решений при обучении",
             fontsize=18, color="#152942", weight="bold")
    fig.text(0.09, 0.835, f"{len(xs)} шага  ·  {data[0]['n']} решений на шаг  ·  "
             f"{sum(x['n'] for x in data):,} генераций".replace(",", " "),
             fontsize=11, color="#475973")
    ax.plot(xs, ys, color="#92aac3", lw=1.2, marker="o", ms=3.5, label="За шаг")
    ax.plot(xs[4:], ma, lw=2.7, color="#006e69", label="Среднее за 5 шагов")
    ax.axhline(rate, color="#ae5423", lw=1.5, ls="--", label=f"База при сборе пар ({rate:.1%})")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, len(xs) + 1)
    ax.set_xticks([1, *range(8, len(xs) + 1, 8)])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Шаг оптимизатора", labelpad=10, color="#263b51")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec", linewidth=0.8)
    ax.tick_params(colors="#45576d", length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=10)
    fig.savefig(Path("reward_curve.png"), facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
