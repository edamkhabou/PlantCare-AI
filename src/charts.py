from __future__ import annotations

import matplotlib.pyplot as plt


def build_confidence_chart(probabilities: list[tuple[str, float]]):
    labels = [label.replace("___", " ") for label, _ in probabilities]
    values = [value for _, value in probabilities]
    colors = ["#14B8A6" if index == 0 else "#1E293B" for index, _ in enumerate(values)]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(labels, values, color=colors, edgecolor="#5EEAD4")
    ax.invert_yaxis()
    ax.set_xlabel("Confidence %")
    ax.set_title("Model Confidence Distribution")
    ax.set_facecolor("#0F1C2E")
    fig.patch.set_facecolor("#0F1C2E")
    ax.tick_params(colors="#E2E8F0")
    ax.xaxis.label.set_color("#E2E8F0")
    ax.title.set_color("#E2E8F0")
    for bar, value in zip(bars, values):
        ax.text(value + 0.4, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", color="#E2E8F0")
    plt.tight_layout()
    return fig


def build_metric_card(title: str, value: str, subtitle: str) -> dict[str, str]:
    return {"title": title, "value": value, "subtitle": subtitle}
