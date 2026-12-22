"""Shared Matplotlib styling so every chart in the report looks consistent."""
from __future__ import annotations

import sys

import matplotlib

# Inside the Jupyter kernel keep the inline backend so figures appear in the
# executed notebook; in headless scripts / pipeline runs use Agg.
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from config import FIG_DIR

NAVY = "#1B2A41"
TEAL = "#2A9D8F"
CORAL = "#E76F51"
AMBER = "#E9C46A"
SLATE = "#4B5563"
MUTED = "#6B7280"
LIGHT = "#F4F6F8"
GRID = "#DDE3EA"
GREEN = "#2E7D32"
RED = "#C0392B"
BLUE = "#3B6FB6"
LIGHT_TEAL = "#E8F5F2"
LIGHT_CORAL = "#FBEAE4"
LIGHT_AMBER = "#FDF3D8"
PALETTE = [NAVY, TEAL, CORAL, AMBER, BLUE, SLATE, GREEN, RED]

SOURCE_NOTE = "Source: UCI Bank Marketing (bank.csv, n = 4,521) · Spark 4.3 analysis"


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelsize": 10.5,
        "axes.labelcolor": "#374151",
        "axes.edgecolor": "#C9D2DC",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": "#4B5563",
        "ytick.color": "#4B5563",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 170,
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def pct_fmt(x, _pos=None):
    return f"{x:.0%}"


def eur_fmt(x, _pos=None):
    return f"€{x:,.0f}"


def add_source(fig, text: str = SOURCE_NOTE, y: float = -0.025) -> None:
    fig.text(0.01, y, text, fontsize=8, color=MUTED, ha="left", va="bottom")


def save_fig(fig, name: str, show: bool = True, source: str | None = SOURCE_NOTE):
    """Save a figure to reports/figures and optionally display it inline."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if source:
        add_source(fig, source)
    fig.savefig(FIG_DIR / name, bbox_inches="tight", pad_inches=0.18)
    if show:
        plt.show()
    plt.close(fig)


def style_axes(ax, title: str | None = None, subtitle: str | None = None,
               xlabel: str | None = None, ylabel: str | None = None):
    if title:
        ax.set_title(title, loc="left", pad=18 if subtitle else 10)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.5, color=MUTED,
                ha="left", va="bottom")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines["left"].set_color("#C9D2DC")
    ax.spines["bottom"].set_color("#C9D2DC")
    return ax
