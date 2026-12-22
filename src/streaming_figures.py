"""Figures for the Structured Streaming section."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plotting import (
    AMBER, BLUE, CORAL, GREEN, LIGHT_CORAL, LIGHT_TEAL, MUTED, NAVY, PALETTE, RED,
    SLATE, TEAL, apply_style, pct_fmt, save_fig, style_axes,
)
from streaming import N_CUSTOMERS, N_WINDOWS, RULES

TYPE_COLORS = {
    "high_value": CORAL,
    "velocity": AMBER,
    "account_takeover": RED,
    "false_positive": SLATE,
}
TYPE_LABELS = {
    "high_value": "Injected: high value",
    "velocity": "Injected: velocity",
    "account_takeover": "Injected: account takeover",
    "false_positive": "False positive (hard negative)",
}


def streaming_figures(alerts_pd, channels_pd, ground_truth_pd, summary):
    apply_style()
    figs = []
    a = alerts_pd.copy()
    a["window_start"] = pd.to_datetime(a["window_start"], utc=True)
    gt = ground_truth_pd.copy()
    gt["window_start"] = pd.to_datetime(gt["window_start"], utc=True)
    a = a.merge(gt[["customer_id", "window_start", "anomaly_type"]], on=["customer_id", "window_start"], how="left")
    a["anomaly_type"] = a["anomaly_type"].fillna("false_positive")
    a["rule_count"] = sum(a[c].astype(int) for c in ["is_high_value", "is_velocity", "is_rapid_drain", "is_takeover_risk", "is_geo_anomaly"])

    # ---- Fig 22: alert map + rule trigger counts ----------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    for t in ["high_value", "velocity", "account_takeover", "false_positive"]:
        sub = a[a["anomaly_type"] == t]
        if len(sub):
            ax.scatter(sub["window_start"], sub["window_amount"], s=26 + 26 * sub["rule_count"],
                       color=TYPE_COLORS[t], alpha=0.85, edgecolor="white", linewidth=0.6,
                       label=f"{TYPE_LABELS[t]} (n={len(sub)})", zorder=3)
    ax.axhline(RULES["rapid_drain_amount"], color=CORAL, linestyle="--", linewidth=1.1)
    ax.text(a["window_start"].min(), RULES["rapid_drain_amount"] + 120,
            f"rapid-drain rule ≥ €{RULES['rapid_drain_amount']:,.0f}", fontsize=8, color=CORAL)
    ax.axhline(RULES["high_value_amount"], color=AMBER, linestyle=":", linewidth=1.1)
    ax.text(a["window_start"].min(), RULES["high_value_amount"] + 120,
            f"high-value rule max ≥ €{RULES['high_value_amount']:,.0f}", fontsize=8, color="#8A6D1F")
    ax.set_xticks(sorted(a["window_start"].unique()))
    ax.set_xticklabels([pd.Timestamp(t).strftime("%H:%M") for t in sorted(a["window_start"].unique())])
    ax.set_xlabel("5-minute event-time window (30 Nov 2026, UTC)")
    ax.set_ylabel("Total amount in window (€)")
    ax.set_ylim(0, a["window_amount"].max() * 1.42)
    ax.legend(loc="upper left", fontsize=7.6, ncol=2, framealpha=0.9)
    style_axes(ax, "35 alerts across six 5-minute windows", "Marker size = rules triggered; 30 injected anomalies (all detected) + 5 hard-negative FPs")

    ax = axes[1]
    rule_cols = [("is_high_value", "High value"), ("is_velocity", "Velocity"), ("is_rapid_drain", "Rapid drain"),
                 ("is_takeover_risk", "Takeover risk"), ("is_geo_anomaly", "Geo anomaly")]
    counts = [int(a[c].sum()) for c, _ in rule_cols]
    labels = [l for _, l in rule_cols]
    order = np.argsort(counts)
    bars = ax.barh([labels[i] for i in order], [counts[i] for i in order], color=TEAL, height=0.62)
    for b, i in zip(bars, order):
        ax.text(counts[i] + 0.3, b.get_y() + b.get_height() / 2, f"{counts[i]}", va="center", fontsize=9, color=NAVY)
    ax.set_xlim(0, max(counts) + 4)
    ax.set_xlabel("Alert windows triggering the rule")
    style_axes(ax, "Which rules fired?", f"Mean {a['rule_count'].mean():.1f} rules per alert")
    save_fig(fig, "fig_22_streaming_alerts.png", source="Source: simulated transaction stream built from bank.csv client profiles · Spark Structured Streaming (deterministic, seed 42)")
    figs.append("fig_22_streaming_alerts.png")

    # ---- Fig 23: channel activity -------------------------------------------
    c = channels_pd.copy()
    c["window_start"] = pd.to_datetime(c["window_start"], utc=True)
    piv = c.pivot_table(index="window_start", columns="channel", values="total_amount", aggfunc="sum").fillna(0)
    order_cols = [col for col in ["mobile_app", "online", "pos", "atm", "branch"] if col in piv.columns]
    piv = piv[order_cols]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    bottom = np.zeros(len(piv))
    colors = {"mobile_app": NAVY, "online": TEAL, "pos": AMBER, "atm": BLUE, "branch": SLATE}
    for ch in piv.columns:
        vals = piv[ch].values
        ax.bar(range(len(piv)), vals, bottom=bottom, color=colors.get(ch, SLATE), width=0.66, label=ch)
        bottom += vals
    ax.set_xticks(range(len(piv)))
    ax.set_xticklabels([t.strftime("%H:%M") for t in piv.index])
    ax.set_xlabel("5-minute event-time window (UTC)")
    ax.set_ylabel("Total amount (€)")
    ax.set_ylim(0, bottom.max() * 1.3)
    ax.legend(loc="upper left", ncol=3, fontsize=8.2)
    style_axes(ax, "Channel volume by window", "Card-not-present channels (mobile app, online) carry most of the value")
    ax = axes[1]
    totals = c.groupby("channel")["total_amount"].sum().sort_values()
    bar_colors = [colors.get(ch, SLATE) for ch in totals.index]
    bars = ax.barh(totals.index, totals.values, color=bar_colors, height=0.6)
    for b, v in zip(bars, totals.values):
        ax.text(v + max(totals.values) * 0.015, b.get_y() + b.get_height() / 2, f"€{v:,.0f}", va="center", fontsize=8.5, color=NAVY)
    ax.set_xlim(0, max(totals.values) * 1.28)
    ax.set_xlabel("Total amount across 30 minutes (€)")
    style_axes(ax, "Total value by channel")
    save_fig(fig, "fig_23_streaming_channels.png", source="Source: simulated transaction stream (1,985 transactions, 300 clients) · Spark Structured Streaming")
    figs.append("fig_23_streaming_channels.png")

    # ---- Fig 24: detection evaluation ---------------------------------------
    tp, fp, fn = summary["tp"], summary["fp"], summary["fn"]
    tn = N_CUSTOMERS * N_WINDOWS - (tp + fn) - fp
    cm = np.array([[tp, fn], [fp, tn]])  # rows = injected anomaly (yes/no), cols = flagged (yes/no)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.1)
    names = [["True positive", "False negative"], ["False positive", "True negative"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{names[i][j]}", ha="center", va="center", fontsize=11,
                    fontweight="bold", color="white" if cm[i, j] > cm.max() * 0.55 else NAVY)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Flagged", "Not flagged"]); ax.set_yticklabels(["Injected anomaly", "Normal window"])
    ax.grid(False)
    ax.set_title("Window-level detection (30 injected)", loc="left", pad=26)
    ax.text(0, 1.02, f"Precision {summary['precision']:.3f} · Recall {summary['recall']:.3f} · F1 {summary['f1']:.3f}",
            transform=ax.transAxes, fontsize=9, color=MUTED)

    ax = axes[1]
    det = summary["detection_rate_by_type"]
    labels = ["High value", "Velocity", "Account takeover"]
    keys = ["high_value", "velocity", "account_takeover"]
    vals = [det[k]["detected"] / det[k]["injected"] for k in keys]
    bars = ax.bar(labels, vals, color=[CORAL, AMBER, RED], width=0.56)
    for b, k in zip(bars, keys):
        ax.text(b.get_x() + b.get_width() / 2, vals[keys.index(k)] + 0.03,
                f"{det[k]['detected']}/{det[k]['injected']}", ha="center", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.set_ylim(0, 1.18); ax.yaxis.set_major_formatter(pct_fmt)
    style_axes(ax, "Detection rate by injected pattern", "Each injected anomaly window was flagged by at least one rule")
    save_fig(fig, "fig_24_streaming_detection.png", source="Synthetic ground truth: 30 injected anomaly windows out of 1,800 customer-windows; rules calibrated on the same simulator (in-sample)")
    figs.append("fig_24_streaming_detection.png")

    return figs
