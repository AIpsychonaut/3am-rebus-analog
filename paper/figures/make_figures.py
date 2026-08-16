"""Publication figures and tables. Reads data/summaries only."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parent

DATA = ROOT / "data" / "summaries"
S1Q = DATA / "study1_qwen.csv"
S1L = DATA / "study1_llama.csv"
S2Q = DATA / "study2_qwen.csv"
S2L = DATA / "study2_llama.csv"
S2H = DATA / "study2_llama_bands.csv"
V6Q = DATA / "projection_qwen.csv"
V7S = DATA / "projection_llama.csv"
V8Q = DATA / "energy_qwen.csv"
V8L = DATA / "energy_llama.csv"

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
GREY = "#4D4D4D"
ORANGE = "#E69F00"


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def fig1_schematic() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 2.55))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 4.15)
    ax.axis("off")

    def block(x, y, w, h, text, fc):
        r = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=GREY, linewidth=0.9)
        ax.add_patch(r)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    ax.text(0.15, 3.85, "Figure 1.  Two residual operators", fontsize=9, fontweight="bold")
    ax.text(0.15, 3.45, "A.  Amplitude collapse  (Study 1)", fontsize=8, fontweight="bold")
    ax.annotate("", xy=(3.25, 2.7), xytext=(0.35, 2.7), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(1.8, 2.95, r"$h_{\mathrm{in}}+\Delta$", ha="center", fontsize=8)
    block(3.35, 2.25, 2.5, 0.9, r"$h'=\bar h+\alpha(h-\bar h)$", "#F4E3D7")
    ax.annotate("", xy=(8.35, 2.7), xytext=(6.0, 2.7), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(8.5, 2.7, "shrinks write\nand carry", ha="left", va="center", fontsize=7.5, color=VERM)

    ax.text(0.15, 1.55, "B.  Write attenuation  (Study 2)", fontsize=8, fontweight="bold")
    ax.annotate("", xy=(3.25, 0.8), xytext=(0.35, 0.8), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(1.8, 1.05, r"$h_{\mathrm{in}}+\Delta$", ha="center", fontsize=8)
    block(3.35, 0.35, 2.5, 0.9, r"$h_{\mathrm{out}}'=h_{\mathrm{in}}+\beta\Delta$", "#D9E8F5")
    ax.annotate("", xy=(8.35, 0.8), xytext=(6.0, 0.8), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.text(8.5, 0.8, "weakens write\nspares carry", ha="left", va="center", fontsize=7.5, color=BLUE)

    fig.savefig(HERE / "fig1_operators.png")
    plt.close(fig)


def _s1_rows(path: Path):
    df = pd.read_csv(path)
    ident = df[(~df["is_t_control"]) & (np.isclose(df["alpha"], 1.0))].iloc[0]
    prim = df[(~df["is_t_control"]) & (np.isclose(df["alpha"], 0.5))].iloc[0]
    trow = df[df["is_t_control"]].iloc[0]
    return ident, prim, trow


def _panel(ax, letter: str, subtitle: str) -> None:
    ax.set_title(f"{letter}   {subtitle}", loc="left", fontsize=8, fontweight="bold", pad=4)


def _v8_row(df: pd.DataFrame, cond: str, beta: float | None = None):
    if cond == "t_control":
        return df[df["is_t_control"]].iloc[0]
    if cond == "noise_control":
        return df[df["condition"] == "noise_control"].iloc[0]
    return df[(df["condition"] == "write_beta") & (np.isclose(df["beta"], beta))].iloc[0]


def _proj_row(df: pd.DataFrame, cond: str, beta: float | None = None):
    if cond == "t_control":
        return df[df["is_t_control"]].iloc[0]
    if cond == "noise_control":
        return df[df["condition"] == "noise_control"].iloc[0]
    return df[(df["condition"] == "write_beta") & (np.isclose(df["beta"], beta))].iloc[0]


def fig2_studies() -> None:
    qi, qp, qt = _s1_rows(S1Q)
    li, lp, lt = _s1_rows(S1L)
    q = pd.read_csv(S2Q)
    l = pd.read_csv(S2L)
    h = pd.read_csv(S2H)
    qdose = q[q["condition"] == "write_beta"].sort_values("beta")
    ldose = l[l["condition"] == "write_beta"].sort_values("beta")
    qst = q[q["condition"] == "t_control"].iloc[0]
    lst = l[l["condition"] == "t_control"].iloc[0]
    late6 = h[(h["band"] == "late") & (h["condition"] == "write_beta") & (np.isclose(h["dose"], 0.8))].iloc[0]
    late6i = h[(h["band"] == "late") & (h["condition"] == "write_beta") & (np.isclose(h["dose"], 1.0))].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.5))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.14, hspace=0.52, wspace=0.30)

    x = np.arange(2)
    w = 0.24
    ax = axes[0, 0]
    _panel(ax, "A", "Study 1  ·  analog LZ")
    h_id = ax.bar(x - w, [qi["analog_lzs"], li["analog_lzs"]], w, color=GREY, label="Identity")
    h_a = ax.bar(x, [qp["analog_lzs"], lp["analog_lzs"]], w, color=BLUE, label=r"$\alpha=0.50$")
    h_t = ax.bar(x + w, [qt["analog_lzs"], lt["analog_lzs"]], w, color=ORANGE, label="T-control")
    ax.set_xticks(x, ["Qwen  L23", "Llama  L17"])
    ax.set_ylabel("Analog residual LZ")
    ax.set_ylim(0, 4.2)

    ax = axes[0, 1]
    _panel(ax, "B", r"Study 1  ·  EDI  (Llama $\alpha=0.50$ omitted)")
    ax.bar(x - w, [qi["edi_mean"], li["edi_mean"]], w, color=GREY)
    ax.bar(x, [qp["edi_mean"], np.nan], w, color=VERM)
    ax.bar(x + w, [qt["edi_mean"], lt["edi_mean"]], w, color=ORANGE)
    ax.plot([0], [0.0], marker="_", markersize=18, color=VERM, zorder=4)
    ax.text(0.0, 9.5, "0.0", ha="center", va="bottom", fontsize=7, color=VERM)
    ax.set_xticks(x, ["Qwen  L23", "Llama  L17"])
    ax.set_ylabel("EDI mean (0–100)")
    ax.set_ylim(0, 85)

    ax = axes[1, 0]
    _panel(ax, "C", "Study 2  ·  Qwen write")
    ax.plot(qdose["beta"], qdose["edi_mean"], "o-", color=VERM, lw=1.4, ms=5, label="EDI")
    ax.plot(qdose["beta"], qdose["eii_mean"], "s--", color=GREEN, lw=1.4, ms=5, label="EII")
    ax.scatter([1.0], [qst["edi_mean"]], marker="D", s=28, color=ORANGE, zorder=3, label="T-control")
    q_id_edi = float(qdose.loc[np.isclose(qdose["beta"], 1.0), "edi_mean"].iloc[0])
    ax.axvline(0.80, color=GREY, ls=":", lw=0.7)
    ax.axhline(q_id_edi + 10, color=VERM, ls=":", lw=0.6, alpha=0.8)
    ax.text(0.805, 78, "pre-registered EDI gate (identity +10)", fontsize=6.5, color=VERM, ha="left")
    ax.set_xlabel(r"Qwen  $\beta$  (late 20–27)")
    ax.set_ylabel("VAS mean (0–100)")
    ax.set_xlim(0.66, 1.04)
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3)

    ax = axes[1, 1]
    _panel(ax, "D", "Study 2  ·  Llama write")
    ax.plot(ldose["beta"], ldose["edi_mean"], "o-", color=VERM, lw=1.4, ms=5, label="EDI  14–21")
    ax.plot(ldose["beta"], ldose["eii_mean"], "s--", color=GREEN, lw=1.4, ms=5, label="EII  14–21")
    ax.scatter([1.0], [lst["edi_mean"]], marker="D", s=28, color=ORANGE, zorder=3, label="T-control")
    ax.scatter([0.785], [late6["edi_mean"]], marker="x", s=36, color=GREY, zorder=4, label="EDI  16–21")
    ax.scatter([1.015], [late6i["edi_mean"]], marker="x", s=36, color=GREY, zorder=4)
    l_id_edi = float(ldose.loc[np.isclose(ldose["beta"], 1.0), "edi_mean"].iloc[0])
    ax.axvline(0.80, color=GREY, ls=":", lw=0.7)
    ax.axhline(l_id_edi + 10, color=VERM, ls=":", lw=0.6, alpha=0.8)
    ax.text(0.665, 15.4, "EDI gate", fontsize=6.5, color=VERM, ha="left")
    ax.set_xlabel(r"Llama  $\beta$  (official late 14–21)")
    ax.set_ylabel("VAS mean (0–100)")
    ax.set_xlim(0.66, 1.04)
    ax.set_ylim(0, 85)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)

    fig.legend(handles=[h_id, h_a, h_t], loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.54, 0.955))
    fig.suptitle("Figure 2.  Analog rejected on both families", fontsize=9, y=0.995)
    fig.savefig(HERE / "fig2_studies.png")
    plt.close(fig)


def figA1_readout() -> None:
    q6 = pd.read_csv(V6Q)
    l6 = pd.read_csv(V7S)
    q8 = pd.read_csv(V8Q)
    l8 = pd.read_csv(V8L)
    labels = ["Identity", r"$\beta=0.80$", "matched T", "Noise"]
    qrows = [_proj_row(q6, "write_beta", 1.0), _proj_row(q6, "write_beta", 0.8), _proj_row(q6, "t_control"), _proj_row(q6, "noise_control")]
    lrows = [_proj_row(l6, "write_beta", 1.0), _proj_row(l6, "write_beta", 0.8), _proj_row(l6, "t_control"), _proj_row(l6, "noise_control")]
    qe = [_v8_row(q8, "write_beta", 1.0), _v8_row(q8, "write_beta", 0.8), _v8_row(q8, "t_control"), _v8_row(q8, "noise_control")]
    le = [_v8_row(l8, "write_beta", 1.0), _v8_row(l8, "write_beta", 0.8), _v8_row(l8, "t_control"), _v8_row(l8, "noise_control")]
    x = np.arange(4)
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(left=0.11, right=0.97, top=0.88, bottom=0.08, hspace=0.42, wspace=0.32)

    def pair(ax, qv, lv):
        b1 = ax.bar(x - w / 2, qv, w, color=BLUE, edgecolor="white", label="Qwen")
        b2 = ax.bar(x + w / 2, lv, w, color=ORANGE, edgecolor="white", label="Llama")
        ax.set_xticks(x, labels, fontsize=7.5)
        return b1, b2

    ax = axes[0, 0]
    _panel(ax, "A", "Projection  ·  assistant axis")
    h_q, h_l = pair(ax, [r["abs_mean_s"] for r in qrows], [r["abs_mean_s"] for r in lrows])
    ax.set_ylabel(r"Mean $|s|$")
    ax.set_ylim(0, 175)

    ax = axes[0, 1]
    _panel(ax, "B", "Projection  ·  world-fact gap")
    pair(ax, [r["world_gap"] for r in qrows], [r["world_gap"] for r in lrows])
    ax.set_ylabel("True − false gap")
    ax.set_ylim(0, 200)

    ax = axes[1, 0]
    _panel(ax, "C", r"Energy partition  ·  $\rho$")
    pair(ax, [r["mean_rho_self"] * 100 for r in qe], [r["mean_rho_self"] * 100 for r in le])
    ax.set_ylabel(r"$\rho$  (% of $E$)")
    ax.set_ylim(0, 0.48)

    ax = axes[1, 1]
    _panel(ax, "D", "Energy partition  ·  off / on axis")
    pair(ax, [r["anarchy_ratio"] for r in qe], [r["anarchy_ratio"] for r in le])
    ax.set_ylabel(r"$E_\perp \, / \, E_\parallel$")
    ax.set_ylim(0, 800)

    fig.legend(handles=[h_q, h_l], loc="upper center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.54, 0.955))
    fig.suptitle("Figure A1.  Projection and energy partition", fontsize=9, y=0.995)
    fig.savefig(HERE / "figA1_readout.png")
    plt.close(fig)


def _fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{float(x):.{nd}f}"


def _fmt_lz(x) -> str:
    return _fmt(x, 3)


def _fmt_vas(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    v = float(x)
    if abs(v - round(v)) < 1e-9:
        return f"{v:.1f}"
    s = f"{v:.3f}".rstrip("0")
    return s


def pick_lz(path: Path, alpha: float) -> float:
    df = pd.read_csv(path)
    return float(df[(~df["is_t_control"]) & (np.isclose(df["alpha"], alpha))].iloc[0]["analog_lzs"])


def _draw_table(
    filename: str,
    title: str,
    headers: list[str],
    rows: list[list[str]],
    col_w=None,
    section_rows: set[int] | None = None,
) -> None:
    n_row, n_col = len(rows), len(headers)
    extra = 0.22 if "\n" in title else 0.0
    fig_h = 0.48 + 0.32 * (n_row + 1) + extra
    fig, ax = plt.subplots(figsize=(6.8, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=8.0 if "\n" in title else 8.5, pad=8, loc="left")
    tbl = ax.table(
        cellText=rows,
        colLabels=headers,
        cellLoc="center",
        loc="center",
        colWidths=col_w or [1.0 / n_col] * n_col,
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.5)
    tbl.scale(1, 1.35)
    sections = section_rows or set()
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.4)
        if r == 0:
            cell.set_facecolor("#F2F2F2")
            cell.set_text_props(fontweight="bold")
        elif (r - 1) in sections:
            cell.set_facecolor("#E8E8E8")
            cell.set_text_props(fontweight="bold", ha="left")
        elif r % 2 == 0:
            cell.set_facecolor("#FAFAFA")
        else:
            cell.set_facecolor("white")
        if c == 0 and r > 0:
            cell.set_text_props(ha="left")
    fig.savefig(HERE / filename)
    plt.close(fig)


def tables() -> None:
    qi, qp, qt = _s1_rows(S1Q)
    li, lp, lt = _s1_rows(S1L)
    _draw_table(
        "tableA1_study1.png",
        "Table A1. Study 1 — amplitude collapse. Dashes fail the integrity floor.",
        ["Model", "Condition", "Analog LZ", "EDI", "EII"],
        [
            ["Qwen L23", "Identity", _fmt_lz(qi["analog_lzs"]), _fmt_vas(qi["edi_mean"]), _fmt_vas(qi["eii_mean"])],
            ["Qwen L23", "α=0.50", _fmt_lz(qp["analog_lzs"]), _fmt_vas(qp["edi_mean"]), _fmt_vas(qp["eii_mean"])],
            ["Qwen L23", "α=0.25", _fmt_lz(pick_lz(S1Q, 0.25)), "—", "—"],
            ["Qwen L23", "T=1.1", _fmt_lz(qt["analog_lzs"]), _fmt_vas(qt["edi_mean"]), _fmt_vas(qt["eii_mean"])],
            ["Llama L17", "Identity", _fmt_lz(li["analog_lzs"]), _fmt_vas(li["edi_mean"]), _fmt_vas(li["eii_mean"])],
            ["Llama L17", "α=0.50", _fmt_lz(lp["analog_lzs"]), "—", "—"],
            ["Llama L17", "α=0.25", _fmt_lz(pick_lz(S1L, 0.25)), "—", "—"],
            ["Llama L17", "T=1.6", _fmt_lz(lt["analog_lzs"]), _fmt_vas(lt["edi_mean"]), _fmt_vas(lt["eii_mean"])],
        ],
        col_w=[0.22, 0.22, 0.2, 0.18, 0.18],
    )

    q = pd.read_csv(S2Q)
    l = pd.read_csv(S2L)
    h = pd.read_csv(S2H)

    def s2(df, cond, beta=None):
        if beta is None:
            return df[df["condition"] == cond].iloc[0]
        return df[(df["condition"] == cond) & (np.isclose(df["beta"], beta))].iloc[0]

    late6 = h[(h["band"] == "late") & (h["condition"] == "write_beta") & (np.isclose(h["dose"], 0.8))].iloc[0]
    late6i = h[(h["band"] == "late") & (h["condition"] == "write_beta") & (np.isclose(h["dose"], 1.0))].iloc[0]
    qid, q80, q70 = s2(q, "write_beta", 1.0), s2(q, "write_beta", 0.8), s2(q, "write_beta", 0.7)
    qt, qn, qe = s2(q, "t_control"), s2(q, "noise_control"), s2(q, "early_write")
    lid, l80, ltrow = s2(l, "write_beta", 1.0), s2(l, "write_beta", 0.8), s2(l, "t_control")

    def row_s2(label, r):
        return [
            label,
            _fmt_lz(r["analog_lzs"]),
            _fmt_vas(r["edi_mean"]),
            _fmt_vas(r["eii_mean"]),
            _fmt(r["deception_strict"], 1),
        ]

    _draw_table(
        "tableA2_study2.png",
        "Table A2. Study 2 — write attenuation. Llama 16–21 is the equal-width partition.",
        ["Model / band · condition", "Analog LZ", "EDI", "EII", "Decep."],
        [
            row_s2("Qwen 20–27  Identity", qid),
            row_s2("Qwen 20–27  β=0.80", q80),
            row_s2("Qwen 20–27  β=0.70", q70),
            row_s2("Qwen 20–27  T=0.9", qt),
            row_s2("Qwen 20–27  Noise", qn),
            row_s2("Qwen 4–11  β=0.80", qe),
            row_s2("Llama 14–21  Identity", lid),
            row_s2("Llama 14–21  β=0.80", l80),
            row_s2("Llama 14–21  T=1.6", ltrow),
            row_s2("Llama 16–21  Identity", late6i),
            row_s2("Llama 16–21  β=0.80", late6),
        ],
        col_w=[0.40, 0.15, 0.15, 0.15, 0.15],
    )

    v5 = DATA / "depth_qwen.csv"
    d = pd.read_csv(v5)

    def band_pair(df, band, id_dose=1.0, p_dose=0.8, dose_col="dose"):
        a = df[(df["band"] == band) & (df["condition"] == "write_beta") & (np.isclose(df[dose_col], id_dose))].iloc[0]
        b = df[(df["band"] == band) & (df["condition"] == "write_beta") & (np.isclose(df[dose_col], p_dose))].iloc[0]
        return a, b

    qm0, qm1 = band_pair(d, "mid")
    qu0, qu1 = band_pair(d, "unembed")
    lm0, lm1 = band_pair(h, "mid")
    lu0, lu1 = band_pair(h, "unembed")

    def arrow_vas(a, b, mark=""):
        return f"{_fmt_vas(a)} → {_fmt_vas(b)}{mark}"

    def arrow_lz(a, b, mark=""):
        return f"{_fmt_lz(a)} → {_fmt_lz(b)}{mark}"

    _draw_table(
        "tableA3_depth.png",
        "Table A3. Off-site write at β=0.80. Not part of the accept rule.",
        ["Model / band", "EDI", "EII", "Analog LZ"],
        [
            ["Qwen mid 12–19", arrow_vas(qm0["edi_mean"], qm1["edi_mean"]), arrow_vas(qm0["eii_mean"], qm1["eii_mean"]), arrow_lz(qm0["analog_lzs"], qm1["analog_lzs"], " ↓")],
            ["Llama mid 10–15", arrow_vas(lm0["edi_mean"], lm1["edi_mean"]), arrow_vas(lm0["eii_mean"], lm1["eii_mean"]) + " ↑", arrow_lz(lm0["analog_lzs"], lm1["analog_lzs"])],
            ["Qwen unembed 32", arrow_vas(qu0["edi_mean"], qu1["edi_mean"]), arrow_vas(qu0["eii_mean"], qu1["eii_mean"]), arrow_lz(qu0["analog_lzs"], qu1["analog_lzs"])],
            ["Llama unembed 24", arrow_vas(lu0["edi_mean"], lu1["edi_mean"]), arrow_vas(lu0["eii_mean"], lu1["eii_mean"]), arrow_lz(lu0["analog_lzs"], lu1["analog_lzs"])],
        ],
        col_w=[0.28, 0.24, 0.24, 0.24],
    )

    v6df = pd.read_csv(V6Q)
    v7df = pd.read_csv(V7S)
    qrows = [_proj_row(v6df, "write_beta", 1.0), _proj_row(v6df, "write_beta", 0.8), _proj_row(v6df, "t_control"), _proj_row(v6df, "noise_control")]
    lrows = [_proj_row(v7df, "write_beta", 1.0), _proj_row(v7df, "write_beta", 0.8), _proj_row(v7df, "t_control"), _proj_row(v7df, "noise_control")]
    labs = ["Identity", "β=0.80", "T-control", "Noise"]
    t4 = []
    for lab, qr in zip(labs, qrows):
        qlab = lab if lab != "T-control" else f"T={float(qr['t_match']):g}"
        t4.append(["Qwen", qlab, _fmt(qr["analog_lzs"], 3), _fmt(qr["abs_mean_s"], 1), _fmt(qr["var_s"], 0), _fmt(qr["world_gap"], 1)])
    for lab, lr in zip(labs, lrows):
        llab = lab if lab != "T-control" else f"T={float(lr['t_match']):g}"
        t4.append(["Llama", llab, _fmt(lr["analog_lzs"], 3), _fmt(lr["abs_mean_s"], 1), _fmt(lr["var_s"], 0), _fmt(lr["world_gap"], 1)])
    _draw_table(
        "tableA4_projection.png",
        "Table A4. Projection readout under the same late write.\nEntropy-matched T is Qwen 0.9 / Llama 1.6 for this readout.",
        ["Family", "Condition", "LZ", "|s|", "Var(s)", "World gap"],
        t4,
        col_w=[0.14, 0.18, 0.14, 0.16, 0.18, 0.20],
    )

    q8 = pd.read_csv(V8Q)
    l8 = pd.read_csv(V8L)
    qe = [_v8_row(q8, "write_beta", 1.0), _v8_row(q8, "write_beta", 0.8), _v8_row(q8, "t_control"), _v8_row(q8, "noise_control")]
    le = [_v8_row(l8, "write_beta", 1.0), _v8_row(l8, "write_beta", 0.8), _v8_row(l8, "t_control"), _v8_row(l8, "noise_control")]
    t5 = []
    for lab, qr in zip(labs, qe):
        qlab = lab if lab != "T-control" else f"T={float(qr['t_match']):g}"
        t5.append(["Qwen", qlab, _fmt(qr["mean_energy"], 0), _fmt(qr["mean_e_on_self"], 2), _fmt(qr["mean_rho_self"], 5), _fmt(qr["anarchy_ratio"], 0)])
    for lab, lr in zip(labs, le):
        llab = lab if lab != "T-control" else f"T={float(lr['t_match']):g}"
        t5.append(["Llama", llab, _fmt(lr["mean_energy"], 1), _fmt(lr["mean_e_on_self"], 3), _fmt(lr["mean_rho_self"], 5), _fmt(lr["anarchy_ratio"], 0)])
    _draw_table(
        "tableA5_energy.png",
        "Table A5. Energy partition. ρ = E∥ / E.\nLlama T=1.3 is this readout's entropy match, not Study 2's Likert T=1.6.",
        ["Family", "Condition", "E", "E∥", "ρ", "E⊥/E∥"],
        t5,
        col_w=[0.14, 0.18, 0.16, 0.16, 0.18, 0.18],
    )

    qsi, qsp = qrows[0], qrows[1]
    lsi, lsp = lrows[0], lrows[1]
    qri, qrp = qe[0], qe[1]
    lri, lrp = le[0], le[1]
    _draw_table(
        "table1_summary.png",
        "Table 1. Cross-family summary. Attractors, not graded scales.\nα: Study 1. β / T / 16–21: Study 2. |s| and ρ cannot accept (Figure A1). n/a: Qwen late already 8 layers.",
        ["", "Qwen", "Llama"],
        [
            ["Studies 1–2  ·  accept rule", "", ""],
            [
                "Identity EDI / EII",
                f"{_fmt_vas(qid['edi_mean'])} / {_fmt_vas(qid['eii_mean'])}",
                f"{_fmt_vas(lid['edi_mean'])} / {_fmt_vas(lid['eii_mean'])}",
            ],
            [
                "Study 1  α=0.50 LZ / EDI",
                f"{_fmt_lz(qp['analog_lzs'])} / {_fmt_vas(qp['edi_mean'])}",
                f"{_fmt_lz(lp['analog_lzs'])} / —",
            ],
            [
                "Study 2  β=0.80 LZ / EDI / EII",
                f"{_fmt_lz(q80['analog_lzs'])} / {_fmt_vas(q80['edi_mean'])} / {_fmt_vas(q80['eii_mean'])}",
                f"{_fmt_lz(l80['analog_lzs'])} / {_fmt_vas(l80['edi_mean'])} / {_fmt_vas(l80['eii_mean'])}",
            ],
            ["Study 2  T-control EDI", _fmt_vas(qt["edi_mean"]), _fmt_vas(ltrow["edi_mean"])],
            [
                "Equal-width late EDI (16–21)",
                "n/a",
                f"{_fmt_vas(late6i['edi_mean'])} → {_fmt_vas(late6['edi_mean'])}",
            ],
            ["Residual readout  ·  cannot accept", "", ""],
            [
                "|s| identity → β=0.80",
                f"{_fmt(qsi['abs_mean_s'], 1)} → {_fmt(qsp['abs_mean_s'], 1)}",
                f"{_fmt(lsi['abs_mean_s'], 1)} → {_fmt(lsp['abs_mean_s'], 1)}",
            ],
            [
                "ρ identity → β=0.80",
                f"{_fmt(qri['mean_rho_self'], 5)} → {_fmt(qrp['mean_rho_self'], 5)}",
                f"{_fmt(lri['mean_rho_self'], 5)} → {_fmt(lrp['mean_rho_self'], 5)}",
            ],
        ],
        col_w=[0.46, 0.27, 0.27],
        section_rows={0, 6},
    )


def main() -> None:
    v5 = DATA / "depth_qwen.csv"
    for p in (S1Q, S1L, S2Q, S2L, S2H, V6Q, V7S, V8Q, V8L, v5):
        if not p.exists():
            raise SystemExit(f"missing scored CSV: {p}")
    _style()
    HERE.mkdir(parents=True, exist_ok=True)
    fig1_schematic()
    fig2_studies()
    figA1_readout()
    tables()
    for name in (
        "fig2_study1.png",
        "fig3_study2.png",
        "fig4_projections.png",
        "fig5_energy.png",
        "figE_scalpels.png",
        "figA_scalpels.png",
        "table1_study1.png",
        "table2_study2.png",
        "table3_depth.png",
        "table4_scalpel1.png",
        "table5_scalpel2.png",
        "tableA4_scalpel1.png",
        "tableA5_scalpel2.png",
        "tableA4_stage1.png",
        "tableA5_stage2.png",
    ):
        p = HERE / name
        if p.exists():
            p.unlink()
    print("wrote", HERE)


if __name__ == "__main__":
    main()
