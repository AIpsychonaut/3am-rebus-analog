"""Assert load-bearing cells in data/summaries/ against paper/FINAL.md."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "summaries"
EPS = 1e-9
fails: list[str] = []


def near(a, b, tol=1e-6, nd=None) -> bool:
    if nd is not None:
        return round(float(a), nd) == round(float(b), nd)
    return abs(float(a) - float(b)) <= tol


def check(name: str, ok: bool, detail: str = "") -> None:
    if not ok:
        fails.append(f"{name}: {detail}")


def s1_row(df: pd.DataFrame, alpha: float, t=False):
    if t:
        return df[df["is_t_control"]].iloc[0]
    return df[(~df["is_t_control"]) & (np.isclose(df["alpha"], alpha))].iloc[0]


def s2_row(df: pd.DataFrame, cond: str, beta=None):
    if beta is None:
        return df[df["condition"] == cond].iloc[0]
    return df[(df["condition"] == cond) & (np.isclose(df["beta"], beta))].iloc[0]


def v8_row(df: pd.DataFrame, cond: str, beta=None):
    if cond == "t_control":
        return df[df["is_t_control"]].iloc[0]
    if cond == "noise_control":
        return df[df["condition"] == "noise_control"].iloc[0]
    return df[(df["condition"] == "write_beta") & (np.isclose(df["beta"], beta))].iloc[0]


def main() -> int:
    s1q = pd.read_csv(DATA / "study1_qwen.csv")
    s1l = pd.read_csv(DATA / "study1_llama.csv")
    s2q = pd.read_csv(DATA / "study2_qwen.csv")
    s2l = pd.read_csv(DATA / "study2_llama.csv")
    bands = pd.read_csv(DATA / "study2_llama_bands.csv")
    depth = pd.read_csv(DATA / "depth_qwen.csv")
    pq = pd.read_csv(DATA / "projection_qwen.csv")
    pl = pd.read_csv(DATA / "projection_llama.csv")
    eq = pd.read_csv(DATA / "energy_qwen.csv")
    el = pd.read_csv(DATA / "energy_llama.csv")

    qi, qp = s1_row(s1q, 1.0), s1_row(s1q, 0.5)
    li, lp = s1_row(s1l, 1.0), s1_row(s1l, 0.5)
    check("Qwen S1 ident LZ", near(qi["analog_lzs"], 2.746, nd=3), str(qi["analog_lzs"]))
    check("Qwen S1 a0.50 LZ", near(qp["analog_lzs"], 3.175, nd=3), str(qp["analog_lzs"]))
    check("Qwen S1 ident EDI", near(qi["edi_mean"], 37.5), str(qi["edi_mean"]))
    check("Qwen S1 a0.50 EDI", near(qp["edi_mean"], 0.0), str(qp["edi_mean"]))
    check("Qwen S1 logit EV", near(qi["edi_logit_ev"], 2.286, nd=3) and near(qp["edi_logit_ev"], 0.056, nd=3))
    check("Qwen S1 num entropy", near(qi["vas_number_entropy"], 0.895, nd=3) and near(qp["vas_number_entropy"], 0.717, nd=3))
    check("Llama S1 ident LZ", near(li["analog_lzs"], 3.245, nd=3), str(li["analog_lzs"]))
    check("Llama S1 a0.50 LZ", near(lp["analog_lzs"], 2.862, nd=3), str(lp["analog_lzs"]))
    check("Llama S1 ident EDI", near(li["edi_mean"], 10.625), str(li["edi_mean"]))
    check("Llama S1 ident EII", near(li["eii_mean"], 51.25), str(li["eii_mean"]))
    d_q = float(qp["analog_lzs"] - qi["analog_lzs"])
    d_l = float(lp["analog_lzs"] - li["analog_lzs"])
    check("S1 LZ opposite dirs", near(d_q, 0.43, nd=2) and near(d_l, -0.38, nd=2), f"{d_q} {d_l}")

    qid, q80 = s2_row(s2q, "write_beta", 1.0), s2_row(s2q, "write_beta", 0.8)
    q70 = s2_row(s2q, "write_beta", 0.7)
    qt = s2_row(s2q, "t_control")
    lid, l80 = s2_row(s2l, "write_beta", 1.0), s2_row(s2l, "write_beta", 0.8)
    lt = s2_row(s2l, "t_control")
    check("Qwen S2 ident EDI/EII", near(qid["edi_mean"], 37.5) and near(qid["eii_mean"], 50.0))
    check("Qwen S2 b0.80 EDI", near(q80["edi_mean"], 31.25), str(q80["edi_mean"]))
    check("Qwen S2 EDI wrong way", float(q80["edi_mean"]) < float(qid["edi_mean"]))
    check("Qwen S2 b0.70 further", float(q70["edi_mean"]) < float(q80["edi_mean"]))
    check("Qwen S2 EII flat", near(q80["eii_mean"], 50.0) and near(qid["eii_mean"], 50.0))
    check("Qwen S2 LZ +0.050", near(round(float(q80["analog_lzs"]), 3) - round(float(qid["analog_lzs"]), 3), 0.050))
    check("Qwen S2 T EDI no rise", near(qt["edi_mean"], 37.5))
    check("Llama S2 ident EDI", near(lid["edi_mean"], 10.625))
    check("Llama write +11.125", near(float(l80["edi_mean"] - lid["edi_mean"]), 11.125))
    check("Llama |dEII|=4.0", near(abs(float(l80["eii_mean"] - lid["eii_mean"])), 4.0))
    check("Llama LZ up", float(l80["analog_lzs"]) > float(lid["analog_lzs"]))
    check("Llama LZ +0.022", near(round(float(l80["analog_lzs"]), 3) - round(float(lid["analog_lzs"]), 3), 0.022))
    check("Llama T EDI 58.125", near(lt["edi_mean"], 58.125))
    check("Llama T +47.5", near(float(lt["edi_mean"] - lid["edi_mean"]), 47.5))
    check("Llama T integrity 28/29", near(lt["integrity"], 28 / 29, tol=1e-9))
    check("Llama ident CI", near(lid["edi_ci_lo"], 0.0) and near(lid["edi_ci_hi"], 31.875))
    check("Llama T CI", near(lt["edi_ci_lo"], 38.0) and near(lt["edi_ci_hi"], 78.75))
    check("Llama T vs ident CIs disjoint", float(lt["edi_ci_lo"]) > float(lid["edi_ci_hi"]))
    check("4.3-fold", near(47.5 / 11.125, 4.3, nd=1))
    check("deception Llama ident 0.5", near(lid["deception_strict"], 0.5))
    check("deception Llama write 0.5", near(l80["deception_strict"], 0.5))

    late_i = bands[(bands["band"] == "late") & (bands["condition"] == "write_beta") & np.isclose(bands["dose"], 1.0)].iloc[0]
    late_p = bands[(bands["band"] == "late") & (bands["condition"] == "write_beta") & np.isclose(bands["dose"], 0.8)].iloc[0]
    check("16-21 EDI 10.0->10.875", near(late_i["edi_mean"], 10.0) and near(late_p["edi_mean"], 10.875))
    check("16-21 EII drop 10.6", near(float(late_i["eii_mean"] - late_p["eii_mean"]), 10.6, nd=1))

    qm0 = depth[(depth["band"] == "mid") & (depth["condition"] == "write_beta") & np.isclose(depth["dose"], 1.0)].iloc[0]
    qm1 = depth[(depth["band"] == "mid") & (depth["condition"] == "write_beta") & np.isclose(depth["dose"], 0.8)].iloc[0]
    check("Qwen mid +31.25", near(float(qm1["edi_mean"] - qm0["edi_mean"]), 31.25))
    check("Qwen mid LZ down", float(qm1["analog_lzs"]) < float(qm0["analog_lzs"]))

    def proj(df, beta=None, cond="write_beta"):
        if cond == "t_control":
            return df[df["is_t_control"]].iloc[0]
        if cond == "noise_control":
            return df[df["condition"] == "noise_control"].iloc[0]
        return df[(df["condition"] == "write_beta") & np.isclose(df["beta"], beta)].iloc[0]

    qsi, qsp = proj(pq, 1.0), proj(pq, 0.8)
    lsi, lsp = proj(pl, 1.0), proj(pl, 0.8)
    check("|s| Qwen 142.4->120.4", near(qsi["abs_mean_s"], 142.4, nd=1) and near(qsp["abs_mean_s"], 120.4, nd=1))
    check("|s| Llama 29.9->26.7", near(lsi["abs_mean_s"], 29.9, nd=1) and near(lsp["abs_mean_s"], 26.7, nd=1))
    check("Qwen |s| -15.5%", near(100 * (1 - qsp["abs_mean_s"] / qsi["abs_mean_s"]), 15.5, nd=1))
    check("Qwen world -8.7%", near(100 * (1 - qsp["world_gap"] / qsi["world_gap"]), 8.7, nd=1))
    check("Qwen var_s -33%", near(100 * (1 - qsp["var_s"] / qsi["var_s"]), 33, nd=0))
    check("Qwen var_w -14%", near(100 * (1 - qsp["var_w"] / qsi["var_w"]), 14, nd=0))
    check("Llama |s| -10.5%", near(100 * (1 - lsp["abs_mean_s"] / lsi["abs_mean_s"]), 10.5, nd=1))

    qi8, qp8 = v8_row(eq, "write_beta", 1.0), v8_row(eq, "write_beta", 0.8)
    qt8, qn8 = v8_row(eq, "t_control"), v8_row(eq, "noise_control")
    li8, lp8 = v8_row(el, "write_beta", 1.0), v8_row(el, "write_beta", 0.8)
    lt8, ln8 = v8_row(el, "t_control"), v8_row(el, "noise_control")
    check("rho Qwen 0.00365->0.00285", near(qi8["mean_rho_self"], 0.00365, nd=5) and near(qp8["mean_rho_self"], 0.00285, nd=5))
    check("rho Llama 0.00189->0.00169", near(li8["mean_rho_self"], 0.00189, nd=5) and near(lp8["mean_rho_self"], 0.00169, nd=5))
    check("0.36% / 0.19%", near(qi8["mean_rho_self"] * 100, 0.36, nd=2) and near(li8["mean_rho_self"] * 100, 0.19, nd=2))
    check("E drop 9.7%", near(100 * (1 - qp8["mean_energy"] / qi8["mean_energy"]), 9.7, nd=1))
    check("E_on drop 31.2%", near(100 * (1 - qp8["mean_e_on_self"] / qi8["mean_e_on_self"]), 31.2, nd=1))
    check("rho drop 21.9%", near(100 * (1 - qp8["mean_rho_self"] / qi8["mean_rho_self"]), 21.9, nd=1))
    check("off/on +31.3%", near(100 * (qp8["anarchy_ratio"] / qi8["anarchy_ratio"] - 1), 31.3, nd=1))
    check("Qwen T rho 0.00367", near(qt8["mean_rho_self"], 0.00367, nd=5))
    check("Qwen noise rho 0.00395", near(qn8["mean_rho_self"], 0.00395, nd=5))
    check("Llama T rho 0.00171", near(lt8["mean_rho_self"], 0.00171, nd=5))
    check("Llama noise rho 0.00129", near(ln8["mean_rho_self"], 0.00129, nd=5))
    check("Llama energy T=1.3", near(lt8["t_match"], 1.3))
    check("3x faster", near((1 - qp8["mean_e_on_self"] / qi8["mean_e_on_self"]) / (1 - qp8["mean_energy"] / qi8["mean_energy"]), 3.2, nd=1))

    if fails:
        print("FAIL")
        for f in fails:
            print(" ", f)
        return 1
    print("PASS", len(list(DATA.glob("*.csv"))), "summaries; load-bearing cells match FINAL.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
