"""Build the report's tables (.tex) and figures (.pdf) from the run folders in emoji_runs/. Numbers only, no prose.
Also writes facts.json with every other number the text quotes, so the text can be checked against it
(check_numbers.py). Every synthetic result comes from the runs made after the blur fix (emoji_runs/blurfix/runs/),
one run per configuration; the scene twins from emoji_runs/twins/test/; the photos from emoji_runs/blurfix/photo_scores*/.
The kNN-combination table, the condition figure and the failure gallery also need the per-cell score dumps and
checkpoints (not in git).

    python report_tools/make_report.py      # from emoji_experiment/, then make_teaser.py, then build paper/main.tex
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("EMOJI_ROOT", Path(__file__).resolve().parent.parent))
RUNS = Path(os.environ.get("EMOJI_RUNS", ROOT / "emoji_runs"))
PAPER = Path(os.environ.get("EMOJI_PAPER", ROOT / "paper"))
BF = "blurfix/runs"
FIG, TAB = PAPER / "figures", PAPER / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# fixed categorical order, colour follows the entity
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.titlesize": 8, "axes.labelsize": 8,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.2, "legend.frameon": False, "legend.fontsize": 7.5,
    "figure.dpi": 200, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
FACTS = {}
r3 = lambda x: round(float(x), 3)


def L(run):
    return json.loads((RUNS / BF / run / "results.json").read_text())


def v(R, key, score, metric="win"):
    return np.array([R[s][key][score][metric] for s in sorted(R)])


def acc(R, key):
    return float(np.mean([R[s][key]["_acc"] for s in sorted(R)]))


def g(x, d=3):
    s = f"{x:+.{d}f}"
    return "+0.000" if s == "-0.000" else s


def gain(R, key, score, base="maxlogit"):
    return v(R, key, score) - v(R, key, base)


def comb(R, key, score, base="maxlogit"):
    """mean of a combined score and, in brackets, the seeds on which it beats the base score"""
    d = gain(R, key, score, base)
    return f"{v(R, key, score).mean():.3f} ({int((d > 0).sum())}/{len(d)})"


def write_table(name, body):
    (TAB / f"{name}.tex").write_text(body)


CN = {"clean": "clean", "inT1": "in-$T$ 1", "inT3": "in-$T$ 3", "inT5": "in-$T$ 5", "inT7": "in-$T$ 7",
      "inT9": "in-$T$ 9", "outT3": "out-$T$ 3", "noto3d": "Noto 3D", "twemoji": "Twemoji", "openmoji": "OpenMoji",
      "twemoji+inT3": "Twemoji + in-$T$ 3", "twemoji+inT7": "Twemoji + in-$T$ 7"}
CONFIGS = ["main", "strong_aug", "no_jitter", "lab", "beyond", "beyond_narrow", "beyond_mild", "style_nt", "style_no"]

# ---------------------------------------------------------------- main results
R = L("main")
conds = ["clean", "inT1", "inT3", "inT5", "outT3", "noto3d", "twemoji", "openmoji", "twemoji+inT3"]
rows = []
for kind, lab in (("far", "Far"), ("near", "Near")):
    for i, c in enumerate(conds):
        k = f"{kind}/{c}"
        first = rf"\multirow{{{len(conds)}}}{{*}}{{{lab}}}" if i == 0 else ""
        rows.append(f"{first} & {CN[c]} & {acc(R, k):.2f} & {v(R, k, 'maxlogit').mean():.3f} & {v(R, k, 'energy').mean():.3f} & "
                    f"{v(R, k, 'knn').mean():.3f} & {v(R, k, 'L1').mean():.3f} & {v(R, k, 'ORIENT').mean():.3f} & "
                    f"{comb(R, k, 'maxlogit+L1')} & {comb(R, k, 'maxlogit+ORIENT')} \\\\")
    if kind == "far":
        rows.append(r"\midrule")
write_table("main_results", r"""\begin{tabular}{llcccccccc}
\toprule
Unknowns & Condition & Acc. & Max logit & Energy & kNN & L1 & ORIENT & ML + L1 & ML + ORIENT \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
for c in conds:
    for kind in ("far", "near"):
        k = f"{kind}/{c}"
        gO, gL = gain(R, k, "maxlogit+ORIENT"), gain(R, k, "maxlogit+L1")
        FACTS[f"main {k}"] = {
            "acc": round(acc(R, k), 3), "maxlogit": r3(v(R, k, "maxlogit").mean()), "msp": r3(v(R, k, "msp").mean()),
            "knn": r3(v(R, k, "knn").mean()), "L1": r3(v(R, k, "L1").mean()), "ORIENT": r3(v(R, k, "ORIENT").mean()),
            "patch8": r3(v(R, k, "patch8").mean()),
            "gain ORI mean, sd, per seed": [r3(gO.mean()), r3(gO.std(ddof=1))] + [r3(x) for x in gO],
            "gain L1 mean, sd, per seed": [r3(gL.mean()), r3(gL.std(ddof=1))] + [r3(x) for x in gL],
            "oracle ML+L1, ML+ORI, L1, ORI": [r3(v(R, k, s).mean()) for s in ("maxlogit+L1|oracle", "maxlogit+ORIENT|oracle",
                                                                             "L1|oracle", "ORIENT|oracle")],
            "L1 top3": r3(v(R, k, "L1|top3").mean()),
            "max abs(energy-maxlogit)": r3(abs(v(R, k, "energy").mean() - v(R, k, "maxlogit").mean())),
        }

# main text: far unknowns only, with the shift kind spelled out and the spread of the gain over seeds
kinds = {"clean": "none", "inT1": "in family", "inT3": "in family", "inT5": "in family", "outT3": "outside family",
         "noto3d": "3D drawing", "twemoji": "other artist", "openmoji": "other artist", "twemoji+inT3": "artist + in family"}
rows = []
for c in conds:
    k = f"far/{c}"
    gg = gain(R, k, "maxlogit+ORIENT")
    rows.append(f"{CN[c]} & {kinds[c]} & {acc(R, k):.2f} & {v(R, k, 'maxlogit').mean():.3f} & {v(R, k, 'knn').mean():.3f} & "
                f"{v(R, k, 'ORIENT').mean():.3f} & {comb(R, k, 'maxlogit+L1')} & {comb(R, k, 'maxlogit+ORIENT')} & "
                f"{g(gg.mean())} $\\pm$ {gg.std(ddof=1):.3f} \\\\")
write_table("main_far", r"""\begin{tabular}{llccccccc}
\toprule
Condition & Shift & Acc. & Max logit & kNN & Leftover (ORI) & ML + L1 & ML + ORIENT & Gain (ORI) \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# other metrics, main far (appendix)
rows = []
for c in ["inT3", "inT5", "outT3", "noto3d", "twemoji"]:
    k = f"far/{c}"
    cells = [f"{v(R, k, s, m).mean():.3f}" for m in ("auroc", "aupr", "fpr95") for s in ("maxlogit", "maxlogit+ORIENT")]
    rows.append(f"{CN[c]} & " + " & ".join(cells) + " \\\\")
write_table("other_metrics", r"""\begin{tabular}{lcccccc}
\toprule
& \multicolumn{2}{c}{Pooled AUROC} & \multicolumn{2}{c}{AUPRC} & \multicolumn{2}{c}{FPR95 ($\downarrow$)} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Condition & ML & ML + ORI & ML & ML + ORI & ML & ML + ORI \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# render choice and oracle (appendix)
rows = []
for c in ["inT3", "inT5", "outT3", "twemoji", "openmoji"]:
    k = f"far/{c}"
    rows.append(f"{CN[c]} & " + " & ".join(f"{v(R, k, s).mean():.3f}" for s in (
        "L1", "L1|top3", "L1|oracle", "ORIENT", "ORIENT|oracle", "maxlogit+L1", "maxlogit+L1|oracle", "maxlogit+ORIENT",
        "maxlogit+ORIENT|oracle")) + " \\\\")
write_table("render_choice", r"""\begin{tabular}{lccccccccc}
\toprule
& \multicolumn{3}{c}{L1} & \multicolumn{2}{c}{ORIENT} & \multicolumn{2}{c}{ML + L1} & \multicolumn{2}{c}{ML + ORIENT} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
Condition & top-1 & top-3 & oracle & top-1 & oracle & top-1 & oracle & top-1 & oracle \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# family sweep (appendix)
rows = []
for run, cs in (("main", ["inT3", "outT3", "twemoji"]), ("beyond", ["inT7", "inT9"])):
    Rr = L(run)
    for c in cs:
        k = f"far/{c}"
        vals = [v(Rr, k, "L1" if fam == 3 else f"L1|fam{fam}").mean() for fam in range(4)]
        valo = [v(Rr, k, "ORIENT" if fam == 3 else f"ORIENT|fam{fam}").mean() for fam in range(4)]
        rows.append(f"\\texttt{{{run}}} & {CN[c]} & " + " & ".join(f"{x:.3f}" for x in vals) + " & "
                    + " & ".join(f"{x:.3f}" for x in valo) + " \\\\")
        FACTS[f"family {run} {c} L1"] = [r3(x) for x in vals]
        FACTS[f"family {run} {c} ORIENT"] = [r3(x) for x in valo]
        FACTS[f"family {run} {c} L1 fam3-fam0"] = r3(vals[3] - vals[0])
write_table("family", r"""\begin{tabular}{llcccccccc}
\toprule
& & \multicolumn{4}{c}{L1} & \multicolumn{4}{c}{ORIENT} \\
\cmidrule(lr){3-6}\cmidrule(lr){7-10}
Config & Condition & 0 & 1 & 2 & 3 & 0 & 1 & 2 & 3 \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- robustness
rows = []
cs = ["inT3", "inT5", "outT3", "noto3d", "twemoji", "openmoji"]
for j, (run, lab) in enumerate((("strong_aug", "strong\\_aug"), ("no_jitter", "no\\_jitter"), ("lab", "lab"))):
    Rr = L(run)
    for i, c in enumerate(cs):
        k = f"far/{c}"
        first = rf"\multirow{{{len(cs)}}}{{*}}{{\texttt{{{lab}}}}}" if i == 0 else ""
        rows.append(f"{first} & {CN[c]} & {acc(Rr, k):.2f} & {v(Rr, k, 'maxlogit').mean():.3f} & {v(Rr, k, 'knn').mean():.3f} & "
                    f"{comb(Rr, k, 'maxlogit+L1')} & {comb(Rr, k, 'maxlogit+ORIENT')} \\\\")
        FACTS[f"{run} far/{c}"] = {"acc": round(acc(Rr, k), 2), "maxlogit": r3(v(Rr, k, "maxlogit").mean()),
                                   "knn": r3(v(Rr, k, "knn").mean()), "gain L1": r3(gain(Rr, k, "maxlogit+L1").mean()),
                                   "gain ORI": r3(gain(Rr, k, "maxlogit+ORIENT").mean())}
    if j < 2:
        rows.append(r"\midrule")
write_table("robust", r"""\begin{tabular}{llccccc}
\toprule
Config & Condition & Acc. & Max logit & kNN & ML + L1 & ML + ORIENT \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# scores the review asked about, over all nine configurations
for run in CONFIGS:
    Rr = L(run)
    ks = list(Rr["0"].keys())
    FACTS[f"{run} max |MSP-ML|, |energy-ML| over conditions"] = [
        r3(max(abs(v(Rr, k, "msp").mean() - v(Rr, k, "maxlogit").mean()) for k in ks)),
        r3(max(abs(v(Rr, k, "energy").mean() - v(Rr, k, "maxlogit").mean()) for k in ks))]
    inf = [k for k in ks if "/inT" in k and k.split("/")[1] not in ("inT1",)]
    FACTS[f"{run} kNN-ML, in-family far"] = {k: r3(v(Rr, k, "knn").mean() - v(Rr, k, "maxlogit").mean())
                                             for k in inf if k.startswith("far")}

# ---------------------------------------------------------------- beyond the training range
rows = []
plan = (("beyond", "wide", ["inT5", "inT7", "inT9", "outT3", "noto3d", "twemoji", "twemoji+inT7"]),
        ("beyond_narrow", "old", ["inT5", "inT7", "inT9"]), ("beyond_mild", "wide", ["inT5", "inT7", "inT9"]))
for j, (run, bounds, cs) in enumerate(plan):
    Rr = L(run)
    clf = "mild" if run == "beyond_mild" else "strong"
    for i, c in enumerate(cs):
        k, kn = f"far/{c}", f"near/{c}"
        first = rf"\multirow{{{len(cs)}}}{{*}}{{\shortstack[l]{{{clf} aug.\\ {bounds} bounds}}}}" if i == 0 else ""
        rows.append(f"{first} & {CN[c]} & {acc(Rr, k):.2f} & {v(Rr, k, 'maxlogit').mean():.3f} & {v(Rr, k, 'knn').mean():.3f} & "
                    f"{comb(Rr, k, 'maxlogit+L1')} & {comb(Rr, k, 'maxlogit+ORIENT')} & {v(Rr, kn, 'maxlogit').mean():.3f} & "
                    f"{comb(Rr, kn, 'maxlogit+ORIENT')} \\\\")
        for kk in (k, kn):
            FACTS[f"{run} {kk}"] = {"acc": round(acc(Rr, kk), 2), "maxlogit": r3(v(Rr, kk, "maxlogit").mean()),
                                    "knn": r3(v(Rr, kk, "knn").mean()), "ML+ORI": r3(v(Rr, kk, "maxlogit+ORIENT").mean()),
                                    "ORI alone": r3(v(Rr, kk, "ORIENT").mean()),
                                    "gain ORI": r3(gain(Rr, kk, "maxlogit+ORIENT").mean()),
                                    "gain L1": r3(gain(Rr, kk, "maxlogit+L1").mean()),
                                    "seeds ORI > ML": int((gain(Rr, kk, "maxlogit+ORIENT") > 0).sum())}
    if j < 2:
        rows.append(r"\midrule")
write_table("beyond", r"""\begin{tabular}{llccccccc}
\toprule
& & \multicolumn{5}{c}{Far unknowns} & \multicolumn{2}{c}{Near unknowns} \\
\cmidrule(lr){3-7}\cmidrule(lr){8-9}
Classifier, fit bounds & Condition & Acc. & Max logit & kNN & ML + L1 & ML + ORIENT & Max logit & ML + ORIENT \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
Rb, Rn = L("beyond"), L("beyond_narrow")
FACTS["narrow vs wide, out-of-family, max |diff| of ML+ORI WIN"] = r3(max(
    abs(v(Rb, f"{kd}/{c}", "maxlogit+ORIENT").mean() - v(Rn, f"{kd}/{c}", "maxlogit+ORIENT").mean())
    for c in ["outT3", "noto3d", "twemoji", "twemoji+inT7"] for kd in ("far", "near")))

# gain figure
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.85), sharey=True)
sev = [5, 7, 9]
for ax, kind in zip(axes, ("far", "near")):
    ax.axvspan(6, 9.6, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.6)
    for run, lab, col, ls in (("beyond", "strong aug., wide bounds", C[0], "-"), ("beyond_narrow", "strong aug., old bounds", C[1], "-"),
                              ("beyond_mild", "mild aug., wide bounds", C[2], "--")):
        Rr = L(run)
        gg = np.array([gain(Rr, f"{kind}/inT{s}", "maxlogit+ORIENT") for s in sev])        # severity x seed
        for j in range(gg.shape[1]):
            ax.scatter(sev, gg[:, j], s=6, color=col, alpha=0.4, lw=0, zorder=2)
        ax.plot(sev, gg.mean(1), color=col, ls=ls, marker="o", ms=3, label=lab, zorder=3)
    ax.set_xticks(sev)
    ax.set_xlim(4.6, 9.4)
    ax.set_xlabel("in-family severity")
    ax.set_title(f"{kind} unknowns", loc="left")
    ax.text(7.8, 0.103, "past training range", ha="center", va="top", fontsize=7, color=MUTED)
axes[0].set_ylabel("WIN gain of ML + ORIENT")
axes[0].set_ylim(-0.02, 0.105)
axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.savefig(FIG / "gain_beyond.pdf")
plt.close(fig)

# ---------------------------------------------------------------- kNN combination (needs score dumps)
def board_z(x, obj):
    out = np.zeros_like(x)
    for i in range(len(x)):
        m = obj[i]
        out[i][m] = (x[i][m] - x[i][m].mean()) / (x[i][m].std() + 1e-8)
    return out


def winf(score, unk, obj):
    w = []
    for i in range(len(score)):
        y = unk[i][obj[i]]
        if 0 < y.sum() < len(y):
            w.append(roc_auc_score(y, score[i][obj[i]]))
    return float(np.mean(w))


def ckpt(run, seed):
    import torch
    return torch.load(RUNS / BF / run / f"ckpt_seed{seed}.pt", map_location="cpu", weights_only=False)


rows, spreads = [], []
for run, cs in (("main", ["inT3", "inT5", "outT3", "noto3d", "twemoji"]), ("beyond", ["inT7", "inT9", "outT3"])):
    Z = {s: ckpt(run, s)["ZS"] for s in (0, 1, 2)}
    for c in cs:
        res = []
        for s in (0, 1, 2):
            d = dict(np.load(RUNS / BF / run / "scores" / f"seed{s}_far_{c}.npz"))
            u, o = d["unk"], d["obj"]
            vz = lambda k: (d[k] - Z[s][k][0]) / Z[s][k][1]
            bz = lambda k: board_z(d[k], o)
            kn = o & ~u
            res.append([winf(d["knn"], u, o), winf(vz("maxlogit") + vz("ORIENT"), u, o), winf(vz("knn") + vz("ORIENT"), u, o),
                        winf(bz("maxlogit") + bz("ORIENT"), u, o), winf(bz("knn") + bz("ORIENT"), u, o),
                        float(vz("knn")[kn].std() / vz("ORIENT")[kn].std())])
        m = np.mean(res, 0)
        if c != "clean":
            spreads.append(round(float(m[5]), 1))
        rows.append(f"\\texttt{{{run}}} & {CN[c]} & " + " & ".join(f"{x:.3f}" for x in m[:5]) + f" & {m[5]:.0f} \\\\")
        FACTS[f"knn table {run} {c}: kNN, ML+ORI, kNN+ORI, board-z ML+ORI, board-z kNN+ORI, spread"] = [r3(x) for x in m]
write_table("knn", r"""\begin{tabular}{llcccccc}
\toprule
& & & \multicolumn{2}{c}{Clean-validation $z$} & \multicolumn{2}{c}{Per-board $z$} & \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Config & Condition & kNN & ML + ORI & kNN + ORI & ML + ORI & kNN + ORI & Spread \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
FACTS["knn spread range"] = [min(spreads), max(spreads)]

# ---------------------------------------------------------------- board-level alarms
rows = []
miss = []
for run, cs in (("main", ["clean", "inT3", "inT5", "outT3", "twemoji"]), ("beyond", ["inT5", "inT7", "outT3"])):
    Rr = L(run)
    for c in cs:
        k = f"far/{c}"
        cells = [f"{v(Rr, k, s, 'board_miss5').mean():.2f} ({v(Rr, k, s, 'board_auroc').mean():.3f})"
                 for s in ("maxlogit", "knn", "ORIENT", "maxlogit+ORIENT")]
        rows.append(f"\\texttt{{{run}}} & {CN[c]} & " + " & ".join(cells) + " \\\\")
        FACTS[f"alarm {run} {c}: miss5 ML, kNN, ORI, ML+ORI"] = [r3(v(Rr, k, s, "board_miss5").mean())
                                                                for s in ("maxlogit", "knn", "ORIENT", "maxlogit+ORIENT")]
        FACTS[f"alarm {run} {c} WIN ML+ORI"] = r3(v(Rr, k, "maxlogit+ORIENT").mean())
        if run == "main" and c in ("inT3", "inT5", "twemoji"):
            miss += [v(Rr, k, s, "board_miss5").mean() for s in ("maxlogit", "knn", "ORIENT", "maxlogit+ORIENT")]
write_table("alarm", r"""\begin{tabular}{llcccc}
\toprule
Config & Condition & Max logit & kNN & ORIENT & ML + ORIENT \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
FACTS["alarm main in-family + Twemoji: min, max missed"] = [round(min(miss), 2), round(max(miss), 2)]

# ---------------------------------------------------------------- scene twins (seeds 3-5, frozen test)
TWM = ("clean_val", "same_shift", "random_T", "selfnorm", "twin_fit", "twin_true")


def tw(run):
    return json.loads((RUNS / "twins/test" / run / "results.json").read_text())["seeds"]


def twv(S, key, meth, met, cells="pred/maxlogit"):
    return np.array([S[s][key][cells][meth][met] for s in sorted(S)])


rows = []
for j, (run, cfg, cs) in enumerate((("twin_main", "main", ["clean", "inT3", "inT5", "outT3"]),
                                     ("twin_beyond", "beyond", ["inT5", "inT7", "inT9", "outT3"]))):
    S = tw(run)
    for i, c in enumerate(cs):
        k = f"far/{c}"
        a = np.mean([S[s][k]["_acc"] for s in S])
        has_true = "twin_true" in S["3"][k]["pred/maxlogit"]
        cell = lambda m: f"{twv(S, k, m, 'false_alarm').mean():.2f} / {twv(S, k, m, 'miss').mean():.2f}"
        flag = np.mean([S[s][k]["_check"]["flag_neg"] for s in S])
        if i == 0:
            rows.append(rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{{'mild augmentation' if cfg == 'main' else 'strong augmentation, wide bounds'} (\texttt{{{cfg}}})}}}} \\")
        true_miss = f"{twv(S, k, 'twin_true', 'miss').mean():.2f}" if has_true else "--"
        rows.append(f"{CN[c]} & {a:.2f} & {cell('same_shift')} & {cell('random_T')} & {cell('twin_fit')} & "
                    f"{true_miss} & {twv(S, k, 'random_T', 'auroc').mean():.3f} & {twv(S, k, 'twin_fit', 'auroc').mean():.3f} & "
                    f"{flag:.2f} \\\\")
        for kd in ("far", "near"):
            kk = f"{kd}/{c}"
            FACTS[f"twins {cfg} {kk}"] = {
                m: {met: [r3(twv(S, kk, m, met).mean())] + [r3(x) for x in twv(S, kk, m, met)]
                    for met in ("false_alarm", "miss", "auroc", "miss_at_5fa")}
                for m in TWM if m in S["3"][kk]["pred/maxlogit"]}
            FACTS[f"twins {cfg} {kk}"]["check flagged neg, pos"] = [r3(np.mean([S[s][kk]["_check"][q] for s in S]))
                                                                    for q in ("flag_neg", "flag_pos")]
            FACTS[f"twins {cfg} {kk}"]["acc"] = round(float(np.mean([S[s][kk]["_acc"] for s in S])), 2)
    if j == 0:
        rows.append(r"\midrule")
write_table("twins", r"""\begin{tabular}{@{}lcccccccc@{}}
\toprule
& & \multicolumn{3}{c}{False alarms / missed boards} & Missed & \multicolumn{2}{c}{Board AUROC} & \\
\cmidrule(lr){3-5}\cmidrule(lr){7-8}
Condition & Acc. & Same shift & Random $T$ & Twins & Twins, true $T$ & Random $T$ & Twins & Flagged \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
fa = [FACTS[f"twins {c} far/{s}"]["twin_fit"]["false_alarm"][0] for c, s in (("main", "inT3"), ("beyond", "inT7"))]
FACTS["twins bar 1: mean false alarms main inT3, beyond inT7"] = r3(np.mean(fa))
for run, cfg, c in (("twin_main", "main", "inT3"), ("twin_beyond", "beyond", "inT7")):
    S, k = tw(run), f"far/{c}"   # from the unrounded results, not from the rounded facts above
    d_miss = twv(S, k, "random_T", "miss") - twv(S, k, "twin_fit", "miss")
    d_auc = twv(S, k, "twin_fit", "auroc") - twv(S, k, "random_T", "auroc")
    FACTS[f"twins bar 2: drop in misses {cfg} {c}, mean and per seed"] = [r3(d_miss.mean())] + [r3(x) for x in d_miss]
    FACTS[f"twins bar 3: AUROC gain {cfg} {c}, mean and per seed"] = [r3(d_auc.mean())] + [r3(x) for x in d_auc]
    kn = lambda m, met: r3(twv(S, k, m, met, cells="pred/knn").mean())
    FACTS[f"twins with kNN {cfg} {c}: false alarms, misses random T, misses twins, AUROC random T, AUROC twins"] = [
        kn("twin_fit", "false_alarm"), kn("random_T", "miss"), kn("twin_fit", "miss"), kn("random_T", "auroc"),
        kn("twin_fit", "auroc")]
for run in ("twin_main", "twin_beyond"):
    done = [l for l in (RUNS / "twins/test" / run / "run_log.txt").read_text().splitlines() if l.strip().endswith("done")]
    FACTS[f"twins {run}: minutes for the run"] = round(int(done[-1].split("]")[0].strip("[ s")) / 60)
chk = [FACTS[f"twins {cfg} {kd}/{c}"]["check flagged neg, pos"] for cfg, cs in (("main", ["clean", "inT3", "inT5"]),
       ("beyond", ["inT5", "inT7", "inT9"])) for c in cs for kd in ("far", "near")]
FACTS["twins check: flagged on clean and inT, mean over boards with and without unknowns"] = r3(np.mean(chk))

# ---------------------------------------------------------------- two styles
rows = []
cs = ["twemoji", "openmoji", "noto3d", "outT3", "inT5"]
for j, (run, lab) in enumerate((("strong_aug", "Noto"), ("style_nt", "Noto + Twemoji"), ("style_no", "Noto + OpenMoji"))):
    Rr = L(run)
    for i, c in enumerate(cs):
        k = f"far/{c}"
        first = rf"\multirow{{{len(cs)}}}{{*}}{{{lab}}}" if i == 0 else ""
        rows.append(f"{first} & {CN[c]} & {acc(Rr, k):.2f} & {v(Rr, k, 'maxlogit').mean():.3f} & {v(Rr, k, 'knn').mean():.3f} & "
                    f"{comb(Rr, k, 'maxlogit+L1')} & {comb(Rr, k, 'maxlogit+ORIENT')} \\\\")
        FACTS[f"style {lab} far/{c}"] = {"acc": round(acc(Rr, k), 2), "maxlogit": r3(v(Rr, k, "maxlogit").mean()),
                                         "gain ORI": r3(gain(Rr, k, "maxlogit+ORIENT").mean()),
                                         "gain L1": r3(gain(Rr, k, "maxlogit+L1").mean())}
    if j < 2:
        rows.append(r"\midrule")
write_table("style", r"""\begin{tabular}{llccccc}
\toprule
Trained / rendered styles & Condition & Acc. & Max logit & kNN & ML + L1 & ML + ORIENT \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- real photos (re-scored with the blur-fix checkpoints)
rows, ml_photo = [], []
for j, (d, clf) in enumerate((("blurfix/photo_scores", "strong aug."), ("blurfix/photo_scores_mild", "mild aug."))):
    for rnd in ("A", "B"):
        P = json.loads((RUNS / d / rnd / "photo_results.json").read_text())
        for kind in ("far", "near"):
            r = P[f"{kind}/photo"]
            rows.append(f"{clf} & {rnd} & {kind} & {r['_acc']:.3f} & {r['maxlogit']['win']:.3f} & {r['knn']['win']:.3f} & "
                        f"{r['ORIENT']['win']:.3f} & {r['maxlogit+L1']['win']:.3f} & {r['maxlogit+ORIENT']['win']:.3f} & "
                        f"{r['maxlogit']['board_auroc']:.3f} & {r['maxlogit+ORIENT']['board_auroc']:.3f} \\\\")
            dg = P[f"{kind}/digital"]
            FACTS[f"photo {clf} {rnd} {kind} digital acc, ml WIN"] = [r3(dg["_acc"]), r3(dg["maxlogit"]["win"])]
            FACTS[f"photo {clf} {rnd} {kind}: acc, ML, ML+ORI, ML+ORI-ML, board ML, board ML+ORI"] = [
                r3(r["_acc"]), r3(r["maxlogit"]["win"]), r3(r["maxlogit+ORIENT"]["win"]),
                r3(r["maxlogit+ORIENT"]["win"] - r["maxlogit"]["win"]), r3(r["maxlogit"]["board_auroc"]),
                r3(r["maxlogit+ORIENT"]["board_auroc"])]
            if clf == "strong aug.":
                ml_photo.append(r["maxlogit"]["win"])
    if j == 0:
        rows.append(r"\midrule")
FACTS["photo strong aug. lowest max logit WIN"] = r3(min(ml_photo))
write_table("photo", r"""\begin{tabular}{lllcccccccc}
\toprule
& & & & \multicolumn{5}{c}{WIN} & \multicolumn{2}{c}{Board AUROC} \\
\cmidrule(lr){5-9}\cmidrule(lr){10-11}
Classifier & Round & Unknowns & Acc. & Max logit & kNN & ORIENT & ML + L1 & ML + ORI & ML & ML + ORI \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- figures from the saved boards
dm = {c: dict(np.load(RUNS / BF / "main/scores" / f"seed0_far_{c}.npz")) for c in
      ["clean", "inT1", "inT3", "inT5", "outT3", "noto3d", "twemoji", "openmoji"]}
db = {c: dict(np.load(RUNS / BF / "beyond/scores" / f"seed0_far_{c}.npz")) for c in ["inT7", "inT9"]}
assert (dm["clean"]["prog"] == db["inT9"]["prog"]).all(), "main and beyond boards differ"
unk0 = dm["clean"]["unk"][:24]
bi = int(np.argmax([(u.sum() >= 3) * 10 - abs(u.sum() - 3) for u in unk0]))
order = [("clean", dm), ("inT3", dm), ("inT5", dm), ("inT7", db), ("inT9", db), ("outT3", dm), ("noto3d", dm),
         ("twemoji", dm), ("openmoji", dm)]
fig, axes = plt.subplots(1, 9, figsize=(5.6, 0.9))
for ax, (c, src) in zip(axes.flat, order):
    im = src[c]["img"][bi]
    ax.imshow(im)
    cs_ = im.shape[0] // 6
    for gy, gx in zip(*np.where(src[c]["unk"][bi])):
        ax.add_patch(plt.Rectangle((gx * cs_ - .5, gy * cs_ - .5), cs_, cs_, fill=False, ec="#00e5ff", lw=0.9))
    ax.set_title(CN[c], fontsize=7, pad=2)
    ax.axis("off")
fig.subplots_adjust(wspace=0.06)
fig.savefig(FIG / "conditions.pdf")
plt.close(fig)
FACTS["condition figure board"] = bi

# failure gallery: the same four cases as emoji_osr/analyse_scores.py --gallery, laid out for the page
sys.path.insert(0, str(ROOT / "emoji_osr"))
import analyse_scores as A                                          # noqa: E402  (helpers only; nothing runs on import)
run = RUNS / BF / "main"
pool = json.loads((ROOT / "emoji_data/meta/pool.json").read_text())
known = A.zs(str(run), 0)["known"]
cp_of = lambda c: None if c <= 0 else pool[known[c - 1]]["cp"]
nm = lambda c: "empty" if c <= 0 else pool[known[c - 1]]["name"]
rk = lambda d, k, i, gy, gx: A.rank_in_board(d[k], d["obj"], i, gy, gx)


def pick(cond, test):
    d = A.load(str(run), 0, "far", cond)
    best = None
    for i in range(len(d["img"])):
        for gy, gx in zip(*np.where(d["obj"][i])):
            sc = test(d, i, gy, gx)
            if sc is not None and (best is None or sc > best[0]):
                best = (sc, i, gy, gx)
    return None if best is None else (d, cond) + best[1:]


cases = [("caught: missed by max logit", pick("inT5", lambda d, i, gy, gx: (rk(d, "maxlogit", i, gy, gx)[0] - rk(d, "ORIENT", i, gy, gx)[0])
          if d["unk"][i, gy, gx] and rk(d, "ORIENT", i, gy, gx)[0] == 1 else None))]
for c in ["clean", "inT1", "inT3", "noto3d", "outT3", "inT5", "twemoji"]:
    r = pick(c, lambda d, i, gy, gx: rk(d, "ORIENT", i, gy, gx)[0] if d["unk"][i, gy, gx] and d["cls"][i, gy, gx] == 0 else None)
    if r:
        cases.append(("missed: predicted as empty", r))
        break
cases.append(("false alarm: misclassified", pick("inT5", lambda d, i, gy, gx: -rk(d, "ORIENT", i, gy, gx)[0]
              if (not d["unk"][i, gy, gx]) and d["cls"][i, gy, gx] != d["true_cls"][i, gy, gx] else None)))
cases.append(("false alarm: other artist", pick("twemoji", lambda d, i, gy, gx: -rk(d, "ORIENT", i, gy, gx)[0]
              if (not d["unk"][i, gy, gx]) and d["cls"][i, gy, gx] == d["true_cls"][i, gy, gx] else None)))
fig, axes = plt.subplots(2, 6, figsize=(5.6, 2.45), gridspec_kw=dict(width_ratios=[1.35, 0.8, 0.8] * 2))
for n, (title, (d, cond, i, gy, gx)) in enumerate(cases):
    ax = axes[n // 2, 3 * (n % 2):3 * (n % 2) + 3]
    img, cs_ = d["img"][i], d["img"][i].shape[0] // 6
    ax[0].imshow(img)
    ax[0].add_patch(plt.Rectangle((gx * cs_ - .5, gy * cs_ - .5), cs_, cs_, fill=False, ec="#ff00ff", lw=1.1))
    for uy, ux in zip(*np.where(d["unk"][i])):
        if (uy, ux) != (gy, gx):
            ax[0].add_patch(plt.Rectangle((ux * cs_ - .5, uy * cs_ - .5), cs_, cs_, fill=False, ec="#00e5ff", lw=0.7))
    ax[0].set_title(f"{title} ({CN[cond]})", fontsize=7, loc="left")
    ax[1].imshow(img[gy * cs_:(gy + 1) * cs_, gx * cs_:(gx + 1) * cs_])
    ax[1].set_title("cell", fontsize=7)
    ax[2].imshow(A.sprite_on_hole(cp_of(int(d["cls"][i, gy, gx]))))
    ax[2].set_title("render", fontsize=7)
    ml, ori = rk(d, "maxlogit", i, gy, gx), rk(d, "ORIENT", i, gy, gx)
    ax[1].text(1.06, -0.08, f"rank by max logit {ml[0]}/{ml[1]}\nrank by leftover {ori[0]}/{ori[1]}", transform=ax[1].transAxes,
               ha="center", va="top", fontsize=6.5, color=MUTED, linespacing=1.15)
    obj_name = pool[int(d["prog"][i, gy, gx])]["name"] if d["prog"][i, gy, gx] >= 0 else "empty"
    FACTS[f"gallery {title}"] = dict(cond=cond, board=int(i), cell=[int(gy), int(gx)], maxlogit_rank=ml, orient_rank=ori,
                                     unknown=bool(d["unk"][i, gy, gx]), object=obj_name, predicted=nm(int(d["cls"][i, gy, gx])))
    for a_ in ax:
        a_.axis("off")
fig.subplots_adjust(wspace=0.08, hspace=0.62)
fig.savefig(FIG / "gallery.pdf")
plt.close(fig)

# photo figure: a masked round-B photo, its straightened board, and the image that was shown
B = np.load(RUNS / "photo_boards" / "boards.npz")
pb = 3
from PIL import Image  # noqa: E402
ph = Image.open(RUNS / "photos" / "B" / f"B_board_{pb:02d}.jpg")
ph.thumbnail((900, 900))
rect = Image.open(next((RUNS / "blurfix/photo_scores" / "B" / "rectified").glob(f"B_board_{pb:02d}_b{pb:02d}.png")))
fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.1), gridspec_kw=dict(width_ratios=[0.75, 1, 1]))
for ax, im, t in zip(axes, [ph, rect, B["img"][pb]], ["photo (round B, masked)", "straightened, 192 px", "image shown on screen"]):
    ax.imshow(im)
    ax.set_title(t, fontsize=8)
    ax.axis("off")
for gy, gx in zip(*np.where(B["unk"][pb])):
    for ax in axes[1:]:
        ax.add_patch(plt.Rectangle((gx * 32 - .5, gy * 32 - .5), 32, 32, fill=False, ec="#00e5ff", lw=0.9))
fig.savefig(FIG / "photo.pdf", dpi=200)
plt.close(fig)
FACTS["photo figure board kind"] = str(B["kind"][pb])

# ---------------------------------------------------------------- patch-model baseline and the bar fixed in advance
def rgbv(run, key, score):
    P = json.loads((RUNS / BF / run / "patch_rgb_check.json").read_text())
    return np.array([P[key][s][score] for s in sorted(P[key])])


WITHL = {"maxlogit+L1": "ML+L1", "maxlogit+ORIENT": "ML+ORI", "maxlogit+patch8+L1": "ML+P+L1",
         "maxlogit+patch8+ORIENT": "ML+P+ORI"}
WITHL1 = ["maxlogit+L1", "maxlogit+patch8+L1"]
NOLEFT = {"maxlogit": "ML", "knn": "kNN", "maxlogit+knn": "ML+kNN", "patch8": "P", "patchA8": "P (aug.)",
          "maxlogit+patch8": "ML+P", "maxlogit+patchA8": "ML+P (aug.)"}
rows = []
passes, passes_l1, n_cond = [], [], 0
plan = (("main", "mild augmentation (\\texttt{main})", ["inT3", "inT5", "outT3", "noto3d", "twemoji", "openmoji"]),
        ("beyond", "strong augmentation, wide bounds (\\texttt{beyond})", ["inT5", "inT7", "inT9", "outT3", "noto3d", "twemoji"]))
for j, (run, lab, cs) in enumerate(plan):
    Rr = L(run)
    for i, c in enumerate(cs):
        k = f"far/{c}"
        best = max(NOLEFT, key=lambda sc: v(Rr, k, sc).mean())
        bw = max(WITHL, key=lambda sc: v(Rr, k, sc).mean())
        bl = max(WITHL1, key=lambda sc: v(Rr, k, sc).mean())
        delta, dl1 = v(Rr, k, bw) - v(Rr, k, best), v(Rr, k, bl) - v(Rr, k, best)
        n_cond += 1
        if delta.mean() >= 0.02:
            passes.append((run, c, r3(delta.mean()), [r3(x) for x in delta]))
        if dl1.mean() >= 0.02:
            passes_l1.append((run, c, r3(dl1.mean())))
        if i == 0:
            rows.append(rf"\multicolumn{{10}}{{@{{}}l}}{{\emph{{{lab}}}}} \\")
        rows.append(f"{CN[c]} & {v(Rr, k, 'maxlogit').mean():.3f} & {v(Rr, k, 'patch8').mean():.3f} & "
                    f"{v(Rr, k, 'maxlogit+patch8').mean():.3f} & {comb(Rr, k, 'maxlogit+patch8+L1', 'maxlogit+patch8')} & "
                    f"{comb(Rr, k, 'maxlogit+patch8+ORIENT', 'maxlogit+patch8')} & "
                    f"{NOLEFT[best]} {v(Rr, k, best).mean():.3f} & {WITHL[bw]} {v(Rr, k, bw).mean():.3f} & "
                    f"{g(delta.mean())} & {g(dl1.mean())} \\\\")
        for kd in ("far", "near"):
            kk = f"{kd}/{c}"
            b2 = max(NOLEFT, key=lambda sc: v(Rr, kk, sc).mean())
            bw2 = max(WITHL, key=lambda sc: v(Rr, kk, sc).mean())
            gp = v(Rr, kk, "maxlogit+patch8+ORIENT") - v(Rr, kk, "maxlogit+patch8")
            gpl = v(Rr, kk, "maxlogit+patch8+L1") - v(Rr, kk, "maxlogit+patch8")
            FACTS[f"patch {run} {kk}"] = {
                "best without leftover": [b2, r3(v(Rr, kk, b2).mean())],
                "best with leftover": [bw2, r3(v(Rr, kk, bw2).mean())],
                "best with minus best without, mean and per seed": [r3(x) for x in
                                                                    [(v(Rr, kk, bw2) - v(Rr, kk, b2)).mean()] + list(v(Rr, kk, bw2) - v(Rr, kk, b2))],
                "gain ORI over ML+patch, mean and per seed": [r3(gp.mean())] + [r3(x) for x in gp],
                "gain L1 over ML+patch, mean and per seed": [r3(gpl.mean())] + [r3(x) for x in gpl],
                "ML, kNN, ML+kNN, patch8, patchA8, ML+patch, ML+patchA, ML+ORI, ML+patch+ORI": [r3(v(Rr, kk, sc).mean()) for sc in (
                    "maxlogit", "knn", "maxlogit+knn", "patch8", "patchA8", "maxlogit+patch8", "maxlogit+patchA8", "maxlogit+ORIENT",
                    "maxlogit+patch8+ORIENT")],
                "acc": round(acc(Rr, kk), 2),
                "patch sweep k=2..32 (LCN)": [r3(v(Rr, kk, f"patch{q}").mean()) for q in (2, 4, 8, 16, 32)],
                "patch sweep k=2..32 (LCN, aug.)": [r3(v(Rr, kk, f"patchA{q}").mean()) for q in (2, 4, 8, 16, 32)],
                "RGB patch k=2..32": [r3(rgbv(run, kk, f"rgb{q}").mean()) for q in (2, 4, 8, 16, 32)],
                "RGB patch aug. k=2..32": [r3(rgbv(run, kk, f"rgbA{q}").mean()) for q in (2, 4, 8, 16, 32)],
                "ML+rgb8, ML+rgb8+ORI": [r3(rgbv(run, kk, "maxlogit+rgb8").mean()), r3(rgbv(run, kk, "maxlogit+rgb8+ORIENT").mean())]}
    if j == 0:
        rows.append(r"\midrule")
write_table("patch", r"""\begin{tabular}{@{}lccccccccc@{}}
\toprule
& & & & \multicolumn{2}{c}{ML + P + leftover} & & & \multicolumn{2}{c}{$\Delta$} \\
\cmidrule(lr){5-6}\cmidrule(lr){9-10}
Condition & ML & P & ML + P & L1 & ORIENT & Best without leftover & Best with leftover & any & L1 only \\
\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
FACTS["stricter bar: conditions, passes (any leftover), passes (L1 only)"] = [n_cond, len(passes), len(passes_l1)]
FACTS["stricter bar passes (any leftover)"] = passes
FACTS["stricter bar passes (L1 only)"] = passes_l1
rgb_all = [FACTS[f"patch {run} {kd}/{c}"][q] for run, _, cs in plan for c in cs for kd in ("far",)
           for q in ("RGB patch k=2..32", "RGB patch aug. k=2..32")]
FACTS["RGB patch: max at k=8, max at any k (far, both runs, plain and aug.)"] = [r3(max(x[2] for x in rgb_all)),
                                                                                 r3(max(max(x) for x in rgb_all))]
lcn_all = [FACTS[f"patch {run} far/{c}"][q] for run, _, cs in plan for c in cs
           for q in ("patch sweep k=2..32 (LCN)", "patch sweep k=2..32 (LCN, aug.)")]
FACTS["LCN patch: max at any k (far, both runs)"] = r3(max(max(x) for x in lcn_all))

# capacity sweep figure
Rm, Rbb = L("main"), L("beyond")
ks = [2, 4, 8, 16, 32]
panels = [(Rm, "main", "far/inT3", "mild, in-$T$ 3"), (Rm, "main", "far/inT5", "mild, in-$T$ 5"),
          (Rm, "main", "far/twemoji", "mild, Twemoji"), (Rbb, "beyond", "far/inT9", "strong, in-$T$ 9")]
fig, axes = plt.subplots(1, 4, figsize=(5.6, 1.85), sharey=True)
for ax, (Rr, rr, k, t) in zip(axes, panels):
    ax.plot(ks, [v(Rr, k, f"patch{q}").mean() for q in ks], color=MUTED, marker="o", ms=2.5, label="patch, as rendered")
    ax.plot(ks, [v(Rr, k, f"patchA{q}").mean() for q in ks], color=C[0], marker="o", ms=2.5, label="patch, augmented")
    ax.plot(ks, [rgbv(rr, k, f"rgb{q}").mean() for q in ks], color=C[2], marker="o", ms=2.5, label="patch, RGB")
    ax.axhline(v(Rr, k, "ORIENT").mean(), color=C[1], ls="--", lw=0.9, label="leftover (ORIENT)")
    ax.axhline(v(Rr, k, "maxlogit").mean(), color=INK, ls=":", lw=0.9, label="max logit")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(q) for q in ks])
    ax.minorticks_off()
    ax.set_title(t, loc="left", fontsize=7.5)
    ax.set_xlabel("components")
axes[0].set_ylabel("WIN, far unknowns")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.1), fontsize=7,
           handlelength=1.6, columnspacing=1.0)
fig.savefig(FIG / "patch_capacity.pdf")
plt.close(fig)

# ---------------------------------------------------------------- what the blur fix changed, and run-to-run noise
# the runs the report's tables quoted before the fix; the patch model was only ever run in the re-runs in kaggle4/
old = {"main": "kaggle/runs/main", "beyond": "kaggle2/runs/beyond"}
for run, op in old.items():
    Rn_, Ro = L(run), json.loads((RUNS / op / "results.json").read_text())
    Rp = json.loads((RUNS / "kaggle4/runs" / run / "results.json").read_text())
    nofit = [abs(v(Rn_, k, s).mean() - v(Ro, k, s).mean()) for k in Ro["0"] if k in Rn_["0"]
             for s in ("maxlogit", "knn")] + [abs(v(Rn_, k, "patch8").mean() - v(Rp, k, "patch8").mean())
                                              for k in Rp["0"] if k in Rn_["0"]]
    fit = {k: r3(gain(Rn_, k, "maxlogit+ORIENT").mean() - gain(Ro, k, "maxlogit+ORIENT").mean()) for k in Ro["0"]}
    FACTS[f"blur fix {run}: max |diff| of fit-free mean WIN (ML, kNN, patch) against the run before the fix"] = r3(max(nofit))
    FACTS[f"blur fix {run}: change of the ML+ORI gain per condition"] = fit
    FACTS[f"blur fix {run}: old gain ORI far"] = {k: r3(gain(Ro, k, "maxlogit+ORIENT").mean()) for k in Ro["0"] if k.startswith("far")}
pre = {**old, "strong_aug": "kaggle/runs/strong_aug",
       "no_jitter": "kaggle/runs/no_jitter", "lab": "kaggle/runs/lab", "beyond_narrow": "kaggle2/runs/beyond_narrow",
       "beyond_mild": "kaggle2/runs/beyond_mild", "style_nt": "kaggle3/runs/style_nt", "style_no": "kaggle3/runs/style_no"}
ff, gch = {}, {}
for run, op in pre.items():
    Rn_, Ro = L(run), json.loads((RUNS / op / "results.json").read_text())
    ks = [k for k in Ro["0"] if k in Rn_["0"]]
    ff[run] = r3(max(abs(v(Rn_, k, s).mean() - v(Ro, k, s).mean()) for k in ks for s in ("maxlogit", "knn")))
    gch[run] = r3(max(abs(gain(Rn_, k, s).mean() - gain(Ro, k, s).mean()) for k in ks for s in ("maxlogit+ORIENT", "maxlogit+L1")))
FACTS["blur fix: max |diff| of mean WIN of max logit and kNN against the runs before the fix, per configuration"] = ff
FACTS["blur fix: max change of the ML+ORI and ML+L1 gains, per configuration"] = gch
sds_in, sds_art = [], []
for run in CONFIGS:
    Rr = L(run)
    for k in Rr["0"]:
        for s in ("maxlogit+ORIENT", "maxlogit+L1"):
            sd = float(gain(Rr, k, s).std(ddof=1))
            if "/inT" in k and "+" not in k.split("/")[1]:
                sds_in.append(sd)
            elif k.split("/")[1] in ("twemoji", "openmoji", "twemoji+inT3", "twemoji+inT7"):
                sds_art.append(sd)
FACTS["sd of the gain over seeds, max: in-family, other artists (all configurations)"] = [r3(max(sds_in)), r3(max(sds_art))]
FACTS["RGB patch far/clean k=2..32 (main)"] = [r3(rgbv("main", "far/clean", f"rgb{q}").mean()) for q in (2, 4, 8, 16, 32)]
outf = [FACTS[f"patch {run} far/{c}"][q][0] for run, cs in (("main", ["outT3", "noto3d", "twemoji", "openmoji"]),
        ("beyond", ["outT3", "noto3d", "twemoji"])) for c in cs
        for q in ("gain ORI over ML+patch, mean and per seed", "gain L1 over ML+patch, mean and per seed")]
FACTS["outside family: gains over ML+patch, min and max"] = [min(outf), max(outf)]
bc = json.loads((RUNS / "blurfix" / "blur_check.json").read_text())
FACTS["blur check: corr fitted vs true blur (main 3, main 5, beyond 5, 7, 9)"] = [
    r3(bc[k]["corr"]) for k in ("main/3/new", "main/5/new", "beyond/5/new", "beyond/7/new", "beyond/9/new")]
FACTS["blur check: mean fitted blur on boards without blur (px)"] = r3(bc["main/0/new"]["mean_fit"])
FACTS["blur check: old start (main, beyond)"] = [r3(bc["main/0/old"]["start"]), r3(bc["beyond/5/old"]["start"])]

# ---------------------------------------------------------------- setup facts
for run in ("main", "lab"):
    log = (RUNS / BF / run / "run_log.txt").read_text().splitlines()
    FACTS[f"split sizes {run}"] = [l.split("| ")[1] for l in log if "known," in l and "| seed" in l]
FACTS["test set seed 0: boards, with unknowns, unknown cells, object cells"] = [
    int(len(dm["clean"]["unk"])), int(dm["clean"]["unk"].any((1, 2)).sum()), int(dm["clean"]["unk"].sum()), int(dm["clean"]["obj"].sum())]
FACTS["test boards with unknowns, seeds 0-2"] = [int(dict(np.load(RUNS / BF / "main/scores" / f"seed{s}_far_clean.npz"))["unk"].any((1, 2)).sum())
                                                 for s in (0, 1, 2)]
FACTS["unknown share of object cells, seeds 0-2"] = r3(np.mean([
    (lambda d: d["unk"].sum() / d["obj"].sum())(dict(np.load(RUNS / BF / "main/scores" / f"seed{s}_far_clean.npz"))) for s in (0, 1, 2)]))
FACTS["photo boards far/near/none, unknown cells"] = [int((B["kind"] == k).sum()) for k in ("far", "near", "none")] + [int(B["unk"].sum())]
rt = {}
for run in CONFIGS:
    last = (RUNS / BF / run / "run_log.txt").read_text().strip().splitlines()[-1]
    rt[run] = int(last.split("]")[0].strip("[ s"))
FACTS["runtime s per configuration (blur-fix runs)"] = rt
FACTS["runtime s range"] = [min(rt.values()), max(rt.values())]
(PAPER / "facts.json").write_text(json.dumps(FACTS, indent=1, ensure_ascii=False))
print("tables:", sorted(p.name for p in TAB.iterdir()))
print("figures:", sorted(p.name for p in FIG.iterdir()))
