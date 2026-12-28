"""Figure 1: the method on one real test board. Rebuilds one board of the far test set (seed 0, in-T 5) from the
seeds, runs the saved seed-0 classifier of the blur-fix `main` run on it, renders the prediction and refits T, and
draws the per-cell scores from that run's saved score dump (so the maps are the ones the results are computed from).
Checks that the rebuilt board equals the saved image and that the recomputed leftover matches the saved one.
Run after make_report.py (it adds its numbers to facts.json).

    python report_tools/make_teaser.py [board]      # from emoji_experiment/; needs the checkpoints and score dumps"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("EMOJI_ROOT", Path(__file__).resolve().parent.parent))
RUNS = Path(os.environ.get("EMOJI_RUNS", ROOT / "emoji_runs"))
PAPER = Path(os.environ.get("EMOJI_PAPER", ROOT / "paper"))
RUN = RUNS / "blurfix/runs/main"
SEED, KIND, COND = 0, "far", "inT5"
BOARD = int(sys.argv[1]) if len(sys.argv) > 1 else 126
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PAPER / "figures" / "teaser.pdf"

src = (ROOT / "emoji_osr/board_osr.py").read_text()
src = src[:src.index("# 7. ALL SEEDS")]
sys.argv = ["board_osr.py", "--config", str(ROOT / "emoji_osr/configs/main.json"), "--out", tempfile.mkdtemp()]
ns = {"__file__": str(ROOT / "emoji_osr/board_osr.py"), "__name__": "board_osr_defs"}
exec(compile(src, "board_osr.py", "exec"), ns)
torch, CFG = ns["torch"], ns["CFG"]
assert CFG["FIT_BLUR_START"] == 1.0, "board_osr.py from before the blur fix"

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

known, near, far = ns["make_split"](SEED)
pte, unk_m = ns["make_programs"](np.random.default_rng(SEED + 200), CFG["N_TEST"], known, far, CFG["POS_FRAC"])
x_all = ns["apply_condition"](COND, pte, SEED * 1000 + 7)        # the whole set: shift parameters are drawn per call
x = x_all[BOARD:BOARD + 1]
d = dict(np.load(RUN / "scores" / f"seed{SEED}_{KIND}_{COND}.npz"))
# images are saved for the first boards only; the prediction and the leftover are checked for every board
diff_img = (float(np.abs(x[0].permute(1, 2, 0).numpy() - d["img"][BOARD].astype(np.float32) / 255).max())
            if BOARD < len(d["img"]) else None)

ck = torch.load(RUN / f"ckpt_seed{SEED}.pt", map_location="cpu", weights_only=False)
assert ck["cfg"].get("FIT_BLUR_START") == 1.0
net = ns["CellNet"](ck["n_cls"])
net.load_state_dict(ck["net"])
net.eval()
lo, _ = ns["logits_feats"](net, x)
cls = lo.argmax(-1)[0]
assert (np.asarray(cls) == d["cls"][BOARD]).all(), "prediction differs from the saved run"
r = ns["to_t"](ns["render_board"](ns["grid_to_prog"](cls, known))[None])
torch.manual_seed(0)
nat = ns["fit_T"](r, x, CFG["MAIN_FAMILY"], CFG["FIT_STEPS"])
with torch.no_grad():
    adj = ns["T_natural"](nat, r, CFG["MAIN_FAMILY"]).clamp(0, 1)
    ori = ns["distances"](adj, x)["ORIENT"][0].numpy()
corr_ori = float(np.corrcoef(ori.ravel(), d["ORIENT"][BOARD].ravel())[0, 1])

obj, unk = d["obj"][BOARD], d["unk"][BOARD]
pool = json.loads((ROOT / "emoji_data/meta/pool.json").read_text())
G = 6
C = x.shape[-1] // G


def rank(score, gy, gx):
    vals = score[obj]
    return int((vals > score[gy, gx]).sum() + 1), int(obj.sum())


name = lambda c: "empty" if c == 0 else pool[known[c - 1]]["name"]
ml_map = np.where(obj, d["maxlogit"][BOARD], np.nan)
or_map = np.where(obj, d["ORIENT"][BOARD], np.nan)

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 7.6, "pdf.fonttype": 42})
fig, axes = plt.subplots(1, 5, figsize=(5.6, 1.5))
show = lambda t: t[0].permute(1, 2, 0).numpy()
panels = [(show(x), "(a) test board"), (show(r), "(b) prediction"), (show(adj), "(c) fitted render")]
for ax, (im, t) in zip(axes[:3], panels):
    ax.imshow(im)
    ax.set_title(t, pad=3)
for ax, (m, t) in zip(axes[3:], [(ml_map, "(d) max logit"), (or_map, "(e) leftover")]):
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("#d9d9d9")
    ax.imshow(m, cmap=cm)
    ax.set_title(t, pad=3)
for i, ax in enumerate(axes):
    sc, off = (C, -0.5) if i < 3 else (1, -0.5)
    for gy, gx in zip(*np.where(unk)):
        ax.add_patch(plt.Rectangle((gx * sc + off, gy * sc + off), sc, sc, fill=False, ec="#00e5ff", lw=1.2))
    ax.axis("off")
fig.subplots_adjust(wspace=0.1)
fig.savefig(OUT, bbox_inches="tight")

unknowns = []
for gy, gx in zip(*np.where(unk)):
    unknowns.append(dict(cell=[int(gy), int(gx)], object=pool[int(d["prog"][BOARD, gy, gx])]["name"],
                         predicted=name(int(d["cls"][BOARD, gy, gx])),
                         rank_maxlogit=rank(d["maxlogit"][BOARD], gy, gx), rank_orient=rank(d["ORIENT"][BOARD], gy, gx)))
top = np.unravel_index(np.argmax(np.where(obj, d["ORIENT"][BOARD], -np.inf)), obj.shape)
teaser = dict(board=BOARD, cond=COND, n_obj=int(obj.sum()), n_unk=int(unk.sum()), unknowns=unknowns,
              known_misclassified=int(((d["cls"][BOARD] != d["true_cls"][BOARD]) & obj & ~unk).sum()),
              top_orient_cell_is_unknown=bool(unk[top]),
              rebuilt_image_max_abs_diff=None if diff_img is None else round(diff_img, 5), recomputed_orient_corr_with_saved=round(corr_ori, 4))
print(json.dumps(teaser))
if OUT == PAPER / "figures" / "teaser.pdf":
    facts = json.loads((PAPER / "facts.json").read_text())
    facts["teaser"] = teaser
    (PAPER / "facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
