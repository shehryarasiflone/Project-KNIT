# Feasibility checks (CPU, before the main pipeline existed)

Run on the raw dataset with numpy/JAX on a CPU. They motivated the design choices; they are not part of
the reported results. Paths inside `common.py` point to the original machine; edit `D` to your data folder.

| Script | Check | Main finding |
|---|---|---|
| `check1.py` | Stitch frequency and co-occurrence | Cross is the best held-out group; real and synthetic label mixes differ a lot (purl 48% real vs 9% synthetic) |
| `check2.py` | Lookalikes and detectability on synthetic renders | Miss and Tuck look alike; renderer error is small for knit and purl, about 10 times higher for holes and transfers |
| `check5.py` (with `tfit.py`) | Coverage of the allowed changes on real photos | Colour removes about 70% of the real-vs-render gap; the rest is texture |
| `check4.py` | Quick predictor on CPU | Real top-1 far below synthetic; the predictor is the weakest part |
| `pipeline.py` (with `pred_nocross.py`) | First end-to-end test with predicted labels | Combining max logit with the leftover beats either alone |

Note: these early checks used the original train/test lists, which leak fabric designs between real
training and test photos. The reported results use the design-level split instead.
