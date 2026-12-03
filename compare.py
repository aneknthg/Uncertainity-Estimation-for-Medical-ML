# compare.py — run after mc_dropout.py and edl.py
from common import *
for name in ["mc_dropout", "edl"]:
    r = np.load(f"results_{name}.npz")
    thr = youden_threshold(r["y_val"], r["p_val"])
    print(f"\n== {name} (val-chosen thr {thr:.3f}) ==")
    print_metrics("TEST @ 0.5", metrics(r["y_test"], r["p_test"], 0.5))
    print_metrics("TEST @ val-chosen", metrics(r["y_test"], r["p_test"], thr))
    for k in [k for k in r.files if k.startswith("unc_")]:
        print(f"  error-detection AUROC [{k[4:]}]: {error_detection_auc(r['y_test'], r['p_test'], thr, r[k]):.3f}")
