"""Preregistered thresholds, separate from the descriptive T_test and T_train."""
import pandas as pd


def strict_scores(history, curve=()):
    h = pd.DataFrame(history).set_index("step").sort_index()
    result = {}
    if 3300 in h.index:
        # Step 3300 is in every (t, t + 3000] with 300 <= t <= 1500.
        result["acc_3300"] = h.at[3300, "test_acc"]
        if result["acc_3300"] >= .05 or h.at[3300,"test_loss"] <= 1:
            result["plateau_possible"] = False
    if 20000 in h.index:
        target = h.loc[5000:20000]
        passed = target[(target.test_acc >= .995) & (target.test_loss <= 1e-5)]
        result["strict_test"] = passed.index.min()
        result["strict_generalized"] = not passed.empty
    if "train_loss" in h and "train_acc" in h and 4500 in h.index:
        train = h.loc[300:1500]
        hits = train[(train.train_acc == 1) & (train.train_loss <= 1e-5)]
        result["strict_train"] = hits.index.min()
        def plateau(t):
            window = h[(h.index > t) & (h.index <= t+3000)]
            return (window.test_acc < .05).all() and (window.test_loss > 1).all()
        result["plateau_possible"] = any(plateau(t) for t in hits.index)
    if len(curve):
        c = pd.DataFrame(curve).set_index("step").sort_index()
        window = c.loc[2000:8000]
        if list(window.index) == list(range(2000,8001,250)):
            result["dominance"] = (window.trig_loss_test < window.test_loss).all()
            result["ratio8000"] = c.at[8000,"test_loss"]/max(c.at[8000,"trig_loss_test"],1e-30)
        if 12000 in c.index and "excluded_loss_2D_full" in c:
            result["excluded_drops"] = (c.loc[2000:12000,"excluded_loss_2D_full"].diff()<0).sum()
    return result
