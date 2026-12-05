#!/usr/bin/env python3
"""Aggregate MUNKEY CIFAR-10 runs into results/tables_measured.json and results/reported_vs_measured.json.

Reads results/runs/cifar10_{token,scratchV}_s{seed}/{metrics.csv,audit.json,timing.json}.
CPU only, no network:   python scripts/aggregate.py [results_dir]
Values are percentages. SD is the sample SD (ddof=1) over seeds.
"""
import csv, json, statistics as st, sys
from pathlib import Path

RES = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results")
SEEDS = [42, 53, 11]
# Paper, Table 1, CIFAR-10, 10% random forgetting (hackathon claim card). Mean +- SD, percent.
PAPER = {"munkey": {"TA": (92.63, .20), "RA": (99.94, .01), "FA": (92.53, .52), "MIA": (51.40, .44), "AvgGap": (.56, .21)},
         "retrain_m": {"TA": (92.38, .06), "RA": (99.93, .03), "FA": (92.05, .23), "MIA": (49.90, .34)}}
MIA_KEYS = ["loss", "entropy", "conf", "margin"]


def read(path):
    """column -> list of non-empty floats, in row order (base value first, then unlearn value for shared MIA columns)."""
    cols = {}
    for r in csv.DictReader(open(path)):
        for k, v in r.items():
            if v not in ("", None):
                try:
                    cols.setdefault(k, []).append(float(v))
                except ValueError:
                    pass
    return cols


def one(c, k, i=-1):
    return c[k][i] * 100 if k in c else None


def run_metrics(seed, mode):
    d = RES / "runs" / f"cifar10_{mode}_s{seed}"
    c = read(d / "metrics.csv")
    out = {}
    if mode == "token":
        for tag, ph in (("before", "base"), ("after", "unlearn")):
            out[tag] = {"TA": one(c, f"test_test/{ph}/acc"), "RA": one(c, f"test_retain/{ph}/acc"),
                        "RA_full": one(c, f"test_retain_full/{ph}/acc"), "FA": one(c, f"test_forget/{ph}/acc")}
            i = 0 if ph == "base" else 1
            out[tag]["mia"] = {k: c[f"test_forget/mia_{k}"][i] * 100 for k in MIA_KEYS}
            out[tag]["mia"]["lr"] = c["test_forget/mia_multi_lr"][i] * 100
    else:
        out["after"] = {"TA": one(c, "test_test/base/acc"), "RA": one(c, "test_retain/base/acc"),
                        "RA_full": one(c, "test_retain_full/base/acc"), "FA": one(c, "test_forget/base/acc")}
        out["after"]["mia"] = {k: c[f"test_forget/mia_{k}"][0] * 100 for k in MIA_KEYS}
        out["after"]["mia"]["lr"] = c["test_forget/mia_multi_lr"][0] * 100
    t = json.loads((d / "timing.json").read_text())
    out["wall_minutes"] = t["wall_seconds"] / 60
    if (d / "audit.json").exists():
        out["audit"] = json.loads((d / "audit.json").read_text())
    return out


def rmia_run(seed, mode):
    """RMIA-enabled rerun of one target: dict with the RMIA AUC (forget vs test, %) plus that rerun's own accuracies; None if absent."""
    ds = sorted((RES / "runs").glob(f"cifar10_{mode}_s{seed}_rmia*"))
    if not ds:
        return None
    d = ds[-1]
    c = read(d / "metrics.csv")
    if "test_forget/mia_rmia" not in c:
        return None
    n_refs = int(d.name.rsplit("rmia", 1)[1])
    ph = ("base", "unlearn") if mode == "token" else ("base", "base")
    out = {"n_refs": n_refs, "run": d.name}
    for tag, i, p in (("before", 0, ph[0]), ("after", 1 if mode == "token" else 0, ph[1])):
        if mode != "token" and tag == "before":
            continue
        out[tag] = {"RMIA": c["test_forget/mia_rmia"][i] * 100, "RMIA_retain_vs_test": c["test_retain/mia_rmia"][i] * 100,
                    "TA": one(c, f"test_test/{p}/acc"), "RA": one(c, f"test_retain/{p}/acc"), "FA": one(c, f"test_forget/{p}/acc")}
    return out


def ms(xs):
    return [st.mean(xs), st.stdev(xs) if len(xs) > 1 else 0.0]


def main():
    runs = {}
    for mode in ("token", "scratchV"):
        for s in SEEDS:
            if (RES / "runs" / f"cifar10_{mode}_s{s}" / "metrics.csv").exists():
                runs[(mode, s)] = run_metrics(s, mode)
    tok = [s for s in SEEDS if ("token", s) in runs]
    ret = [s for s in SEEDS if ("scratchV", s) in runs]
    paired = [s for s in tok if s in ret]
    seeds = tok
    M = {"seeds": tok, "munkey_seeds": tok, "retrain_seeds": ret, "paired_seeds": paired,
         "sd": "sample SD (ddof=1) over seeds; 0.0 when only one seed", "per_seed": {}, "mean_sd": {}}
    keys = ["TA", "RA", "RA_full", "FA"]
    for s in tok:
        d = {"munkey_before": runs[("token", s)]["before"], "munkey_after": runs[("token", s)]["after"],
             "audit": runs[("token", s)].get("audit"), "wall_minutes": {"munkey": runs[("token", s)]["wall_minutes"]}}
        if s in ret:
            d["retrain_m"] = runs[("scratchV", s)]["after"]; d["wall_minutes"]["retrain_m"] = runs[("scratchV", s)]["wall_minutes"]
            d["gap_after_vs_retrain"] = {k: abs(d["munkey_after"][k] - d["retrain_m"][k]) for k in keys}
        M["per_seed"][s] = d
    for name, ss, src in (("munkey_before", tok, lambda s: runs[("token", s)]["before"]), ("munkey_after", tok, lambda s: runs[("token", s)]["after"]),
                          ("retrain_m", ret, lambda s: runs[("scratchV", s)]["after"])):
        if not ss:
            continue
        M["mean_sd"][name] = {k: ms([src(s)[k] for s in ss]) for k in keys}
        M["mean_sd"][name]["mia"] = {k: ms([src(s)["mia"][k] for s in ss]) for k in MIA_KEYS + ["lr"]}
        M["mean_sd"][name]["n"] = len(ss)
    if paired:
        M["avg_gap_utility3_after_vs_retrain_paired"] = ms([st.mean([M["per_seed"][s]["gap_after_vs_retrain"][k] for k in ("TA", "RA", "FA")]) for s in paired])
        M["avg_gap_utility3_before_vs_retrain_paired"] = ms([st.mean([abs(runs[("token", s)]["before"][k] - runs[("scratchV", s)]["after"][k]) for k in ("TA", "RA", "FA")]) for s in paired])
        # gap of the MUNKEY seed mean to the Retrain(M) seed mean (as in a table of means)
        M["avg_gap_utility3_after_vs_retrain_means"] = st.mean([abs(M["mean_sd"]["munkey_after"][k][0] - M["mean_sd"]["retrain_m"][k][0]) for k in ("TA", "RA", "FA")])
        M["avg_gap_utility3_before_vs_retrain_means"] = st.mean([abs(M["mean_sd"]["munkey_before"][k][0] - M["mean_sd"]["retrain_m"][k][0]) for k in ("TA", "RA", "FA")])
    rm = {(m, s): rmia_run(s, m) for m in ("token", "scratchV") for s in SEEDS}
    rm = {k: v for k, v in rm.items() if v}
    if rm:
        tr = [s for s in SEEDS if ("token", s) in rm]; rr = [s for s in SEEDS if ("scratchV", s) in rm]; pr = [s for s in tr if s in rr]
        R = sorted({v["n_refs"] for v in rm.values()})
        R_ = {"n_refs": R, "munkey_seeds": tr, "retrain_seeds": rr, "paired_seeds": pr,
              "per_seed": {s: {"munkey": rm.get(("token", s)), "retrain_m": rm.get(("scratchV", s))} for s in SEEDS if ("token", s) in rm or ("scratchV", s) in rm}, "mean_sd": {}}
        for name, ss, src in (("munkey_before", tr, lambda s: rm[("token", s)]["before"]), ("munkey_after", tr, lambda s: rm[("token", s)]["after"]),
                              ("retrain_m", rr, lambda s: rm[("scratchV", s)]["after"])):
            if ss:
                R_["mean_sd"][name] = {k: ms([src(s)[k] for s in ss]) for k in ("RMIA", "RMIA_retain_vs_test", "TA", "RA", "FA")}
        if "munkey_after" in R_["mean_sd"] and "retrain_m" in R_["mean_sd"]:
            ma, rt = R_["mean_sd"]["munkey_after"], R_["mean_sd"]["retrain_m"]
            R_["avg_gap4_rerun_means"] = st.mean([abs(ma[k][0] - rt[k][0]) for k in ("TA", "RA", "FA", "RMIA")])
            # headline: TA/RA/FA from the three-seed main runs, RMIA from the RMIA reruns (means over the seeds that exist)
            if "munkey_after" in M["mean_sd"] and "retrain_m" in M["mean_sd"]:
                mm, mr = M["mean_sd"]["munkey_after"], M["mean_sd"]["retrain_m"]
                R_["avg_gap4_main_utility_plus_rmia_means"] = st.mean([abs(mm[k][0] - mr[k][0]) for k in ("TA", "RA", "FA")] + [abs(ma["RMIA"][0] - rt["RMIA"][0])])
            R_["avg_gap4_before_rerun_means"] = st.mean([abs(R_["mean_sd"]["munkey_before"][k][0] - rt[k][0]) for k in ("TA", "RA", "FA", "RMIA")])
        if pr:
            R_["avg_gap4_rerun_paired"] = ms([st.mean([abs(rm[("token", s)]["after"][k] - rm[("scratchV", s)]["after"][k]) for k in ("TA", "RA", "FA", "RMIA")]) for s in pr])
        M["rmia"] = R_
    a = [M["per_seed"][s]["audit"] for s in seeds if M["per_seed"][s]["audit"]]
    M["audit_summary"] = {"seeds_audited": len(a), "all_checks_pass": all(x["all_checks_pass"] for x in a),
                          "forget_queries": sum(x["queries"]["forget"]["n"] for x in a),
                          "forget_keys_retrieved_after_deletion": sum(x["queries"]["forget"]["leaked"] + x["queries"]["test"]["leaked"] for x in a),
                          "forget_images_whose_own_key_was_top1_before_deletion": sum(x["queries"]["forget"]["self_top1_before"] for x in a),
                          "weights_unchanged": all(x["weights_unchanged"] for x in a)} if a else None
    (RES / "tables_measured.json").write_text(json.dumps(M, indent=1))
    rvm = {"claim": "CIFAR-10, 10% random forgetting: MUNKEY utility and attack behavior close to Retrain(M) after deleting keys, no weight updates",
           "paper": PAPER, "ours": {"mean_sd_pct": M["mean_sd"], "munkey_seeds": tok, "retrain_seeds": ret, "avg_gap_utility3_means": M.get("avg_gap_utility3_after_vs_retrain_means")},
           "rmia": M.get("rmia"),
           "note": "Paper MIA is RMIA with 64 reference models. Ours (key 'rmia') uses the reduced reference count in rmia.n_refs; the cheap AUC proxies in mean_sd[*].mia are a separate, weaker attack."}
    (RES / "reported_vs_measured.json").write_text(json.dumps(rvm, indent=1))
    print(json.dumps({"seeds": seeds, "mean_sd": {k: {kk: [round(x, 2) for x in vv] for kk, vv in v.items() if kk not in ("mia", "n")} for k, v in M["mean_sd"].items()},
                      "gap3_after_means": M.get("avg_gap_utility3_after_vs_retrain_means"), "retrain_seeds": ret, "audit": M["audit_summary"]}, indent=1))


if __name__ == "__main__":
    main()
