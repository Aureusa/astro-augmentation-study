"""Do the Test-C results come from models calling corrupted galaxies "artifact"?

The first GZD-5 question (smooth / featured-or-disk / artifact) has an artifact answer, and a trail or a
bright star can make a galaxy look like one. A model that answers "artifact" on such an image loses
accuracy on that question even if it is arguably right about the *image*. This script measures how much of
the Test-C drop that explains.

    python testc_artifact_check.py                       # default models, predictions + analysis
    python testc_artifact_check.py --analyse-only        # re-run the analysis on saved predictions

For each model it saves per-galaxy predicted vote fractions on the clean test set and on Test-C to
results/testc_predictions/<fraction>/<run>.npz, then writes results/tables/testc_artifact_*.csv:

* per model: share of galaxies predicted "artifact", Q1 accuracy, mean accuracy over the ten questions and
  over the nine questions without Q1, clean vs Test-C, and how many Q1 errors are flips to "artifact";
* per corruption family and severity, on galaxies with exactly one corruption: the flip-to-artifact rate.

Per-question accuracy is scored on the galaxies with at least one vote for that question (as in
task/gz_decals.py), so predicting "artifact" on Q1 changes which answer is scored on Q1 only.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.dataset import DECaLSDataset
from evaluate import InMemoryDataset, find_checkpoint
from model.efficientnet import get_model
from task.gdz_5_schema import GZD5_QUESTIONS
from task.gz_decals import GZD5Task
from train import DATA_DIR, SPLITS, build_pipeline

import transforms  # noqa: F401

from optastra.data import build_dataloader
from optastra.training.checkpointer import Checkpointer

REFERENCE = "walmsley_transforms"
LABELS = {REFERENCE: r"H/V flip + rotation + random crop", "rand_augment_all_ops_wt": "RandAugment",
          "auto_augment_wt": "AutoAugment", "trivial_augment_wt": "TrivialAugment", "augmix_wt": "AugMix",
          "cutmix_wt": "CutMix", "mixup_wt": "MixUp"}     # the reference and the six policies stacked on it
EXPERIMENTS = list(LABELS)
FRACTIONS = [0.01, 0.05, 0.2, 0.5, 1.0]
SEEDS = [42, 123, 456, 789, 101112]
Q = [q.name for q in GZD5_QUESTIONS]
SLICES, _o = {}, 0
for _q in GZD5_QUESTIONS:
    SLICES[_q.name] = slice(_o, _o + len(_q.answers))
    _o += len(_q.answers)
ARTIFACT = list(GZD5_QUESTIONS[0].answers).index("artifact")
OUT = Path("results/testc_predictions")


def run_dir(experiment, seed, fraction):
    if experiment.startswith("augmix_jsd"):                 # AugMix + JS runs, all fractions incl. 100%
        return Path("runs/augmix_jsd") / f"frac_{fraction:g}" / f"{experiment}_{seed}"
    return Path("runs") / f"{experiment}_{seed}" if fraction == 1.0 else \
        Path("runs/sweep") / f"frac_{fraction:g}" / f"{experiment}_{seed}"


@torch.no_grad()
def predict(model, loader, task, device):
    out = []
    for batch in loader:
        x = batch["inputs"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = task.forward_model(model, x).logits
        alphas = task.logits_to_alphas(logits.float())
        out.append(torch.cat([alphas[q] / alphas[q].sum(-1, keepdim=True) for q in Q], dim=1).cpu())
    return torch.cat(out).numpy().astype(np.float16)


def make_predictions(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = GZD5Task()
    pipe = build_pipeline(["crop"])
    sets = {}
    for name, root in (("clean", DATA_DIR), ("testc", args.test_c)):
        sets[name] = InMemoryDataset(DECaLSDataset(SPLITS["test"], root, transform=pipe), 256, args.num_workers)
        print(f"cached {name}: {len(sets[name])} images", flush=True)
    counts = torch.stack([torch.cat([t[q] for q in Q]) for t in sets["clean"].targets]).numpy().astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "test_counts.npy", counts)
    loaders = {k: build_dataloader(v, task=task, batch_size=256, shuffle=False, num_workers=0, pin_memory=True)
               for k, v in sets.items()}
    n_answers = sum(len(q.answers) for q in GZD5_QUESTIONS)
    for f in args.fractions:
        for e in args.experiments:
            for s in SEEDS:
                d = run_dir(e, s, f)
                dest = OUT / f"frac_{f:g}" / f"{e}_{s}.npz"
                if dest.exists():
                    continue
                best = find_checkpoint(d) if d.exists() else None
                if not best or "checkpoint" not in best:
                    print(f"[skip] {d}: no finished checkpoint", flush=True)
                    continue
                model = get_model(in_channels=3, num_classes=n_answers, dropout=0.0)
                Checkpointer.load_model_state_dict(model, torch.load(d / best["checkpoint"], map_location="cpu")["model"])
                model.to(device).eval()
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez(dest, clean=predict(model, loaders["clean"], task, device),
                         testc=predict(model, loaders["testc"], task, device))
                print(f"[{d}] saved {dest}", flush=True)


def accuracies(pred, counts):
    """Per-question accuracy (argmax prediction == majority vote, galaxies with >= 1 vote), as in GZD5Task."""
    acc = {}
    for q in Q:
        c, p = counts[:, SLICES[q]], pred[:, SLICES[q]].astype(np.float32)
        valid = c.sum(1) > 0
        acc[q] = float((p[valid].argmax(1) == c[valid].argmax(1)).mean())
    return acc


def analyse(args):
    counts = np.load(OUT / "test_counts.npy")
    corr = pd.read_parquet(Path(args.test_c) / "corruptions.parquet")
    truth_q1 = counts[:, SLICES[Q[0]]].argmax(1)
    print(f"test galaxies whose volunteer majority answer to Q1 is 'artifact': {(truth_q1 == ARTIFACT).mean():.2%}")

    rows, flips = [], []
    single = corr[corr["n_corruptions"] == 1].set_index("test_id")
    for f in args.fractions:
        for path in sorted((OUT / f"frac_{f:g}").glob("*.npz")):
            exp, seed = path.stem.rsplit("_", 1)
            if exp not in args.experiments:
                continue
            z = np.load(path)
            r = {"experiment": exp, "seed": seed, "fraction": f}
            for name in ("clean", "testc"):
                pq1 = z[name][:, SLICES[Q[0]]].astype(np.float32).argmax(1)
                acc = accuracies(z[name], counts)
                r[f"{name}_artifact_share"] = float((pq1 == ARTIFACT).mean())
                r[f"{name}_q1_acc"] = acc[Q[0]]
                r[f"{name}_mean_acc"] = float(np.mean(list(acc.values())))
                r[f"{name}_mean_acc_no_q1"] = float(np.mean([acc[q] for q in Q[1:]]))
            clean_q1 = z["clean"][:, SLICES[Q[0]]].astype(np.float32).argmax(1)
            testc_q1 = z["testc"][:, SLICES[Q[0]]].astype(np.float32).argmax(1)
            newly_wrong = (clean_q1 == truth_q1) & (testc_q1 != truth_q1)
            r["q1_newly_wrong"] = float(newly_wrong.mean())
            r["q1_newly_wrong_to_artifact"] = float((newly_wrong & (testc_q1 == ARTIFACT)).mean())
            r["q1_newly_wrong_sf"] = float((newly_wrong & (truth_q1 != ARTIFACT) & (testc_q1 != ARTIFACT)).mean())
            rows.append(r)
            to_art = (clean_q1 != ARTIFACT) & (testc_q1 == ARTIFACT)
            for tid, rec in single.iterrows():
                ov = rec["overlap_target"]
                flips.append((exp, f, rec["corruption"], rec["severity"], None if pd.isna(ov) else bool(ov),
                              bool(to_art[tid])))
    df = pd.DataFrame(rows)
    df["drop_pp"] = 100 * (df["clean_mean_acc"] - df["testc_mean_acc"])
    df["drop_no_q1_pp"] = 100 * (df["clean_mean_acc_no_q1"] - df["testc_mean_acc_no_q1"])
    df["q1_drop_pp"] = 100 * (df["clean_q1_acc"] - df["testc_q1_acc"])
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/tables/testc_artifact_per_model.csv", index=False)
    summary = df.groupby(["fraction", "experiment"])[[
        "clean_artifact_share", "testc_artifact_share", "q1_drop_pp", "q1_newly_wrong", "q1_newly_wrong_to_artifact",
        "drop_pp", "drop_no_q1_pp"]].mean()
    for c in ("clean_artifact_share", "testc_artifact_share", "q1_newly_wrong", "q1_newly_wrong_to_artifact"):
        summary[c] *= 100
    summary = summary.round(2)
    summary.to_csv("results/tables/testc_artifact_summary.csv")
    pd.set_option("display.width", 220)
    print("\nper experiment and fraction (mean over seeds; shares and rates in % of test galaxies):")
    print(summary.to_string())

    fl = pd.DataFrame(flips, columns=["experiment", "fraction", "corruption", "severity", "overlap_target", "to_artifact"])
    by_family = (100 * fl.groupby(["corruption", "severity"])["to_artifact"].mean()).unstack("severity")[
        ["mild", "moderate", "severe"]].round(2)
    by_family.to_csv("results/tables/testc_artifact_by_corruption.csv")
    print("\nflip to 'artifact' (% of galaxies with exactly one corruption, pooled over models):")
    print(by_family.to_string())
    ov = fl[fl["corruption"].isin(["star", "trail"])].groupby(["corruption", "overlap_target"])["to_artifact"].mean() * 100
    print("\nstar / trail, by whether the source overlaps the galaxy (%):")
    print(ov.round(2).to_string())

    # does the robustness comparison (Figure 7) change without Q1?
    ref = df[df["experiment"] == "walmsley_transforms"].groupby("fraction")[["drop_pp", "drop_no_q1_pp"]].mean()
    g = df.groupby(["fraction", "experiment"])[["drop_pp", "drop_no_q1_pp"]].mean()
    gain = pd.DataFrame({"gain_all10": ref["drop_pp"].reindex(g.index.get_level_values(0)).values - g["drop_pp"].values,
                         "gain_without_q1": ref["drop_no_q1_pp"].reindex(g.index.get_level_values(0)).values
                         - g["drop_no_q1_pp"].values}, index=g.index).round(2)
    gain.to_csv("results/tables/testc_artifact_robustness_gain.csv")
    print("\nrobustness gain vs H/V flip + rotation + random crop (pp; Figure 7), with and without Q1:")
    print(gain.to_string())

    write_latex(df, summary, gain, by_family, truth_q1)


def _num(v, nd=2):
    v = 0.0 if abs(v) < 0.5 * 10 ** -nd else v
    return f"${v:.{nd}f}$" if v < 0 else f"{v:.{nd}f}"            # math minus for negatives


def write_latex(df, summary, gain, by_family, truth_q1):
    """The two appendix tables (tab:artifact_flips, tab:artifact_gain) and the numbers quoted in the text."""
    exps = [e for e in LABELS if e in summary.index.get_level_values("experiment")]
    fr = sorted(summary.index.get_level_values("fraction").unique())
    ends = [f for f in (0.01, 1.0) if f in fr]
    pct = lambda f: f"{f:.0%}".replace("%", r"\%")
    n_seeds = df.groupby(["fraction", "experiment"]).size()
    incomplete = [f"{e}@{f:g}" for f in fr for e in exps if n_seeds.get((f, e), 0) < len(SEEDS)]
    draft = r"\textbf{DRAFT: some models have fewer than five seeds.} " if incomplete else ""

    # Q1 answers broken by the corruptions, split into smooth<->featured switches and switches to 'artifact'
    # (shares of the broken answers, per run, then averaged over seeds)
    d = df.assign(share_art=100 * df["q1_newly_wrong_to_artifact"] / df["q1_newly_wrong"])
    d["share_sf"] = 100 * df["q1_newly_wrong_sf"] / df["q1_newly_wrong"]
    flips = d.groupby(["fraction", "experiment"])[["q1_newly_wrong", "share_sf", "share_art"]].mean()
    flips["q1_newly_wrong"] *= 100
    flips.round(2).to_csv("results/tables/testc_artifact_flips_table.csv")
    n_test = f"{len(truth_q1):,}".replace(",", r"\,")
    L = [r"\begin{table*}", r"\centering",
         r"\caption{" + draft + r"Where the new errors on the first question (smooth, featured or artefact) go. "
         r"Broken: test galaxies whose answer to this question is correct on the clean image but wrong on its "
         r"Test-C version, in per cent of the " + n_test + r" test galaxies. The next two columns split these "
         r"broken answers into switches between smooth and featured and switches to `artifact', in per cent of "
         r"the broken answers; the small remainder are galaxies whose majority answer is `artifact' itself. "
         r"Only this question is used. Means over five seeds.}",
         r"\label{tab:artifact_flips}", r"\footnotesize",
         r"\begin{tabular}{l" + " rrr" * len(ends) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{3}{c}{%s of the training set}" % pct(f).replace(r"\%", r"\,per cent")
                            for f in ends) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * k, 4 + 3 * k) for k in range(len(ends))),
         " & " + " & ".join([r"Broken & \multicolumn{2}{c}{of which (\%)}"] * len(ends)) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (3 + 3 * k, 4 + 3 * k) for k in range(len(ends))),
         "Model & " + " & ".join([r"(\%) & smooth$\leftrightarrow$featured & $\to$ `artifact'"] * len(ends))
         + r" \\", r"\midrule"]
    for e in exps:
        cells = []
        for f in ends:
            if (f, e) in flips.index:
                r = flips.loc[(f, e)]
                cells += [f"{r['q1_newly_wrong']:.1f}", f"{r['share_sf']:.1f}", f"{r['share_art']:.1f}"]
            else:
                cells += ["--"] * 3
        L.append(LABELS[e] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    Path("results/tables/testc_artifact_flips.tex").write_text("\n".join(L) + "\n")

    G = [r"\begin{table}", r"\centering",
         r"\caption{" + draft + r"Robustness gain of each policy over \emph{H/V flip + rotation + random crop} "
         r"on Test-C (pp; positive is more robust, as in Fig.~\ref{fig:testc_robustness}), scored on all ten "
         r"questions and on the nine questions without the first, where an `artifact' answer is possible. "
         r"Means over five seeds.}",
         r"\label{tab:artifact_gain}", r"\footnotesize",
         r"\begin{tabular}{l" + " rr" * len(ends) + "}", r"\toprule",
         " & " + " & ".join(r"\multicolumn{2}{c}{%s}" % pct(f).replace(r"\%", r"\,per cent") for f in ends) + r" \\",
         "".join(r"\cmidrule(lr){%d-%d}" % (2 + 2 * k, 3 + 2 * k) for k in range(len(ends))),
         "Policy & " + " & ".join(["10 questions & without Q1"] * len(ends)) + r" \\", r"\midrule"]
    for e in exps[1:]:
        cells = []
        for f in ends:
            if (f, e) in gain.index:
                cells += [_num(gain.loc[(f, e), "gain_all10"], 1), _num(gain.loc[(f, e), "gain_without_q1"], 1)]
            else:
                cells += ["--", "--"]
        G.append(LABELS[e] + " & " + " & ".join(cells) + r" \\")
    G += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    Path("results/tables/testc_artifact_gain.tex").write_text("\n".join(G) + "\n")
    print("\nQ1 answers broken by the corruptions (% of test galaxies) and where they go (% of broken):")
    print(flips.round(2).to_string())
    print("\nwrote results/tables/testc_artifact_flips.tex, testc_artifact_gain.tex"
          + (f"  (DRAFT, incomplete: {', '.join(incomplete)})" if incomplete else ""))

    # numbers quoted in the appendix text
    change = (gain["gain_without_q1"] - gain["gain_all10"])
    k = change.abs().idxmax()
    photo = ["rand_augment_all_ops_wt", "auto_augment_wt", "trivial_augment_wt", "augmix_wt"]
    print("\nfor the text:")
    print(f"  test galaxies with majority answer 'artifact': {100 * (truth_q1 == ARTIFACT).mean():.2f}%")
    print(f"  predicted 'artifact' on clean images, range over models and fractions: "
          f"{summary['clean_artifact_share'].min():.2f}-{summary['clean_artifact_share'].max():.2f}%")
    for f in ends:
        s = summary.xs(f, level="fraction")
        print(f"  {f:.0%}: new errors {s['q1_newly_wrong'].min():.2f}-{s['q1_newly_wrong'].max():.2f}%, "
              f"to artifact max {s['q1_newly_wrong_to_artifact'].max():.2f}% ({s['q1_newly_wrong_to_artifact'].idxmax()}); "
              f"photometric to artifact max {s.loc[[p for p in photo if p in s.index], 'q1_newly_wrong_to_artifact'].max():.2f}%")
    print(f"  largest change of a gain without Q1: {change[k]:+.2f} pp at {k} "
          f"({gain.loc[k, 'gain_all10']:+.2f} -> {gain.loc[k, 'gain_without_q1']:+.2f}); "
          f"sign changes: {((gain['gain_all10'] * gain['gain_without_q1']) < 0).sum()}")
    print("  flip to artifact by family/severity (pooled): ")
    print(by_family.to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-c", default=os.environ.get("TEST_C_DIR", str(DATA_DIR / "test_c")))
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--analyse-only", action="store_true")
    p.add_argument("--predict-only", action="store_true", help="save predictions, skip the artifact analysis")
    p.add_argument("--experiments", nargs="+", default=EXPERIMENTS, help="experiments to predict (default: the five above)")
    p.add_argument("--fractions", nargs="+", type=float, default=FRACTIONS)
    args = p.parse_args()
    if not args.analyse_only:
        make_predictions(args)
    if not args.predict_only:
        analyse(args)


if __name__ == "__main__":
    main()
