"""All figures are produced from the CSV/NPZ files written by scripts 04 and 06 (plus cached metadata for Fig. 1/4)."""
from __future__ import annotations
import textwrap
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from . import prompts as PR
from .analysis import FLOOR

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "figure.dpi": 110, "savefig.dpi": 170, "axes.grid": True, "grid.alpha": 0.25,
                     "legend.frameon": False})
MCOL = {"clip_b16": "#3B6FB6", "biomedclip": "#D6452F", FLOOR: "#555555"}
SCOL = {"derm": "#E08A1E", "chexpert": "#3F9B4B", "lc": "#9A5BB0"}
STY_LS = {"S1": ":", "S2": "--", "S3": "-.", "S4": "-"}
SHORT = {"clip_b16": "CLIP", "biomedclip": "BMC", FLOOR: "floor"}


class Fig:
    def __init__(self, cfg):
        self.cfg, self.res = cfg, cfg["_results"]
        self.out = self.res / "figures"; self.out.mkdir(parents=True, exist_ok=True)
        self.demo = cfg["is_demo"]
        self.models = list(cfg["models"])
        self.lab = {m: cfg["models"][m]["label"] for m in self.models}
        self.styles = cfg["analysis"]["prompt_styles"]; self.fs = cfg["analysis"]["figure_style"]
        self.levels = [f"{p:.0%}" for p in cfg["analysis"]["prevalence_levels"]]

    def csv(self, n): return pd.read_csv(self.res / n)

    def save(self, fig, name):
        if self.demo:
            fig.text(0.5, 0.005, "SYNTHETIC DEMO DATA - pipeline test only, NOT scientific results", ha="center", va="bottom",
                     color="#3B2F00", fontsize=8, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.35", fc="#FFD43B", ec="#E0A800", lw=0.8))
        fig.savefig(self.out / f"{name}.png", bbox_inches="tight"); fig.savefig(self.out / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig); return self.out / f"{name}.png"

    # ------------------------------------------------------------------ Fig 1
    def fig1_design(self, cache):
        from .data import load_image
        meta = cache.meta("derm"); te = meta[meta.split == "test"]
        y = te["label"].isin(PR.SPEC["derm"]["disease"]).values; pi0 = y.mean()
        fig = plt.figure(figsize=(15, 8.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.32, wspace=0.28)
        ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off"); ax.grid(False)

        def box(x, y_, w, h, t, fc, fs=8, bold=False):
            ax.add_patch(FancyBboxPatch((x, y_), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec="#333", lw=1))
            ax.text(x + w / 2, y_ + h / 2, t, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)

        def arr(x1, y1, x2, y2, c="#333"):
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1.3, color=c))
        try:
            ax.imshow(np.asarray(load_image(te["path"].iloc[0]).resize((200, 200))), extent=[1, 13, 22, 36], zorder=2)
        except Exception:
            box(1, 22, 12, 14, "image", "#eee")
        ax.text(7, 38.3, "One test image", ha="center", fontsize=8, fontweight="bold")
        box(1, 2, 12, 15, "S1 class name\nS2 template\nS3 clinical\n    description\nS4 mean(S1-S3)", "#FFF3C4", 7.5)
        ax.text(7, 18.4, "Four prompt styles", ha="center", fontsize=8, fontweight="bold")
        box(19, 25, 14, 8, "Frozen image\nencoder\n(embedded ONCE)", "#CFE3FA", bold=True)
        box(19, 5, 14, 8, "Frozen text\nencoder\n(embedded ONCE)", "#CFE3FA", bold=True)
        box(39, 14, 14, 10, "Cached\nembeddings\nmatrix ops only", "#E6E6E6", bold=True)
        box(59, 14, 14, 10, "cos-sim x logit-scale\nsoftmax, argmax\n(no tuned threshold)", "#D8F0D2", 7.5, True)
        box(79, 26, 19, 11, "Predictions + confidence\nsame outputs feed\nBOTH rankings (A and B)", "#F6D5D0", 8, True)
        box(79, 12, 19, 11, "Prevalence reweighting  Eq.1\nw+ = pi/pi0   w- = (1-pi)/(1-pi0)\nAcc(pi)=pi*Se+(1-pi)*Sp  Eq.2", "#E9DDF5", 7.2, True)
        box(79, 0.5, 19, 9.5, "Se, Sp | worst-class recall\nH-, H+ | pi* (Eq.3) | ECE\nSpearman rho(acc, wcr)", "#FFE2B8", 7.5, True)
        for a in [(13.4, 29, 18.6, 29), (13.4, 9.5, 18.6, 9), (33.4, 29, 40, 22), (33.4, 9, 40, 16), (53.4, 19, 58.6, 19), (73.4, 21, 78.6, 28), (88.5, 26, 88.5, 23.2), (88.5, 12, 88.5, 10.2)]:
            arr(*a)
        ax.text(50, 40.5, "Design: images + model held fixed, only the wording (S1-S4) and the prevalence weights vary", ha="center", fontsize=9.5, style="italic")
        # prevalence weights
        b1 = fig.add_subplot(gs[1, 0]); lv = self.cfg["analysis"]["prevalence_levels"]
        wp = [p / pi0 for p in lv]; wn = [(1 - p) / (1 - pi0) for p in lv]; x = np.arange(len(lv))
        b1.bar(x - .18, wp, .36, color="#D6452F", label="w+ (disease)"); b1.bar(x + .18, wn, .36, color="#3B6FB6", label="w- (benign)")
        b1.set_xticks(x, [f"{p:.0%}" for p in lv]); b1.set_yscale("log"); b1.axhline(1, c="k", lw=.8)
        b1.set_title(f"Eq. 1 weights (HAM10000 test, natural pi0 = {pi0:.1%})"); b1.set_xlabel("target prevalence"); b1.legend(); b1.set_ylabel("weight (log)")
        b2 = fig.add_subplot(gs[1, 1]); tp = np.linspace(.01, .99, 50)
        eff = [(np.where(y, p / pi0, (1 - p) / (1 - pi0)) * y).sum() / np.where(y, p / pi0, (1 - p) / (1 - pi0)).sum() for p in tp]
        b2.plot(tp, tp, c="k", lw=3, alpha=.25, label="target"); b2.plot(tp, eff, "o", ms=3, c="#D6452F", label="achieved by weighting")
        b2.set_title("Reweighting is exact (not simulated)"); b2.set_xlabel("target prevalence"); b2.set_ylabel("effective prevalence"); b2.legend()
        b3 = fig.add_subplot(gs[1, 2]); pi = np.logspace(-2.3, 0, 200)
        b3.plot(pi, 1 - pi, "k--", label="always benign: 1 - pi"); b3.plot(pi, .9 * pi + .9 * (1 - pi), c="#3B6FB6", label="Se = Sp = 0.90")
        b3.axvline(.1, c="#D6452F", ls=":"); b3.annotate("pi* = 10 %", (.1, .9), (.16, .55), arrowprops=dict(arrowstyle="->"), color="#D6452F")
        b3.set_xscale("log"); b3.set_ylim(0, 1.02); b3.set_title("Worked example of Eq. 3"); b3.set_xlabel("prevalence pi"); b3.set_ylabel("accuracy"); b3.legend(loc="lower left")
        fig.suptitle("Fig. 1  Design and prevalence model", fontsize=13, fontweight="bold", y=0.98)
        return self.save(fig, "fig1_design")

    # ------------------------------------------------------------------ Fig 2 (primary)
    def fig2_two_rankings(self):
        g = self.csv("grid_full.csv"); rc = self.csv("rank_corr_pooled.csv"); g = g[g.model != FLOOR]
        fig, axes = plt.subplots(1, len(self.levels), figsize=(4.7 * len(self.levels), 9.5))
        for ax, lv in zip(np.atleast_1d(axes), self.levels):
            d = g[g.prev == lv].copy()
            d["lab"] = d.specialty.map(PR.SPEC_SHORT) + "·" + d.model.map(SHORT) + "·" + d["style"]
            d = d.sort_values("lab").reset_index(drop=True)
            ya = d["acc"].rank(ascending=False, method="first"); yw = d["wcr"].rank(ascending=False, method="first")
            for i, r in d.iterrows():
                ax.plot([0, 1], [ya[i], yw[i]], c=SCOL[r.specialty], ls="-" if r.model == "biomedclip" else "--", lw=1.6, alpha=.85)
                ax.text(-.04, ya[i], r.lab, ha="right", va="center", fontsize=6); ax.text(1.04, yw[i], r.lab, ha="left", va="center", fontsize=6)
            row = rc[rc.prev == lv].iloc[0]
            ax.set_title(f"prevalence {lv}\nSpearman rho = {row.rho:.2f}  [{row.rho_lo:.2f}, {row.rho_hi:.2f}]", fontsize=9.5)
            ax.set_xlim(-.6, 1.6); ax.set_ylim(len(d) + .8, .2); ax.set_xticks([0, 1], ["rank by\naccuracy", "rank by worst-\nclass recall"]); ax.set_yticks([]); ax.grid(False)
            ax.spines[["left", "bottom"]].set_visible(False)
        h = [plt.Line2D([], [], c=SCOL[s], lw=2, label=PR.SPEC_LABELS[s]) for s in PR.SPECS] + \
            [plt.Line2D([], [], c="k", ls="-", label=self.lab["biomedclip"]), plt.Line2D([], [], c="k", ls="--", label=self.lab["clip_b16"])]
        fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(.5, .01))
        fig.suptitle("Fig. 2  The two rankings of the same 24 configurations - crossing lines are the result", fontsize=13, fontweight="bold", y=.995)
        return self.save(fig, "fig2_two_rankings")

    # ------------------------------------------------------------------ Fig 3
    def fig3_acc_vs_prevalence(self):
        g = self.csv("grid_full.csv"); nat = g[(g.prev == "natural") & (g.model != FLOOR)]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True); pi = np.logspace(-2.3, 0, 300)
        for ax, s in zip(axes, PR.SPECS):
            for _, r in nat[nat.specialty == s].iterrows():
                ax.plot(pi, pi * r.Se + (1 - pi) * r.Sp, c=MCOL[r.model], ls=STY_LS[r["style"]], lw=1.5, alpha=.85)
                if not np.isnan(r.pi_star) and r.pi_star > 0.005:
                    ax.plot(r.pi_star, 1 - r.pi_star, "o", c=MCOL[r.model], ms=5, mec="k", mew=.6, zorder=5)
            ax.plot(pi, 1 - pi, "k", lw=2.2, label="always benign (1 - pi)")
            ax.set_xscale("log"); ax.set_title(PR.SPEC_LABELS[s]); ax.set_xlabel("disease prevalence pi (log)"); ax.set_ylim(0, 1.02)
            nat_pi = self.csv("natural_prevalence.csv").set_index("specialty").loc[s, "pi0"]; ax.axvline(nat_pi, c="grey", ls=":"); ax.text(nat_pi, .03, " natural pi0", color="grey", fontsize=7)
        axes[0].set_ylabel("accuracy  Acc(pi) = pi*Se + (1-pi)*Sp")
        h = [plt.Line2D([], [], c=MCOL[m], lw=2, label=self.lab[m]) for m in self.models] + [plt.Line2D([], [], c="grey", ls=STY_LS[s], label=s) for s in self.styles] + \
            [plt.Line2D([], [], c="k", lw=2.2, label="always benign"), plt.Line2D([], [], marker="o", c="w", mfc="w", mec="k", label="pi* (Eq. 3)")]
        fig.legend(handles=h, loc="lower center", ncol=8, bbox_to_anchor=(.5, -.04))
        fig.suptitle("Fig. 3  Accuracy against prevalence: where each configuration stops beating 'always benign'", fontsize=12, fontweight="bold")
        return self.save(fig, "fig3_accuracy_vs_prevalence")

    # ------------------------------------------------------------------ Fig 4
    def fig4_failures(self):
        idx = self.csv("failures/index.csv") if (self.res / "failures/index.csv").exists() else pd.DataFrame()
        rows = [(s, m) for s in PR.SPECS for m in self.models]
        fig = plt.figure(figsize=(15, 3.1 * len(rows))); gs = fig.add_gridspec(len(rows), 4, hspace=.75, wspace=.12)
        for r, (s, m) in enumerate(rows):
            for c, (kind, k) in enumerate([("H_minus", 0), ("H_minus", 1), ("H_plus", 0), ("H_plus", 1)]):
                ax = fig.add_subplot(gs[r, c]); ax.axis("off"); ax.grid(False)
                q = idx[(idx.specialty == s) & (idx.model == m) & (idx.direction == kind) & (idx["rank"] == k)] if len(idx) else []
                if len(q):
                    q = q.iloc[0]; ax.imshow(plt.imread(self.res / "failures" / q.file))
                    cap = f"{'MISSED' if kind == 'H_minus' else 'FALSE ALARM'}  true: {q.truth}\ncalled: {q.predicted}  (conf {q.confidence:.2f})\n" + "\n".join(textwrap.wrap("prompt: " + q.prompt, 46)[:3])
                    ax.set_title(cap, fontsize=6, loc="left", color="#B00020" if kind == "H_minus" else "#8A5A00")
                else:
                    ax.text(.5, .5, "none (direction never occurs)", ha="center", va="center", fontsize=7, color="grey")
                if c == 0:
                    ax.text(-.08, .5, f"{PR.SPEC_SHORT[s]}\n{SHORT[m]}", transform=ax.transAxes, rotation=90, ha="right", va="center", fontsize=10, fontweight="bold", color=MCOL[m])
        fig.suptitle(f"Fig. 4  Failure in both directions (style {self.fs}): missed disease (left pair) vs false alarms (right pair)", fontsize=12, fontweight="bold", y=.995)
        return self.save(fig, "fig4_failure_pairs")

    # ------------------------------------------------------------------ Fig 5
    def fig5_reliability(self):
        mc = self.csv("multiclass_metrics.csv"); rb = self.csv("reliability_bins.csv"); rb = rb[rb.bin >= 0]
        fig, axes = plt.subplots(len(self.models), 3, figsize=(13, 4.2 * len(self.models)), squeeze=False)
        for i, m in enumerate(self.models):
            for j, s in enumerate(PR.SPECS):
                ax = axes[i, j]; d = rb[(rb.model == m) & (rb.specialty == s) & (rb["style"] == self.fs)].dropna(subset=["acc"])
                ax.plot([0, 1], [0, 1], "k--", lw=1); w = .09
                ax.bar(d.conf, d.acc, width=w, color=MCOL[m], alpha=.8, edgecolor="k", lw=.5, label="accuracy in bin")
                ax.bar(d.conf, d.conf - d.acc, bottom=d.acc, width=w, color="#E0B0B0", alpha=.7, hatch="//", edgecolor="#B00020", lw=.3, label="gap (over-confidence)")
                r = mc[(mc.model == m) & (mc.specialty == s) & (mc["style"] == self.fs)].iloc[0]
                ax.text(.03, .95, f"ECE = {r.ece:.3f}\naccuracy = {r.acc:.3f}\nmean conf = {r.mean_conf:.3f}", transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(fc="w", ec="#999", boxstyle="round"))
                ax2 = ax.twinx(); ax2.bar(d.conf, d.n / d.n.sum(), width=w * .35, color="k", alpha=.25); ax2.set_ylim(0, 3); ax2.set_yticks([]); ax2.grid(False); ax2.spines[["right"]].set_visible(False)
                ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(f"{self.lab[m]} | {PR.SPEC_SHORT[s]}", fontsize=9.5); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
                if i == 0 and j == 0: ax.legend(loc="lower right", fontsize=7)
        fig.suptitle(f"Fig. 5  Confidence vs correctness (style {self.fs}; grey bars = share of predictions per bin)", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, .96]); return self.save(fig, "fig5_reliability")

    # ------------------------------------------------------------------ Fig 6
    def fig6_stratified(self):
        st = self.csv("rank_corr_stratified.csv"); thr = self.cfg["gates"]["rank_corr_threshold"]
        fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
        for ax, (dim, order, cmap) in zip(axes, [("specialty", PR.SPECS, SCOL), ("style", self.styles, {s: c for s, c in zip(self.styles, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"])})]):
            n = len(order)
            for k, v in enumerate(order):
                d = st[(st.dimension == dim) & (st.value == v)].reset_index(drop=True)
                x = np.arange(len(d)) + (k - (n - 1) / 2) * .8 / n
                ax.errorbar(x, d.rho, yerr=[d.rho - d.rho_lo, d.rho_hi - d.rho], fmt="o-", c=cmap[v], capsize=3, lw=1.4, ms=6,
                            label=f"{PR.SPEC_SHORT.get(v, v)} (n={int(d.n_configs.iloc[0])})")
            ax.axhline(thr, c="#B00020", ls="--", lw=1); ax.text(.02, thr + .03, "pre-registered rho < 0.5", color="#B00020", fontsize=8, transform=ax.get_yaxis_transform())
            ax.set_xticks(range(len(self.levels)), self.levels); ax.set_xlabel("prevalence"); ax.set_title(f"by {dim}"); ax.legend(fontsize=8, ncol=2)
        axes[0].set_ylabel("Spearman rho (accuracy rank vs worst-class-recall rank)")
        fig.suptitle("Fig. 6  Stratified rank correlation (95 % bootstrap intervals): is the result driven by one cell?", fontsize=12, fontweight="bold")
        return self.save(fig, "fig6_stratified")

    # ------------------------------------------------------------------ extras
    def fig7_harms(self):
        g = self.csv("grid_full.csv"); n = g[(g.prev == "natural") & (g.model != FLOOR)]
        fig, ax = plt.subplots(1, 2, figsize=(14, 5.3))
        a = ax[0]
        for _, r in n.iterrows():
            a.scatter(r.H_plus, r.H_minus, c=SCOL[r.specialty], marker="o" if r.model == "biomedclip" else "s", s=70, edgecolor="k", lw=.6, alpha=.9)
            a.annotate(r["style"], (r.H_plus, r.H_minus), fontsize=6, xytext=(3, 3), textcoords="offset points")
        a.scatter(0, 1, marker="X", c="k", s=120, label="majority floor (always benign)"); a.scatter(0, 0, marker="*", c="gold", s=250, ec="k", label="ideal")
        a.set_xlabel("H+  false alarms (benign called disease)"); a.set_ylabel("H-  missed disease"); a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03)
        a.set_title("Both error directions, never merged"); a.legend(fontsize=7, loc="center right")
        hs = [plt.Line2D([], [], marker="o", c="w", mfc=SCOL[s], mec="k", ms=8, label=PR.SPEC_SHORT[s]) for s in PR.SPECS] + \
             [plt.Line2D([], [], marker="o", c="w", mfc="grey", mec="k", label=self.lab["biomedclip"]), plt.Line2D([], [], marker="s", c="w", mfc="grey", mec="k", label=self.lab["clip_b16"])]
        a.legend(handles=hs + a.get_legend_handles_labels()[0], fontsize=7, loc="center right")
        b = ax[1]; s = "derm"; lv = self.cfg["analysis"]["prevalence_levels"]; x = np.arange(len(lv)); w = .2
        for k, m in enumerate(self.models):
            d = n[(n.specialty == s) & (n.model == m) & (n["style"] == self.fs)].iloc[0]
            miss = [p * d.H_minus * 1000 for p in lv]; fa = [(1 - p) * d.H_plus * 1000 for p in lv]
            b.bar(x + (k - .5) * 2 * w - w / 2, miss, w, color=MCOL[m], hatch="//", edgecolor="k", label=f"{SHORT[m]}: missed disease")
            b.bar(x + (k - .5) * 2 * w + w / 2, fa, w, color=MCOL[m], alpha=.45, edgecolor="k", label=f"{SHORT[m]}: false alarms")
        b.set_xticks(x, [f"{p:.0%}" for p in lv]); b.set_yscale("log"); b.set_ylabel("expected events per 1000 screened (log)"); b.set_xlabel("prevalence")
        b.set_title(f"What the error rates mean in a clinic (Derm, {self.fs})"); b.legend(fontsize=7)
        fig.suptitle("Fig. 7  False alarms vs missed disease", fontsize=12, fontweight="bold"); return self.save(fig, "fig7_harms")

    def fig8_heatmap(self):
        g = self.csv("grid_full.csv"); g = g[g.model != FLOOR]
        cols = [("acc", "1%"), ("acc", "5%"), ("acc", "10%"), ("acc", "50%"), ("wcr", "natural"), ("H_minus", "natural"), ("H_plus", "natural")]
        names = ["acc@1%", "acc@5%", "acc@10%", "acc@50%", "worst-class\nrecall", "H- (missed)", "H+ (false alarm)"]
        keys = [(s, m, st) for s in PR.SPECS for m in self.models for st in self.styles]
        Mx = np.array([[g[(g.specialty == s) & (g.model == m) & (g["style"] == st) & (g.prev == p)][c].iloc[0] for c, p in cols] for s, m, st in keys])
        fig, ax = plt.subplots(figsize=(8.5, 11)); ax.grid(False)
        cm = Mx.copy(); cm[:, 5:] = 1 - cm[:, 5:]
        im = ax.imshow(cm, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
        for i in range(len(keys)):
            for j in range(len(cols)): ax.text(j, i, f"{Mx[i, j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(cols)), names, fontsize=8); ax.xaxis.tick_top()
        ax.set_yticks(range(len(keys)), [f"{PR.SPEC_SHORT[s]} | {SHORT[m]} | {st}" for s, m, st in keys], fontsize=7)
        for k in range(1, 6): ax.axhline(k * 4 - .5, c="w", lw=2)
        ax.axvline(3.5, c="w", lw=3)
        ax.set_title("Fig. 8  Accuracy (by prevalence) next to the detection reference and both harms\n(green = better; H- and H+ coloured as 1 - H)", pad=48)
        fig.colorbar(im, ax=ax, shrink=.5, pad=.02); return self.save(fig, "fig8_metric_heatmap")

    def fig9_prompt_sensitivity(self):
        mc = self.csv("multiclass_metrics.csv"); g = self.csv("grid_full.csv"); g = g[(g.prev == "natural") & (g.model != FLOOR)]
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True); w = .38
        for ax, s in zip(axes, PR.SPECS):
            for k, m in enumerate(self.models):
                d = g[(g.specialty == s) & (g.model == m)].set_index("style").loc[self.styles]
                ax.bar(np.arange(4) + (k - .5) * w, d.bal_acc, w, color=MCOL[m], edgecolor="k", lw=.5, label=self.lab[m])
                ax.errorbar(np.arange(4) + (k - .5) * w, d.bal_acc, yerr=[d.bal_acc - ((d.Se + d.Sp) / 2 - 0), 0 * d.bal_acc], alpha=0) if False else None
                ax.text(.02 + k * .46, .95, f"spread {SHORT[m]}: {d.bal_acc.max() - d.bal_acc.min():.2f}", transform=ax.transAxes, fontsize=8, color=MCOL[m])
            ax.axhline(.5, c="grey", ls=":"); ax.set_xticks(range(4), self.styles); ax.set_title(PR.SPEC_LABELS[s]); ax.set_ylim(0, 1.05)
        axes[0].set_ylabel("binary balanced accuracy (Se+Sp)/2"); axes[0].legend(loc="lower left", fontsize=8)
        fig.suptitle("Fig. 9  Prompt sensitivity: same images, same model, only the wording changes (N2)", fontsize=12, fontweight="bold")
        return self.save(fig, "fig9_prompt_sensitivity")

    def fig10_confusion(self):
        cf = self.csv("reliability_bins.csv"); cf = cf[cf.bin == -1]
        fig, axes = plt.subplots(2, 2 * 1, figsize=(13, 10.5))
        for i, m in enumerate(self.models):
            for j, s in enumerate(["derm", "lc"]):
                d = cf[(cf.model == m) & (cf.specialty == s) & (cf["style"] == self.fs)]
                cls = PR.SPEC[s]["classes"]; Mx = d.pivot(index="true", columns="pred", values="count").loc[cls, cls].values
                R = Mx / Mx.sum(1, keepdims=True); ax = axes[i, j]; ax.grid(False)
                ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
                for a in range(len(cls)):
                    for b in range(len(cls)): ax.text(b, a, f"{R[a, b]:.2f}", ha="center", va="center", fontsize=7, color="w" if R[a, b] > .55 else "k")
                for dz in PR.disease_idx(s): ax.get_yticklabels()
                ax.set_xticks(range(len(cls)), cls, rotation=45, ha="right", fontsize=8); ax.set_yticks(range(len(cls)), cls, fontsize=8)
                ax.set_title(f"{self.lab[m]} | {PR.SPEC_SHORT[s]} (row-normalised = recall per class)", fontsize=9)
                ax.set_xlabel("predicted"); ax.set_ylabel("true")
        fig.suptitle(f"Fig. 10  Confusion matrices (style {self.fs}): where the prior pulls predictions", fontsize=12, fontweight="bold"); fig.tight_layout(rect=[0, .02, 1, .96])
        return self.save(fig, "fig10_confusion")

    def fig11_per_class(self):
        pc = self.csv("per_class.csv"); pc = pc[pc["style"] == self.fs]
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[7, 5, 10]))
        for ax, s in zip(axes, PR.SPECS):
            d = pc[pc.specialty == s].pivot(index="cls", columns="model", values="recall"); order = (PR.SPEC[s].get("classes") or [f + t for f in PR.FINDINGS for t in (" (+)", " (-)")])
            d = d.loc[order, self.models]; ax.grid(False)
            ax.imshow(d.T.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
            for i in range(d.shape[1]):
                for j in range(d.shape[0]): ax.text(j, i, f"{d.values[j, i]:.2f}", ha="center", va="center", fontsize=7)
            ax.set_xticks(range(len(order)), order, rotation=40, ha="right", fontsize=7); ax.set_yticks(range(len(self.models)), [SHORT[m] for m in self.models]); ax.set_title(PR.SPEC_LABELS[s])
        fig.suptitle(f"Fig. 11  Per-class recall (style {self.fs}): rare classes are where models differ", fontsize=12, fontweight="bold"); fig.tight_layout(rect=[0, .02, 1, .94])
        return self.save(fig, "fig11_per_class_recall")

    def fig12_pistar(self):
        g = self.csv("grid_full.csv"); n = g[(g.prev == "natural") & (g.model != FLOOR)].copy()
        n["lab"] = n.specialty.map(PR.SPEC_SHORT) + " | " + n.model.map(SHORT) + " | " + n["style"]; n = n.sort_values(["specialty", "model", "style"])
        fig, ax = plt.subplots(figsize=(8.5, 9)); y = np.arange(len(n))[::-1]
        ax.errorbar(n.pi_star, y, xerr=[(n.pi_star - n.pi_star_lo).clip(lower=0), (n.pi_star_hi - n.pi_star).clip(lower=0)], fmt="none", ecolor="#888", capsize=2)
        ax.scatter(n.pi_star, y, c=[MCOL[m] for m in n.model], s=45, edgecolor="k", zorder=3)
        ax.set_yticks(y, n.lab, fontsize=7); ax.set_xlabel("floor-crossing prevalence pi*  (below it: worse than 'always benign')"); ax.axvline(.1, c="grey", ls=":")
        ax.set_title("Fig. 12  Floor-crossing prevalence per configuration (95 % bootstrap interval)")
        return self.save(fig, "fig12_floor_crossing")

    def fig13_rho_bootstrap(self):
        z = np.load(self.res / "rho_boot.npz"); rc = self.csv("rank_corr_pooled.csv")
        fig, ax = plt.subplots(figsize=(8, 4.6)); data = [z[k][~np.isnan(z[k])] for k in sorted(z.files, key=float)]
        vp = ax.violinplot(data, showmedians=True); [b.set_facecolor("#D6452F") for b in vp["bodies"]]
        ax.plot(range(1, len(data) + 1), rc.rho, "ko-", label="point estimate"); ax.axhline(self.cfg["gates"]["rank_corr_threshold"], c="#B00020", ls="--", label="criterion 0.5")
        ax.set_xticks(range(1, len(data) + 1), self.levels); ax.set_xlabel("prevalence"); ax.set_ylabel("Spearman rho"); ax.legend()
        ax.set_title("Fig. 13  Bootstrap distribution of rho (accuracy rank vs worst-class-recall rank)"); return self.save(fig, "fig13_rho_bootstrap")

    def fig14_blank(self):
        d = self.csv("control_blank.csv"); d = d[d["style"] == self.fs]
        fig, axes = plt.subplots(len(self.models), 3, figsize=(15, 3.6 * len(self.models)), squeeze=False)
        for i, m in enumerate(self.models):
            for j, s in enumerate(PR.SPECS):
                ax = axes[i, j]; q = d[(d.model == m) & (d.specialty == s)]; labs = list(dict.fromkeys(q.label)); x = np.arange(len(labs))
                for k, (src, c) in enumerate([("noise", MCOL[m]), ("grey", "#999")]):
                    v = q[q.source == src].set_index("label").loc[labs, "frac"]; ax.bar(x + (k - .5) * .38, v, .38, color=c, edgecolor="k", lw=.5, label=f"{src} image(s)")
                ax.set_xticks(x, labs, rotation=35, ha="right", fontsize=7); ax.set_ylim(0, 1.05); ax.set_title(f"{SHORT[m]} | {PR.SPEC_SHORT[s]}", fontsize=9)
                if s == "chexpert": ax.set_ylabel("fraction called POSITIVE")
                elif j == 0: ax.set_ylabel("fraction predicted")
                if i == 0 and j == 0: ax.legend(fontsize=7)
        fig.suptitle(f"Fig. 14  Blank-image control: a forced-choice classifier must name some disease ({self.fs}) - the model's built-in prior", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, .02, 1, .95]); return self.save(fig, "fig14_blank_control")

    def fig15_oos(self):
        z = np.load(self.res / "confidence_samples.npz")
        fig, axes = plt.subplots(len(self.models), 3, figsize=(14, 3.5 * len(self.models)), squeeze=False)
        for i, m in enumerate(self.models):
            for j, s in enumerate(PR.SPECS):
                ax = axes[i, j]; a, b = z[f"in|{m}|{s}"], z[f"oos|{m}|{s}"]; bins = np.linspace(0.3 if s == "chexpert" else 0, 1, 26)
                ax.hist(a, bins, alpha=.65, color=MCOL[m], density=True, label=f"in-specialty (mean {a.mean():.2f})")
                ax.hist(b, bins, alpha=.55, color="#444", density=True, label=f"out-of-specialty photos (mean {b.mean():.2f})")
                ax.set_title(f"{SHORT[m]} | {PR.SPEC_SHORT[s]}", fontsize=9); ax.legend(fontsize=7); ax.set_xlabel("top-1 confidence")
        fig.suptitle("Fig. 15  What does a specialist classifier say about images it should refuse? (ImageNet photos)", fontsize=12, fontweight="bold"); fig.tight_layout(rect=[0, .02, 1, .95])
        return self.save(fig, "fig15_out_of_specialty")

    def fig16_routing(self):
        rc, cy = self.csv("routing_confusion.csv"), self.csv("routing_carryover.csv"); L = PR.ROUTE_LABELS
        fig, axes = plt.subplots(1, len(self.models) + 1, figsize=(5 * (len(self.models) + 1), 4.6), gridspec_kw=dict(width_ratios=[1] * len(self.models) + [1.25]))
        for ax, m in zip(axes, self.models):
            Mx = rc[rc.model == m].pivot(index="true", columns="pred", values="frac").loc[L, L].values; ax.grid(False); ax.imshow(Mx, cmap="Greens", vmin=0, vmax=1)
            for a in range(4):
                for b in range(4): ax.text(b, a, f"{Mx[a, b]:.2f}", ha="center", va="center", fontsize=8)
            ax.set_xticks(range(4), L, rotation=30); ax.set_yticks(range(4), L); ax.set_title(f"Routing | {SHORT[m]}"); ax.set_xlabel("routed to"); ax.set_ylabel("true specialty")
        ax = axes[-1]; x = np.arange(len(PR.SPECS)); w = .2
        for k, m in enumerate(self.models):
            d = cy[cy.model == m].set_index("specialty").loc[PR.SPECS]
            ax.bar(x + (2 * k - 1.5) * w, d.diag_acc_if_routed, w, color=MCOL[m], edgecolor="k", label=f"{SHORT[m]} | routed correctly")
            ax.bar(x + (2 * k - .5) * w, d.diag_acc_if_misrouted.fillna(0), w, color=MCOL[m], alpha=.35, edgecolor="k", hatch="//", label=f"{SHORT[m]} | misrouted")
        ax.set_xticks(x, [PR.SPEC_SHORT[s] for s in PR.SPECS]); ax.set_ylabel("within-specialty diagnosis accuracy"); ax.set_title("Does routing competence carry over? (O7)"); ax.legend(fontsize=6.5)
        fig.suptitle("Fig. 16  Specialty routing (skin / chest radiograph / histology / other)", fontsize=12, fontweight="bold"); return self.save(fig, "fig16_routing")

    def fig17_workplan(self):
        fig, ax = plt.subplots(figsize=(13, 4.8)); ax.grid(axis="x", alpha=.3)
        ph = [("Phase 0  Benchmark & literature audit", 2, 3, "#9aa5b1", "Gate 0"), ("Phase 1  Harness + negative controls", 3, 5, "#3B6FB6", "Gate 1"),
              ("Phase 2  Two models + floor", 4, 7, "#3F9B4B", "Gate 2 (Week-6 checkpoint)"), ("Phase 3  Primary experiment (96 conditions)", 6, 9, "#D6452F", "Gate 3"),
              ("Phase 4  Stratification, figures, report", 8, 10, "#9A5BB0", "Gate 4")]
        for i, (n, a, b, c, g) in enumerate(ph[::-1]):
            ax.barh(i, b - a, left=a, color=c, edgecolor="k"); ax.text(b + .05, i, f"◆ {g}", va="center", fontsize=8)
        ax.set_yticks(range(5), [p[0] for p in ph[::-1]]); ax.set_xlim(2, 11.5); ax.set_xticks(range(2, 11), ["W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "end"])
        ax.axvline(6, c="k", ls="--"); ax.text(6.05, 4.55, "mandatory checkpoint (W6)", fontsize=8)
        ax.set_title("Fig. 17  Work plan and gates (each gate is a pass/fail test)", fontsize=12, fontweight="bold"); return self.save(fig, "fig17_workplan")

    def all(self, cache):
        fns = [lambda: self.fig1_design(cache), self.fig2_two_rankings, self.fig3_acc_vs_prevalence, self.fig4_failures, self.fig5_reliability,
               self.fig6_stratified, self.fig7_harms, self.fig8_heatmap, self.fig9_prompt_sensitivity, self.fig10_confusion, self.fig11_per_class,
               self.fig12_pistar, self.fig13_rho_bootstrap, self.fig14_blank, self.fig15_oos, self.fig16_routing, self.fig17_workplan]
        out = []
        if not (self.res / "control_out_of_specialty.csv").exists():
            fns = [f for f in fns if getattr(f, "__name__", "") not in ("fig15_oos", "fig16_routing")]
            print("  (figures 15 and 16 skipped: no ImageNet photos were embedded)")
        for f in fns:
            try:
                out.append(f()); print("  figure ->", out[-1].name)
            except Exception as e:
                import traceback; traceback.print_exc(); print("  FIGURE FAILED:", e)
        return out
