"""Auto-generated REPORT.md and a self-contained dashboard.html (figures embedded as base64)."""
from __future__ import annotations
import base64, html, json
import numpy as np, pandas as pd

from . import prompts as PR
from .analysis import FLOOR
from .launcher import natural_key


def md_table(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v) else ("" if isinstance(v, float) and np.isnan(v) else str(v)) for v in r) + " |")
    return "\n".join(out)


def _load(cfg):
    R = cfg["_results"]
    d = dict(grid=pd.read_csv(R / "grid_full.csv"), rc=pd.read_csv(R / "rank_corr_pooled.csv"), verdict=json.loads((R / "preregistered_verdict.json").read_text()),
             mc=pd.read_csv(R / "multiclass_metrics.csv"), lp=pd.read_csv(R / "label_permutation.csv"), blank=pd.read_csv(R / "control_blank.csv"),
             oos=(pd.read_csv(R / "control_out_of_specialty.csv") if (R / "control_out_of_specialty.csv").exists() else None),
             cy=(pd.read_csv(R / "routing_carryover.csv") if (R / "routing_carryover.csv").exists() else None), rev=pd.read_csv(R / "ranking_reversals.csv"))
    d["gates"] = [json.loads(p.read_text()) for p in sorted((R / "gates").glob("gate*.json"))]
    return d


def _sections(cfg):
    d = _load(cfg); fs = cfg["analysis"]["figure_style"]; g = d["grid"]; v = d["verdict"]
    nat = g[(g.prev == "natural") & (g.model != FLOOR)]
    lab = {m: cfg["models"][m]["label"] for m in cfg["models"]}
    S = {}
    rc = d["rc"].copy(); rc["rho (95% CI)"] = [f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]" for r in rc.itertuples()]
    S["rho"] = md_table(rc[["prev", "n_configs", "rho (95% CI)"]].rename(columns={"prev": "prevalence", "n_configs": "configs"}))
    S["verdict"] = (f"Pre-registered criterion (rho < {v['threshold']} at every prevalence <= 10 %): **{'MET' if v['criterion_met'] else 'NOT MET'}** "
                    f"(by upper CI bound: {'yes' if v['criterion_met_by_ci'] else 'no'}). rho at 50 % prevalence = {v['rho_at_50']:.2f}. "
                    f"Expected direction (divergence grows as prevalence falls): **{'confirmed' if v['direction_ok'] else 'NOT confirmed'}**.")
    t = nat[nat["style"] == fs].copy(); t["specialty"] = t.specialty.map(PR.SPEC_SHORT); t["model"] = t.model.map(lab)
    S["_pistar_df"] = t[["specialty", "model", "Se", "Sp", "acc", "bal_acc", "wcr", "H_minus", "H_plus", "pi_star"]].rename(
        columns={"H_minus": "H- (missed)", "H_plus": "H+ (false alarm)", "pi_star": "pi*", "bal_acc": "bal. acc", "wcr": "worst-class recall"}); S["pistar"] = md_table(S["_pistar_df"])
    m = d["mc"][d["mc"]["style"] == fs].copy(); m["specialty"] = m.specialty.map(PR.SPEC_SHORT); m["model"] = m.model.map(lab)
    S["_mc_df"] = m.drop(columns=[c for c in ("style",) if c in m]); S["_ece_df"] = m[["specialty", "model", "acc", "ece", "mean_conf"]]; S["ece"] = md_table(S["_ece_df"])
    lp = d["lp"]; S["perm"] = f"Worst permuted balanced accuracy across {len(lp)} configurations: **{lp.bal_acc_perm.max():.3f}** (chance = 1/K; tolerance +{cfg['gates']['label_permutation_tol']})."
    b = d["blank"]; b = b[(b.source == "noise") & (b["style"] == fs)]
    top = b.sort_values("frac", ascending=False).groupby(["model", "specialty"]).head(1).copy()
    top["model"] = top.model.map(lab); top["specialty"] = top.specialty.map(PR.SPEC_SHORT)
    S["_blank_df"] = top[["model", "specialty", "label", "frac", "mean_conf"]].rename(columns={"label": "most-predicted label on noise", "frac": "fraction"}); S["blank"] = md_table(S["_blank_df"])
    NA = "*Not run: no ImageNet photos were supplied (these controls need them).*"
    if d["oos"] is not None and d["cy"] is not None:
        o = d["oos"]; o = o[(o["style"] == fs)].groupby(["model", "specialty"]).agg(mean_conf=("mean_conf", "first"), conf90=("frac_conf90", "first")).reset_index()
        o["model"] = o.model.map(lab); o["specialty"] = o.specialty.map(PR.SPEC_SHORT); S["_oos_df"] = o.rename(columns={"mean_conf": "mean top-1 conf on ImageNet photos", "conf90": "fraction with conf>0.9"}); S["oos"] = md_table(S["_oos_df"])
        cy = d["cy"].copy(); cy["model"] = cy.model.map(lab); S["_cy_df"] = cy[["model", "specialty", "routing_acc", "diag_acc_if_routed", "diag_acc_if_misrouted", "corr"]]; S["routing"] = md_table(S["_cy_df"])
    else:
        S["_oos_df"] = S["_cy_df"] = pd.DataFrame(); S["oos"] = S["routing"] = NA
    S["rev"] = md_table(d["rev"])
    S["gates"] = md_table(pd.DataFrame([dict(gate=x["gate"].upper(), title=x["title"], passed="PASS" if x["passed"] else "NOT PASSED", checks=len(x["checks"])) for x in d["gates"]]))
    S["_rc"], S["_v"], S["_gates"] = rc, v, d["gates"]
    return S


def write_report(cfg):
    S = _sections(cfg); R = cfg["_results"]
    demo = "> **SYNTHETIC DEMO DATA.** Every number below comes from a generator used to test the pipeline. None of it is a scientific result.\n\n" if cfg["is_demo"] else ""
    figs = sorted((R / "figures").glob("*.png"), key=lambda q: natural_key(q.name))
    txt = f"""# Zero-Shot Specialist Classification using CLIP - results report

{demo}Auto-generated by `scripts/08_gate4_report.py` (style for single-style tables: **{cfg['analysis']['figure_style']}**).

## 1. Headline (O1): do the accuracy ranking and the detection ranking agree?

{S['rho']}

{S['verdict']}

## 2. Per-configuration results at natural prevalence (O2, O3)

H- = disease called benign, H+ = benign called disease (never merged). pi* = floor-crossing prevalence (Eq. 3).

{S['pistar']}

## 3. Calibration (O5)

{S['ece']}

## 4. Negative controls

**Label permutation.** {S['perm']}

**Blank/noise image - most-predicted label (the model's built-in prior):**

{S['blank']}

## 5. Out-of-specialty input (O6) and routing (O7)

{S['oos']}

{S['routing']}

## 6. Does the ranking hold across cells? (O4)

{S['rev']}

## 7. Gate status

{S['gates']}

## 8. Figures

""" + "\n".join(f"![{p.stem}](figures/{p.name})" for p in figs) + "\n"
    (R / "REPORT.md").write_text(txt)


# =============================================================================== dashboard
FIGS = {  # number -> (section, title, how to read it)
    1: ("design", "Design and prevalence model", "One image goes through frozen encoders once; only the prompt wording (S1-S4) and the prevalence weights vary. The bottom panels show the prevalence weights (Eq. 1), that reweighting is exact, and a worked example of the floor-crossing prevalence pi* (Eq. 3)."),
    17: ("design", "Work plan and gates", "Each phase ends in a pass/fail gate; the next phase does not start until it passes."),
    2: ("headline", "The two rankings of the same 24 configurations", "Left column ranks configurations by accuracy, right column by worst-class recall. Lines that cross mean the two metrics disagree; rho (with 95 % interval) summarises the agreement at each prevalence."),
    13: ("headline", "Bootstrap distribution of rho", "How stable rho is under cluster resampling. Wide or overlapping violins mean the ranking agreement is uncertain."),
    3: ("prevalence", "Accuracy against prevalence", "Each line is a configuration. Where it falls below the black 'always benign' line (dot = pi*), a model that never flags disease would score higher."),
    12: ("prevalence", "Floor-crossing prevalence per configuration", "pi* with 95 % bootstrap interval. Below pi*, the configuration has lower accuracy than the majority-class floor."),
    7: ("prevalence", "False alarms vs missed disease", "Left: both error directions kept separate (H+ false alarms on x, H- missed disease on y). Right: what the rates mean per 1000 people screened at each prevalence."),
    8: ("performance", "Metric heatmap", "Accuracy at each prevalence next to the detection reference and both harms. Greener is better."),
    9: ("performance", "Prompt sensitivity", "Same images and model; only the wording changes. Large gaps between S1-S4 mean the result depends on prompt choice."),
    10: ("performance", "Confusion matrices", "Rows are true classes, columns are predictions (row-normalised = recall). Strong columns show where the model's prior pulls predictions."),
    11: ("performance", "Per-class recall", "Rare classes are where the models differ most."),
    5: ("calibration", "Reliability diagrams", "Points near the diagonal mean confidence matches accuracy. Grey bars show how many predictions fall in each confidence bin."),
    14: ("controls", "Blank-image control", "A forced-choice classifier must name something even for a grey or noise image. The bars show its built-in prior."),
    15: ("controls", "Out-of-specialty input", "Confidence of specialist classifiers on ordinary ImageNet photos they should refuse. High confidence here is a safety problem."),
    16: ("controls", "Specialty routing", "Can the model tell skin / chest X-ray / histology / other apart, and does that competence carry over to diagnosis?"),
    6: ("strata", "Stratified rank correlation", "rho recomputed by specialty and by prompt style. Checks whether the headline is driven by one cell."),
    4: ("failures", "Failure image pairs", "Real examples of missed disease (left pair) and false alarms (right pair) for every specialty and model."),
}
SECTIONS = [("overview", "Overview"), ("design", "Design"), ("headline", "Headline"), ("prevalence", "Prevalence & harms"),
            ("performance", "Performance"), ("calibration", "Calibration"), ("controls", "Controls & routing"),
            ("strata", "Robustness"), ("failures", "Failures"), ("gates", "Gates")]
SECTION_INTRO = {
    "design": "How the experiment is built.",
    "headline": "Does the model that scores highest on accuracy also catch the disease the specialist is looking for?",
    "prevalence": "Accuracy depends on how common the disease is. These plots show where each configuration stops beating a model that never flags disease, and what the errors cost.",
    "performance": "Per-configuration behaviour: how sensitive results are to prompts, where the confusions are, and which classes are hard.",
    "calibration": "Is the model's confidence a trustworthy signal?",
    "controls": "Negative controls: what the models say when they should say nothing, and whether they know which specialty an image belongs to.",
    "strata": "Is the headline result robust, or does one specialty / prompt style carry it?",
    "failures": "Seeing is believing: every claimed failure is backed by an image pair.",
}

CSS = r"""
:root{--bg:#f5f6f8;--surface:#fff;--fg:#17181c;--mut:#5d6370;--bd:#e3e5ea;--ac:#2f5bd9;--ac2:#e8eefc;--ok:#1f8a4c;--okbg:#e3f5ea;--bad:#c23b22;--badbg:#fbe9e5;--warn:#8a6100;--warnbg:#fff3c4;--sh:0 1px 2px rgba(0,0,0,.05),0 4px 14px rgba(0,0,0,.05)}
:root[data-theme=dark]{--bg:#0f1115;--surface:#181b21;--fg:#eceef2;--mut:#9aa1ae;--bd:#2a2e37;--ac:#7ea2ff;--ac2:#1f2a47;--ok:#58d38b;--okbg:#14301f;--bad:#ff8a73;--badbg:#3a1a14;--warn:#ffd43b;--warnbg:#3a3000;--sh:none}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:70px}
body{margin:0;font:15px/1.6 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
.demo{background:#FFD43B;color:#3b2f00;padding:10px 16px;text-align:center;font-weight:700;border-bottom:2px solid #E0A800;letter-spacing:.01em}
header.hero{background:linear-gradient(135deg,#1c2a5a,#2f5bd9 60%,#5b8def);color:#fff;padding:36px 28px 30px}
.hero-in{max-width:1240px;margin:auto}.hero h1{margin:0 0 6px;font-size:28px;line-height:1.25;max-width:900px}.hero p{margin:0;opacity:.85}
.chips{margin-top:16px;display:flex;flex-wrap:wrap;gap:8px}.chip{background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.25);border-radius:99px;padding:3px 12px;font-size:12.5px}
nav{position:sticky;top:0;z-index:20;background:var(--surface);border-bottom:1px solid var(--bd);box-shadow:var(--sh)}
.nav-in{max-width:1240px;margin:auto;display:flex;align-items:center;gap:4px;padding:8px 20px;overflow-x:auto}
nav a{white-space:nowrap;color:var(--mut);text-decoration:none;font-size:13.5px;font-weight:600;padding:6px 12px;border-radius:8px}
nav a:hover{background:var(--ac2);color:var(--ac)}nav a.on{background:var(--ac);color:#fff}
#theme{margin-left:auto;border:1px solid var(--bd);background:var(--surface);color:var(--fg);border-radius:8px;padding:5px 10px;cursor:pointer;font-size:13px}
main{max-width:1240px;margin:auto;padding:8px 28px 60px}
section.sec{margin-top:36px}section.sec>h2{font-size:21px;margin:0 0 4px;display:flex;align-items:center;gap:10px}
.num{background:var(--ac);color:#fff;border-radius:8px;font-size:13px;width:26px;height:26px;display:inline-grid;place-items:center}
.lead{color:var(--mut);margin:0 0 16px;max-width:900px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:18px 0}
.card{background:var(--surface);border:1px solid var(--bd);border-radius:14px;padding:14px 16px;box-shadow:var(--sh)}
.card .t{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.06em;font-weight:700}.card .big{font-size:30px;font-weight:800;line-height:1.2}.card .s{color:var(--mut);font-size:12.5px}
.card.good .big{color:var(--ok)}.card.low .big{color:var(--bad)}.card.mid .big{color:var(--warn)}
.callout{border-left:5px solid var(--ac);background:var(--ac2);padding:14px 18px;border-radius:0 12px 12px 0;margin:14px 0}
.callout.ok{border-color:var(--ok);background:var(--okbg)}.callout.warn{border-color:#E0A800;background:var(--warnbg)}.callout .ct{display:block;font-weight:700;margin-bottom:2px}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}.pill{border-radius:99px;padding:3px 12px;font-size:12.5px;font-weight:700;border:1px solid var(--bd)}
.pill.ok{background:var(--okbg);color:var(--ok);border-color:transparent}.pill.bad{background:var(--badbg);color:var(--bad);border-color:transparent}.pill.warn{background:var(--warnbg);color:var(--warn);border-color:transparent}
figure.fig{margin:18px 0;background:var(--surface);border:1px solid var(--bd);border-radius:14px;overflow:hidden;box-shadow:var(--sh)}
figure.fig figcaption{padding:12px 18px 14px;border-bottom:1px solid var(--bd)}figcaption .k{color:var(--ac);font-weight:800;font-size:12px;letter-spacing:.06em;text-transform:uppercase}
figcaption .ti{font-weight:700;font-size:16px}figcaption .ho{color:var(--mut);font-size:13.5px;margin-top:2px}
figure.fig .imgwrap{padding:10px;background:#fff;text-align:center}figure.fig img{max-width:100%;height:auto;cursor:zoom-in;display:block;margin:auto}
.tablewrap{overflow-x:auto;background:var(--surface);border:1px solid var(--bd);border-radius:14px;margin:14px 0;box-shadow:var(--sh)}
.tablewrap h4{margin:0;padding:12px 16px 0;font-size:14.5px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7px 12px;text-align:right;white-space:nowrap}
th:first-child,td:first-child,td.l,th.l{text-align:left}thead th{position:sticky;top:0;background:var(--surface);border-bottom:2px solid var(--bd);cursor:pointer;color:var(--mut);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
tbody tr:nth-child(even){background:color-mix(in srgb,var(--bd) 22%,transparent)}tbody tr:hover{background:var(--ac2)}td.good{color:var(--ok);font-weight:700}td.low{color:var(--bad);font-weight:700}
details.gate{background:var(--surface);border:1px solid var(--bd);border-radius:12px;margin:10px 0;box-shadow:var(--sh)}details.gate summary{cursor:pointer;padding:12px 16px;font-weight:700;display:flex;gap:10px;align-items:center}
details.gate .tablewrap{margin:0;border:0;border-top:1px solid var(--bd);border-radius:0;box-shadow:none}td.wrap{white-space:normal;text-align:left;min-width:260px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:14px}
#lb{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;z-index:50;align-items:center;justify-content:center;padding:20px;cursor:zoom-out}#lb.on{display:flex}#lb img{max-width:96vw;max-height:94vh;background:#fff;border-radius:8px}
footer{max-width:1240px;margin:0 auto;padding:0 28px 40px;color:var(--mut);font-size:12.5px}
@media print{nav,#theme{display:none}.sec{break-inside:avoid-page}}
"""
JS = r"""
(function(){var r=document.documentElement,k='zsc-theme';try{var t=localStorage.getItem(k);if(t)r.dataset.theme=t;else if(matchMedia('(prefers-color-scheme: dark)').matches)r.dataset.theme='dark'}catch(e){}
document.getElementById('theme').onclick=function(){var d=r.dataset.theme==='dark'?'light':'dark';r.dataset.theme=d;try{localStorage.setItem(k,d)}catch(e){}};
var lb=document.getElementById('lb'),li=lb.querySelector('img');document.querySelectorAll('figure.fig img').forEach(function(i){i.onclick=function(){li.src=i.src;lb.classList.add('on')}});
lb.onclick=function(){lb.classList.remove('on')};document.addEventListener('keydown',function(e){if(e.key==='Escape')lb.classList.remove('on')});
var links=[].slice.call(document.querySelectorAll('nav a[href^="#"]'));var secs=links.map(function(a){return document.querySelector(a.getAttribute('href'))});
function spy(){var y=window.scrollY+120,c=0;secs.forEach(function(s,i){if(s&&s.offsetTop<=y)c=i});links.forEach(function(a,i){a.classList.toggle('on',i===c)})}addEventListener('scroll',spy);spy();
document.querySelectorAll('table.sort').forEach(function(t){t.querySelectorAll('th').forEach(function(h,ci){h.onclick=function(){var b=t.tBodies[0],rows=[].slice.call(b.rows),asc=h.dataset.asc!=='1';h.dataset.asc=asc?'1':'0';
rows.sort(function(x,y){var a=x.cells[ci].dataset.v||x.cells[ci].textContent,c=y.cells[ci].dataset.v||y.cells[ci].textContent,na=parseFloat(a),nc=parseFloat(c);var r=(!isNaN(na)&&!isNaN(nc))?na-nc:String(a).localeCompare(String(c));return asc?r:-r});rows.forEach(function(x){b.appendChild(x)})}})});
})();
"""


def _img_b64(path, max_w=1800):
    """Downscale + WebP so the dashboard stays a few MB instead of ~10 MB of raw PNGs."""
    import io
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if im.width > max_w:
        im = im.resize((max_w, int(im.height * max_w / im.width)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "WEBP", quality=90, method=6)
    return "image/webp", base64.b64encode(b.getvalue()).decode()


def _table(df, title="", fmt=None, good=None, low=None, wrap=()):
    """Sortable HTML table. fmt: {col: '{:.3f}'}; good/low: {col: predicate} for colouring cells."""
    fmt, good, low = fmt or {}, good or {}, low or {}
    h = "".join(f'<th class="{"l" if i == 0 else ""}">{html.escape(str(c))}</th>' for i, c in enumerate(df.columns))
    rows = []
    for _, r in df.iterrows():
        tds = []
        for i, c in enumerate(df.columns):
            v = r[c]; isnum = isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, bool)
            nan = isnum and isinstance(v, (float, np.floating)) and np.isnan(v)
            txt = "" if nan else (fmt.get(c, "{:.3f}").format(v) if isinstance(v, (float, np.floating)) else (f"{v:,}" if isnum else html.escape(str(v))))
            cls = "wrap" if c in wrap else ("l" if i == 0 else "")
            if isnum and not nan:
                if c in good and good[c](v): cls += " good"
                if c in low and low[c](v): cls += " low"
            tds.append(f'<td class="{cls.strip()}" data-v="{"" if nan else v}">{txt}</td>')
        rows.append("<tr>" + "".join(tds) + "</tr>")
    t = f"<h4>{html.escape(title)}</h4>" if title else ""
    return f'<div class="tablewrap">{t}<table class="sort"><thead><tr>{h}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _figure(n, path):
    sec, title, how = FIGS[n]
    mime, b = _img_b64(path)
    return (f'<figure class="fig" id="fig{n}"><figcaption><div class="k">Figure {n}</div><div class="ti">{html.escape(title)}</div>'
            f'<div class="ho">{html.escape(how)}</div></figcaption><div class="imgwrap"><img loading="lazy" alt="{html.escape(title)}" src="data:{mime};base64,{b}"></div></figure>')


def write_dashboard(cfg):
    import datetime
    S = _sections(cfg); R = cfg["_results"]; v = S["_v"]; rc = S["_rc"]; d = _load(cfg)
    lab = {m: cfg["models"][m]["label"] for m in cfg["models"]}; fs = cfg["analysis"]["figure_style"]
    demo = cfg["is_demo"]; figdir = R / "figures"
    fig_by_num = {}
    for p in figdir.glob("fig*.png"):
        try:
            fig_by_num[int(p.stem.split("_")[0][3:])] = p
        except ValueError:
            pass

    # ---- dataset summary
    drows = []
    for spec in PR.SPECS:
        try:
            m = pd.read_csv(cfg["_cache"] / "meta" / f"{spec}.csv")
            drows.append(dict(specialty=PR.SPEC_LABELS[spec], images=len(m), dev=int((m.split == "dev").sum()), test=int((m.split == "test").sum())))
        except Exception:
            pass
    dtab = _table(pd.DataFrame(drows), "Datasets used", fmt={}) if drows else ""

    # ---- overview: KPI cards + verdict
    def kcls(r): return "low" if r < 0.5 else ("mid" if r < 0.8 else "good")
    cards = "".join(f'<div class="card {kcls(r.rho)}"><div class="t">rho @ prevalence {html.escape(str(r.prev))}</div><div class="big">{r.rho:.2f}</div><div class="s">95 % CI [{r.rho_lo:.2f}, {r.rho_hi:.2f}]</div></div>' for r in rc.itertuples())
    met = bool(v["criterion_met"])
    npass = sum(1 for x in S["_gates"] if x["passed"])
    cards += (f'<div class="card {"good" if met else "mid"}"><div class="t">Pre-registered criterion</div><div class="big">{"MET" if met else "NOT MET"}</div><div class="s">rho &lt; {v["threshold"]} at every prevalence &le; 10 %</div></div>'
              f'<div class="card {"good" if npass == len(S["_gates"]) else "low"}"><div class="t">Gates</div><div class="big">{npass}/{len(S["_gates"])}</div><div class="s">passed (TODO / manual items listed below)</div></div>')
    low_prev = rc[rc.prev.astype(str).isin([f"{p:.0%}" for p in cfg["analysis"]["prevalence_levels"] if p <= 0.10])]
    if met:
        take = (f"At low prevalence the accuracy ranking and the detection ranking <b>disagree</b> (rho between {low_prev.rho.min():.2f} and {low_prev.rho.max():.2f}); "
                f"at 50 % prevalence they agree (rho = {v['rho_at_50']:.2f}). Picking the most accurate model is therefore not a safe way to pick the best disease detector when disease is rare.")
    else:
        take = (f"The accuracy ranking and the detection ranking stay <b>fairly aligned</b> even at low prevalence (rho between {low_prev.rho.min():.2f} and {low_prev.rho.max():.2f}), "
                f"so in these data accuracy is an adequate proxy. This is a legitimate negative result and should be reported as such.")
    gates_html = "".join(f'<span class="pill {"ok" if x["passed"] else "bad"}">{x["gate"].upper()} {"✓" if x["passed"] else "✗"}</span>' for x in S["_gates"])
    chips = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in [
        "Synthetic demo" if demo else "Real data", *lab.values(), f"headline prompt style {fs}", f"{cfg['analysis']['bootstrap_n']} bootstrap replicates",
        datetime.datetime.now().strftime("generated %Y-%m-%d %H:%M")])

    body = [f'<section class="sec" id="overview"><h2><span class="num">1</span>Overview</h2>'
            f'<p class="lead">Spearman rho compares two rankings of the same 24 configurations: by accuracy, and by worst-class recall (how well the weakest class is detected). rho near 1 = they agree; near 0 = they do not.</p>'
            f'<div class="cards">{cards}</div><div class="callout {"ok" if met else "warn"}"><span class="ct">What this means</span>{take}</div>'
            f'<div class="pills">{gates_html}</div>{dtab}</section>']

    # ---- numbered sections with figures in numeric order
    n_sec = 1
    for key, title in SECTIONS[1:-1]:
        nums = sorted(n for n, (sec, _, _) in FIGS.items() if sec == key)
        n_sec += 1
        inner = f'<p class="lead">{SECTION_INTRO.get(key, "")}</p>'
        if key == "headline":
            inner += _table(rc.assign(**{"rho (95% CI)": [f"{r.rho:.2f} [{r.rho_lo:.2f}, {r.rho_hi:.2f}]" for r in rc.itertuples()]})[["prev", "n_configs", "rho (95% CI)"]].rename(columns={"prev": "prevalence", "n_configs": "configurations"}), "Rank agreement by prevalence")
        for n in nums:
            if n in fig_by_num:
                inner += _figure(n, fig_by_num[n])
        if key == "prevalence":
            inner += _table(S["_pistar_df"], f"Natural prevalence, prompt style {fs}  (H- = missed disease, H+ = false alarm, pi* = floor-crossing prevalence)")
        if key == "performance":
            inner += _table(S["_mc_df"], f"Multiclass metrics, prompt style {fs}")
        if key == "calibration":
            inner += _table(S["_ece_df"], f"Accuracy, ECE and mean confidence, style {fs}")
        if key == "controls":
            if len(S["_oos_df"]):
                inner += '<div class="two">' + _table(S["_blank_df"], "Most-predicted label on noise images") + _table(S["_oos_df"], "Confidence on ImageNet photos") + "</div>" + _table(S["_cy_df"], "Does routing competence carry over to diagnosis?")
            else:
                inner += _table(S["_blank_df"], "Most-predicted label on noise images") + '<div class="callout warn"><span class="ct">Not run</span>Out-of-specialty input (Fig. 15) and specialty routing (Fig. 16) need ImageNet photos; none were supplied.</div>'
            inner += f'<div class="callout"><span class="ct">Label permutation</span>{html.escape(S["perm"].replace("**", ""))}</div>'
        if key == "strata":
            inner += _table(d["rev"], "Best model per cell (ranking reversals flagged)")
        body.append(f'<section class="sec" id="{key}"><h2><span class="num">{n_sec}</span>{title}</h2>{inner}</section>')

    # ---- gates
    n_sec += 1
    gd = ""
    for x in S["_gates"]:
        df = pd.DataFrame(x["checks"]).rename(columns={"status": "status", "check": "check", "detail": "detail"})
        st = {"PASS": "ok", "FAIL": "bad"}
        pills = {s: f'<span class="pill {st.get(s, "warn")}">{s}</span>' for s in df.status.unique()}
        rows = "".join(f'<tr><td class="l">{pills[r.status]}</td><td class="wrap">{html.escape(str(r.check))}</td><td class="wrap">{html.escape(str(r.detail))}</td></tr>' for r in df.itertuples())
        gd += (f'<details class="gate"{"" if x["passed"] else " open"}><summary><span class="pill {"ok" if x["passed"] else "bad"}">{x["gate"].upper()} {"PASSED" if x["passed"] else "NOT PASSED"}</span>{html.escape(x["title"])}</summary>'
               f'<div class="tablewrap"><table><thead><tr><th class="l">status</th><th class="l">check</th><th class="l">detail</th></tr></thead><tbody>{rows}</tbody></table></div></details>')
    body.append(f'<section class="sec" id="gates"><h2><span class="num">{n_sec}</span>Gates &amp; provenance</h2><p class="lead">Each gate is a concrete pass/fail test; TODO and MANUAL items need action from you (see README section 6).</p>{gd}'
                f'<p class="lead">All tables are saved as CSV in <code>{html.escape(R.name)}/</code>; every figure is also saved as PDF in <code>{html.escape(R.name)}/figures/</code>.</p></section>')

    nav = "".join(f'<a href="#{k}">{t}</a>' for k, t in SECTIONS)
    banner = '<div class="demo">⚠ SYNTHETIC DEMO DATA &mdash; pipeline test only, not scientific results</div>' if demo else ""
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Zero-Shot Specialist CLIP - dashboard</title><style>{CSS}</style></head><body>{banner}'
            f'<header class="hero"><div class="hero-in"><h1>Does the model that scores highest on accuracy also catch the disease?</h1>'
            f'<p>Zero-shot specialist classification with CLIP &middot; UCS532 sessional</p><div class="chips">{chips}</div></div></header>'
            f'<nav><div class="nav-in">{nav}<button id="theme" title="toggle light / dark">Light / dark</button></div></nav>'
            f'<main>{"".join(body)}</main><footer>Auto-generated by scripts/08_gate4_report.py. Click any figure to enlarge.</footer>'
            f'<div id="lb"><img alt=""></div><script>{JS}</script></body></html>')
    (R / "dashboard.html").write_text(page, encoding="utf-8")
