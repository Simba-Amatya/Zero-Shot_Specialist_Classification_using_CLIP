"""All prompt text lives here, so the frozen-prompt hash (Gate 2) covers every word.

S1  class name only
S2  template ("a dermoscopy image of melanoma")
S3  short clinical description of the appearance  (AUTHOR-WRITTEN: edit, then declare any
    language-model assistance in docs/AI_DECLARATION.md). Developed ONLY on the dev split.
S4  average of the S1-S3 text embeddings (computed in classify.py, no text here)
"""
from __future__ import annotations
import hashlib, json

SPECS = ["derm", "chexpert", "lc"]
SPEC_LABELS = {"derm": "Dermatology (HAM10000)", "chexpert": "Radiology (CheXpert)",
               "lc": "Histopathology (LC25000)"}
SPEC_SHORT = {"derm": "Derm", "chexpert": "CXR", "lc": "Histo"}
ROUTE_LABELS = ["derm", "chexpert", "lc", "other"]
ROUTE_PROMPTS = [
    "a dermoscopy image of a skin lesion",
    "a chest x-ray radiograph",
    "a histopathology microscope slide of stained tissue",
    "a natural photograph of an everyday object or scene",
]

FINDINGS = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

SPEC = {
    "derm": dict(
        kind="multiclass",
        classes=["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"],
        names={"nv": "melanocytic nevus", "mel": "melanoma", "bkl": "benign keratosis",
               "bcc": "basal cell carcinoma", "akiec": "actinic keratosis", "vasc": "vascular lesion",
               "df": "dermatofibroma"},
        disease=["mel", "bcc", "akiec"],
        template="a dermoscopy image of {}",
        s3={"nv": "a dermoscopic image of a symmetric, evenly pigmented brown mole with a regular network and smooth borders",
            "mel": "a dermoscopic image of an asymmetric pigmented lesion with irregular borders, several colours and an atypical network",
            "bkl": "a dermoscopic image of a waxy brown scaly plaque with a stuck-on look and milia-like cysts",
            "bcc": "a dermoscopic image of a pearly pink lesion with arborizing blood vessels and ulceration",
            "akiec": "a dermoscopic image of a rough scaly red lesion with a strawberry pattern on sun-damaged skin",
            "vasc": "a dermoscopic image of a red to purple lesion with well-defined lacunae",
            "df": "a dermoscopic image of a firm brown lesion with a central white scar-like patch and a delicate peripheral network"},
    ),
    "lc": dict(
        kind="multiclass",
        classes=["lung_n", "lung_aca", "lung_scc", "colon_n", "colon_aca"],
        names={"lung_n": "benign lung tissue", "lung_aca": "lung adenocarcinoma",
               "lung_scc": "lung squamous cell carcinoma", "colon_n": "benign colonic tissue",
               "colon_aca": "colon adenocarcinoma"},
        disease=["lung_aca", "lung_scc", "colon_aca"],
        template="a histopathology image of {}",
        s3={"lung_n": "a histopathology image of benign lung tissue with thin alveolar walls and open air spaces",
            "lung_aca": "a histopathology image of lung adenocarcinoma with glandular structures and atypical cells forming acini",
            "lung_scc": "a histopathology image of lung squamous cell carcinoma with keratinization and intercellular bridges",
            "colon_n": "a histopathology image of benign colonic mucosa with regular crypts and goblet cells",
            "colon_aca": "a histopathology image of colon adenocarcinoma with irregular fused glands and hyperchromatic nuclei"},
    ),
    "chexpert": dict(
        kind="findings",
        findings=FINDINGS,
        s1=("{f}", "no {f}"),
        s2=("a chest x-ray showing {f}", "a chest x-ray with no {f}"),
        s3_pos={"Atelectasis": "a chest radiograph with linear or plate-like opacity and volume loss consistent with atelectasis",
                "Cardiomegaly": "a chest radiograph with an enlarged cardiac silhouette and a cardiothoracic ratio above 0.5",
                "Consolidation": "a chest radiograph with a dense airspace opacity and air bronchograms consistent with consolidation",
                "Edema": "a chest radiograph with bilateral perihilar haziness, Kerley lines and vascular congestion consistent with pulmonary edema",
                "Pleural Effusion": "a chest radiograph with blunting of the costophrenic angle and a meniscus-shaped opacity consistent with pleural effusion"},
        s3_neg="a chest radiograph with clear lungs and no evidence of {f}",
    ),
}


def disease_idx(spec: str) -> list:
    P = SPEC[spec]
    return [P["classes"].index(c) for c in P["disease"]]


def class_texts(spec: str, style: str):
    """S1..S3 only. multiclass -> list[str] (K). findings -> list[(pos, neg)] (5)."""
    P = SPEC[spec]
    if P["kind"] == "multiclass":
        names = [P["names"][c] for c in P["classes"]]
        if style == "S1":
            return names
        if style == "S2":
            return [P["template"].format(n) for n in names]
        if style == "S3":
            return [P["s3"][c] for c in P["classes"]]
    else:
        out = []
        for f in P["findings"]:
            fl = f.lower()
            if style == "S1":
                out.append((P["s1"][0].format(f=fl), P["s1"][1].format(f=fl)))
            elif style == "S2":
                out.append((P["s2"][0].format(f=fl), P["s2"][1].format(f=fl)))
            elif style == "S3":
                out.append((P["s3_pos"][f], P["s3_neg"].format(f=fl)))
        return out
    raise ValueError(style)


def prompt_text(spec: str, style: str, idx, pos: bool = True) -> str:
    """Human-readable prompt behind a prediction (used in failure-pair captions)."""
    if style == "S4":
        return "mean(S1,S2,S3): " + " | ".join(prompt_text(spec, s, idx, pos) for s in ("S1", "S2", "S3"))
    t = class_texts(spec, style)[idx]
    if isinstance(t, tuple):
        return t[0] if pos else t[1]
    return t


def all_prompt_text() -> dict:
    d = {s: {st: class_texts(s, st) for st in ("S1", "S2", "S3")} for s in SPECS}
    d["route"] = ROUTE_PROMPTS
    return d


def prompts_hash() -> str:
    return hashlib.sha256(json.dumps(all_prompt_text(), sort_keys=True).encode()).hexdigest()
