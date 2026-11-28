import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zsc.launcher import natural_key, clean_path


def test_natural_sort_puts_fig2_before_fig10():
    names = ["fig10_x.png", "fig2_y.png", "fig1_z.png", "fig17_w.png"]
    assert sorted(names, key=natural_key) == ["fig1_z.png", "fig2_y.png", "fig10_x.png", "fig17_w.png"]


def test_clean_path_handles_quotes_and_tilde():
    assert clean_path("'~/some dir '").name == "some dir"
    assert clean_path('"/a/b"') == Path("/a/b")


def _fake_chexpert(root, with_test_images=False):
    import numpy as np, pandas as pd
    from PIL import Image
    cols = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]
    def img(p):
        p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(p)
    v, g = [], []
    for i in range(20):
        rel = f"CheXpert-v1.0-small/valid/patient{i}/study1/view1_frontal.jpg"; img(root / "dataset" / rel)
        v.append([rel, "Frontal"] + [i % 2, 0, 0, 1, 0])
        g.append([f"patient9{i}/study1"] + [1, 0, 0, 0, 1])
        if with_test_images:
            img(root / "dataset" / "CheXpert-v1.0-small" / "test" / f"patient9{i}" / "study1" / "view1_frontal.jpg")
    img(root / "dataset" / "CheXpert-v1.0-small" / "train" / "patient1" / "study1" / "view1_frontal.jpg")
    base = root / "dataset" / "CheXpert-v1.0-small"
    pd.DataFrame(v, columns=["Path", "Frontal/Lateral"] + cols).to_csv(base / "valid.csv", index=False)
    pd.DataFrame(g, columns=["Study"] + cols).to_csv(base / "groundtruth.csv", index=False)
    return base


def test_chexpert_falls_back_to_valid_split_when_test_images_missing(tmp_path):
    from zsc.config import load_config
    from zsc.data import build_chexpert
    base = _fake_chexpert(tmp_path)
    cfg = load_config(); cfg["_data"] = Path("/"); cfg["datasets"]["chexpert"]["dir"] = str(base)
    df = build_chexpert(cfg)
    assert set(df["chexpert_source"]) == {"valid_split"}
    assert len(df) == 20 and set(df["split"]) == {"dev", "test"}
    assert not set(df[df.split == "dev"].cluster) & set(df[df.split == "test"].cluster)   # grouped split


def test_chexpert_uses_official_test_when_images_present(tmp_path):
    from zsc.config import load_config
    from zsc.data import build_chexpert
    base = _fake_chexpert(tmp_path, with_test_images=True)
    cfg = load_config(); cfg["_data"] = Path("/"); cfg["datasets"]["chexpert"]["dir"] = str(base)
    df = build_chexpert(cfg)
    assert set(df["chexpert_source"]) == {"official_test"} and (df.split == "test").sum() == 20


def test_imagenet_listing_ignores_macos_junk(tmp_path):
    import numpy as np
    from PIL import Image
    from zsc.config import load_config
    from zsc.data import list_imagenet
    for w in ("n01", "n02"):
        d = tmp_path / w; d.mkdir()
        for i in range(2):
            Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(d / f"a{i}.JPEG")
        (d / ".DS_Store").write_bytes(b"x"); (d / "._a0.JPEG").write_bytes(b"x")
    cfg = load_config(); cfg["_data"] = Path("/"); cfg["datasets"]["imagenet"]["dir"] = str(tmp_path)
    paths, labels = list_imagenet(cfg)
    assert len(paths) == 4 and all(not Path(p).name.startswith(".") for p in paths)


def test_stale_partial_chunks_are_discarded(tmp_path):
    import numpy as np
    from zsc.embed import _reset_stale_chunks
    _reset_stale_chunks(tmp_path, "t", ["a", "b"], 4096)
    np.save(tmp_path / "t_00000.npy", np.zeros(1))
    _reset_stale_chunks(tmp_path, "t", ["a", "b"], 4096)          # same list -> kept
    assert (tmp_path / "t_00000.npy").exists()
    _reset_stale_chunks(tmp_path, "t", ["a", "c"], 4096)          # different list -> dropped
    assert not (tmp_path / "t_00000.npy").exists()
