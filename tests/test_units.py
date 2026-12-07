import numpy as np
import pytest
import torch

from skincancer.config import load_config
from skincancer.labels import fst_bucket, map_diagnosis
from skincancer.models import Classifier


@pytest.mark.parametrize("diagnosis,label", [
    ("basal cell carcinoma morpheiform", "bcc"),
    ("solid cystic basal cell carcinoma", "bcc"),
    ("BCC", "bcc"),
    ("squamous cell carcinoma", "scc"),
    ("squamous-cell-carcinoma-in-situ", "scc"),
    ("SCC", "scc"),
    ("superficial spreading melanoma ssm", "mel"),
    ("lentigo maligna", "mel"),
    ("melanoma-acral-lentiginous", "mel"),
    ("MEL", "mel"),
    ("ACK", "ak"),
    ("actinic keratosis", "ak"),
    ("seborrheic keratosis", "benign"),
    ("seborrheic-keratosis-irritated", "benign"),
    ("SEK", "benign"),
    ("NEV", "benign"),
    ("melanocytic-nevi", "benign"),
    ("halo nevus", "benign"),
    ("dermatofibroma", "benign"),
    ("solar lentigo", "benign"),
    ("granuloma pyogenic", "benign"),
    ("malignant- sccis", "scc"),
    ("malignant- bcc", "bcc"),
    ("malignant- ak", "ak"),
    ("benign-melanocytic nevus", "benign"),
    ("other- melanocytic lesion, possible re-excision (severe, spitz, aimp)", "exclude"),
    ("melanocytic tumor, possible re-excision (severe, spitz, aimp)", "exclude"),
    ("benign-other", "exclude"),
    ("malignant- other", "exclude"),
    ("Dermatosis Papulosa Nigra", "benign"),
    ("Bowen's Metastasis", "scc"),
    ("Nevus Depigmentosis", "exclude"),
    ("Nevus anemicus", "exclude"),
    ("Pseudolymphoma", "exclude"),
    ("Nevocytic nevus", "benign"),
    ("nevus-lipomatosus-superficialis", "exclude"),
    ("pigmented-spindle-cell-nevus-of-reed", "benign"),
    ("porokeratosis actinic", "exclude"),
    ("disseminated actinic porokeratosis", "exclude"),
    ("mycosis fungoides", "exclude_rare_cancer"),
    ("kaposi sarcoma", "exclude_rare_cancer"),
    ("dermatofibrosarcoma protuberans", "exclude_rare_cancer"),
    ("nevus sebaceous of jadassohn", "exclude"),
    ("becker nevus", "exclude"),
    ("psoriasis", "exclude"),
])
def test_label_rules(diagnosis, label):
    assert map_diagnosis(diagnosis)[0] == label


def test_fst_buckets():
    assert [fst_bucket(v) for v in (1, 3, 4, 5, 6, -1, None, "x", "FST 5", "N/A", "4.0")] == \
        ["I-III", "I-III", "IV", "V-VI", "V-VI", None, None, None, "V-VI", None, "IV"]


def test_config_extends_overrides_and_templates():
    cfg = load_config("tests/configs/tiny_vit.yaml", ["model.drop=0.5", "seed=2", "name=tiny_d{model.drop}"])
    assert cfg["name"] == "tiny_d0.5" and cfg["seed"] == 2
    assert cfg["manifest"] == "data/manifest.csv"  # from data.yaml
    assert cfg["data"]["train_splits"] == ["train"] and cfg["data"]["val_splits"] == ["val"]
    assert cfg["data"]["label_col"] == "label_cancer"
    assert not set(cfg["eval"]["splits"]) & {"ddi_test", "dermacon_test", "dermacon_other", "midas_test"}   # test-only sets are never scored automatically


def test_tiny_vit_and_every_layer_trains():
    from skincancer import runs
    torch.manual_seed(0)
    m = Classifier(4, arch="panderm_tiny", img_size=64).train()
    assert m.dim == 64 and len(m.backbone.net.blocks) == 4
    assert not m.backbone.net.pos_embed.requires_grad                  # fixed sin-cos position embedding
    logits, f = m(torch.randn(2, 3, 64, 64), return_features=True)
    assert logits.shape == (2, 4) and f.shape == (2, 64)
    before = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    for _ in range(2):
        loss = torch.nn.functional.cross_entropy(m(torch.randn(8, 3, 64, 64)), torch.randint(0, 4, (8,)))
        opt.zero_grad()
        loss.backward()
        opt.step()
    frozen = [n for n, p in m.named_parameters() if p.requires_grad and torch.equal(p, before[n])]
    assert not frozen, frozen
    cfg = load_config("tests/configs/tiny_vit.yaml")

    def first(seed):
        runs.set_seed(seed)
        return runs.build_model(cfg).backbone.net.patch_embed.proj.weight.detach().clone()
    assert torch.equal(first(0), first(0)) and not torch.equal(first(0), first(1))   # random start, per seed


def test_warmup_schedule_class_weights_and_augmentation():
    from skincancer.data.dataset import eval_transform, train_transform
    from skincancer.train import class_weights, make_scheduler
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = make_scheduler(opt, epochs=10, warmup=4)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[:4] == pytest.approx([0.25, 0.5, 0.75, 1.0]) and lrs[4] == pytest.approx(1.0)
    assert all(a > b for a, b in zip(lrs[4:], lrs[5:])) and lrs[-1] > 0
    counts = np.array([900.0, 400.0, 340.0, 380.0])
    w = class_weights(counts, "balanced")
    assert w * counts == pytest.approx(np.full(4, counts.sum() / 4))   # each class: equal total weight
    assert (class_weights(counts, "none") == 1).all()
    with pytest.raises(ValueError):
        class_weights(counts, "indian")
    img = np.random.default_rng(0).integers(0, 255, (120, 160, 3), dtype=np.uint8)
    out = train_transform(64)(image=img)["image"]
    assert out.shape == (3, 64, 64) and out.dtype == torch.float32
    assert eval_transform(64, 72)(image=img)["image"].shape == (3, 64, 64)


def test_sampling_weights_balance_classes_inside_each_dataset():
    import pandas as pd
    from skincancer.train import sample_weights
    df = pd.DataFrame({"dataset": ["atlas"] * 100 + ["phone"] * 20,
                       "label_cancer": ["cancer"] * 10 + ["not_cancer"] * 90 + ["cancer"] * 15 + ["not_cancer"] * 5})
    assert sample_weights(df, "none", "label_cancer") is None
    df["w"] = sample_weights(df, "source_class", "label_cancer")
    assert df["w"].mean() == pytest.approx(1)
    cells = df.groupby(["dataset", "label_cancer"])["w"].sum()
    assert cells["atlas"].tolist() == pytest.approx([50, 50]) and cells["phone"].tolist() == pytest.approx([10, 10])
    with pytest.raises(ValueError):
        sample_weights(df, "nope", "label_cancer")


def test_source_auc_ignores_differences_between_datasets():
    from skincancer.metrics import auc, source_auc
    from skincancer.train import selection_score
    rng = np.random.default_rng(0)
    source = np.array(["atlas"] * 200 + ["phone"] * 200)
    y = np.r_[rng.random(200) < 0.1, rng.random(200) < 0.8].astype(float)
    shortcut = (source == "phone") + 0.01 * rng.random(400)     # knows the dataset, nothing about the lesion
    assert auc(y == 1, shortcut) > 0.8                           # looks good overall ...
    assert source_auc(y, shortcut, source) == pytest.approx(0.5, abs=0.1)   # ... and is chance inside each dataset
    assert source_auc(y, y + 0.0, source) == 1.0
    assert selection_score(y.astype(int), shortcut, source, "source_auc") == source_auc(y, shortcut, source)
    assert selection_score(y.astype(int), shortcut, source, "auc") == auc(y == 1, shortcut)


def test_derm7pt_extra_rows_and_loading(tmp_path):
    import pandas as pd
    from skincancer.data import extra
    base = tmp_path / "derm7pt" / "release_v0"
    (base / "meta").mkdir(parents=True)
    (base / "images" / "A").mkdir(parents=True)
    diagnoses = ["clark nevus", "melanoma (in situ)", "basal cell carcinoma", "vascular lesion", "seborrheic keratosis"]
    for k in range(1, 5):                                  # case 5's image is missing on disk
        (base / "images" / "A" / f"a{k}.jpg").write_bytes(b"x")
    pd.DataFrame({"case_num": [1, 2, 3, 4, 5], "clinic": [f"A/a{k}.jpg" for k in range(1, 6)],
                  "diagnosis": diagnoses, "location": ["back", "acral", "chest", "head neck", "back"]}
                 ).to_csv(base / "meta" / "meta.csv", index=False)
    df = extra.build("derm7pt", {"data_root": str(tmp_path)}, check_duplicates=False).set_index("image_id")
    assert df["label_cancer"].tolist()[:3] == ["not_cancer", "cancer", "cancer"]
    assert df.loc["derm7pt_2", "path"] == "derm7pt/release_v0/images/A/a2.jpg" and df.loc["derm7pt_2", "label_fine"] == "mel"
    assert df.loc["derm7pt_4", "exclude_reason"] == "no_cancer_label"      # vascular lesion: no tumour label
    assert df.loc["derm7pt_5", "exclude_reason"] == "missing_image"
    assert df["split"].tolist() == ["train_extra"] * 3 + ["excluded"] * 2
    df.reset_index().to_csv(tmp_path / "derm7pt.csv", index=False)
    loaded = extra.load_extra(["derm7pt"], "label_cancer", ["not_cancer", "cancer"], extra_dir=tmp_path)
    assert loaded["image_id"].tolist() == ["derm7pt_1", "derm7pt_2", "derm7pt_3"] and set(loaded["dataset"]) == {"derm7pt"}


def test_midas_is_split_three_ways_by_patient():
    import pandas as pd
    from skincancer.data.make_splits import check_no_leakage, make
    rng = np.random.default_rng(0)
    rows = []
    for p in range(120):                                   # 120 patients, 1-4 photos each, one lesion type per patient
        fine = ["bcc", "scc", "mel", "benign"][p % 4]
        for k in range(int(rng.integers(1, 5))):
            rows.append({"image_id": f"midas_{p}_{k}", "group_id": f"g{p}", "dataset": "midas", "label_4class": fine,
                         "label_fine": fine, "label_binary": float(fine != "benign"), "exclude_reason": np.nan,
                         "patient_id": f"p{p}", "fst": np.nan, "split": ""})
    df = make(pd.DataFrame(rows), {"splits": {"seed": 1, "fractions": [0.7, 0.15, 0.15], "midas": [0.4, 0.3, 0.3]}})
    assert set(df["split"]) == {"midas_train", "midas_val", "midas_test"}
    assert (df.groupby("group_id")["split"].nunique() == 1).all()          # a patient is never in two parts
    check_no_leakage(df)
    share = df["split"].value_counts(normalize=True)
    assert abs(share["midas_train"] - 0.4) < 0.06 and abs(share["midas_val"] - 0.3) < 0.06
    for part in ("midas_train", "midas_val", "midas_test"):                # every part holds every type
        assert set(df.loc[df["split"] == part, "label_fine"]) == {"bcc", "scc", "mel", "benign"}
    whole = make(pd.DataFrame(rows), {"splits": {"seed": 1, "fractions": [0.7, 0.15, 0.15]}})
    assert set(whole["split"]) == {"midas_test"}                           # without the setting MIDAS stays one test set


def test_leakage_check_allows_external_tests_only():
    import pandas as pd
    from skincancer.data.make_splits import check_no_leakage
    ok = pd.DataFrame({"group_id": ["a", "a", "b"], "split": ["dermacon_test", "dermacon_other", "train"]})
    check_no_leakage(ok)
    bad = pd.DataFrame({"group_id": ["a", "a"], "split": ["train", "ddi_test"]})
    with pytest.raises(AssertionError):
        check_no_leakage(bad)


def test_flip_tta_is_flip_invariant():
    from skincancer.runs import infer

    class Halves(torch.nn.Module):          # logits = mean of left, top and top-left quarter
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x, return_features=False):
            h, w = x.shape[2] // 2, x.shape[3] // 2
            z = torch.stack([x[..., :w].mean((1, 2, 3)), x[:, :, :h].mean((1, 2, 3)),
                             x[:, :, :h, :w].mean((1, 2, 3))], 1) * 10 * self.w
            return z, z

    torch.manual_seed(0)
    x = torch.rand(4, 3, 8, 8)
    model = Halves()
    with torch.no_grad():
        p = infer(model, [(x, None)], tta=True)
        p_flip = infer(model, [(torch.flip(x, [3]), None)], tta=True)
        p_plain = infer(model, [(x, None)])
    assert p.shape == (4, 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    assert np.allclose(p, p_flip, atol=1e-5)          # the four flip views are the same set
    assert not np.allclose(p, p_plain, atol=1e-4)


def test_worker_init_limits_threads():
    import cv2
    from skincancer.runs import _seed_worker
    before = torch.get_num_threads(), cv2.getNumThreads()
    try:
        _seed_worker(0, base=1)
        assert cv2.getNumThreads() <= 1
    finally:
        torch.set_num_threads(before[0])
        cv2.setNumThreads(before[1])


def test_make_loader_limits_worker_thread_pools(monkeypatch):
    import os
    import pandas as pd
    from skincancer import runs
    from skincancer.config import load_config
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    cfg = load_config("tests/configs/tiny_vit.yaml")
    cfg["train"]["num_workers"] = 2
    n = torch.get_num_threads()
    df = pd.DataFrame({"image_id": ["a"], "path": ["x.jpg"], cfg["data"]["label_col"]: ["cancer"]})
    runs.make_loader(df, cfg, train=False, persistent=False)
    assert os.environ["OMP_NUM_THREADS"] == "1" and torch.get_num_threads() == n


def test_milk10k_labels_follow_biopsy_and_label_map(tmp_path):
    import json
    from skincancer.data.extra import milk10k_rows

    def rec(i, top, dx3, confirm="histopathology", kind="clinical: close-up"):
        return {"isic_id": f"ISIC_{i}", "files": {"full": {"url": "x"}},
                "metadata": {"acquisition": {"image_type": kind},
                             "clinical": {"diagnosis_1": top, "diagnosis_3": dx3, "diagnosis_confirm_type": confirm,
                                          "lesion_id": f"IL_{i}", "anatom_site_1": "Trunk"}}}
    rows = [rec(1, "Malignant", "Basal cell carcinoma"), rec(2, "Benign", "Nevus"),
            rec(3, "Indeterminate", "Solar or actinic keratosis"), rec(4, "Malignant", "Melanoma in situ"),
            rec(5, "Benign", "Seborrheic keratosis", confirm="single contributor clinical assessment"),
            rec(6, "Malignant", "Squamous cell carcinoma, Invasive", kind="dermoscopic")]
    (tmp_path / "milk10k").mkdir()
    (tmp_path / "milk10k" / "metadata.json").write_text(json.dumps(rows), encoding="utf-8")
    df = milk10k_rows(tmp_path).set_index("image_id")
    assert list(df.index) == [f"milk10k_ISIC_{i}" for i in (1, 2, 3, 4, 5)]   # dermoscopic photo left out
    lab = df["label_cancer"]
    assert lab["milk10k_ISIC_1"] == "cancer" and lab["milk10k_ISIC_4"] == "cancer"
    assert lab["milk10k_ISIC_2"] == "not_cancer"
    assert lab[["milk10k_ISIC_3", "milk10k_ISIC_5"]].isna().all()   # actinic keratosis; not biopsied


def test_weights_must_fit_the_network():
    from skincancer import runs
    cfg = load_config("tests/configs/tiny_vit.yaml")
    for arch, weights in (("resnet18", "none"), ("panderm_tiny", "dermfm_zero"), ("panderm_large", "imagenet")):
        cfg["model"].update(arch=arch, weights=weights)
        with pytest.raises(ValueError):
            runs.build_model(cfg, init_weights=False)


def test_colour_augmentation_is_optional_and_changes_colour():
    from skincancer.data.dataset import train_transform
    assert len(train_transform(64, colour=True).transforms) == len(train_transform(64).transforms) + 3
    img = np.full((80, 80, 3), (180, 130, 110), np.uint8)
    out = train_transform(64, colour=True)(image=img)["image"]
    assert out.shape == (3, 64, 64) and torch.isfinite(out).all()


def test_ddi_split():
    import pandas as pd
    from skincancer.data.make_splits import grouped_split
    df = pd.DataFrame({"group_id": [f"g{i}" for i in range(40)],
                       "s": ["cancer I-II", "not V-VI"] * 20})
    sp = grouped_split(df, ["ddi_train", "ddi_hold"], [0.5, 0.5], 0, df["s"])
    assert (sp == "ddi_train").sum() == 20 and pd.crosstab(sp, df["s"]).values.min() == 10   # halves, balanced


def test_weight_average_includes_batch_norm_statistics():
    from skincancer.train import WeightAverage
    m = torch.nn.BatchNorm1d(3)
    ema = WeightAverage(m, decay=0.5)
    assert len(ema.avg) == 4                     # weight, bias, running mean and variance; not the step count
    with torch.no_grad():
        m.running_mean.add_(2.0)
    ema.update()
    ema.swap()
    assert torch.allclose(m.running_mean, torch.full((3,), 1.0))   # the statistics were averaged too
    ema.swap()
    assert torch.allclose(m.running_mean, torch.full((3,), 2.0))


def test_weight_average():
    from skincancer.train import WeightAverage
    m = torch.nn.Linear(3, 2)
    w0 = [p.detach().clone() for p in m.parameters()]
    ema = WeightAverage(m, decay=0.9, every=2)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update()
    assert all(torch.equal(a, w) for a, w in zip(ema.avg, w0))            # step 1 of 2: not yet
    ema.update()
    for a, w in zip(ema.avg, w0):
        assert torch.allclose(a, w + (1 - 0.9 ** 2))                       # moved 19% of the way
    ema.swap()
    assert all(torch.allclose(p, w + 0.19) for p, w in zip(m.parameters(), w0))
    ema.swap()
    assert all(torch.allclose(p, w + 1) for p, w in zip(m.parameters(), w0))   # trained weights back
    again = WeightAverage(m, decay=0.9, every=2)
    again.load_state_dict(ema.state_dict())
    assert again.steps == 2 and all(torch.equal(a, b) for a, b in zip(again.avg, ema.avg))


def test_layer_decay_and_head_only_epochs():
    from skincancer import runs
    from skincancer.train import make_scheduler, param_groups
    cfg = load_config("tests/configs/tiny_vit.yaml")
    m = runs.build_model(cfg)
    plain = param_groups(m, 1e-3)
    assert len(plain) == 2 and plain[0]["head"] and plain[1]["lr"] == 1e-3
    groups = param_groups(m, 1e-4, 0.75)
    assert len(groups) == 7                                            # head, embedding, 4 blocks, final norm
    assert groups[0]["head"] and groups[-1]["lr"] == pytest.approx(1e-4)
    assert groups[1]["lr"] == pytest.approx(1e-4 * 0.75 ** 5) and groups[2]["lr"] == pytest.approx(1e-4 * 0.75 ** 4)
    n = sum(p.numel() for g in groups for p in g["params"])
    assert n == sum(p.numel() for p in m.parameters() if p.requires_grad)   # every trained parameter, once
    opt = torch.optim.AdamW(groups, lr=1e-4)
    sched = make_scheduler(opt, epochs=7, warmup=2, head_epochs=3, head_lr=1e-3)
    seen = []
    for _ in range(7):
        seen.append((opt.param_groups[0]["lr"], opt.param_groups[-1]["lr"]))
        opt.step()
        sched.step()
    assert seen[:3] == [pytest.approx((1e-3, 0.0))] * 3                # head alone first
    assert seen[3] == pytest.approx((5e-5, 5e-5)) and seen[4] == pytest.approx((1e-4, 1e-4))
    assert seen[5][1] == pytest.approx(1e-4) and 0 < seen[6][1] < 1e-4   # then the cosine, as without head epochs


def test_partial_fine_tuning_trains_only_the_top_blocks():
    from skincancer import runs
    from skincancer.train import param_groups
    cfg = load_config("tests/configs/tiny_vit.yaml")
    cfg["model"]["train_blocks"] = 1
    m = runs.build_model(cfg)
    net = m.backbone.net
    trained = {n for n, p in net.named_parameters() if p.requires_grad}
    assert trained and all(n.startswith(("blocks.3.", "norm.")) for n in trained)   # top block of 4 and the final norm
    assert all(p.requires_grad for p in m.head.parameters())
    groups = param_groups(m, 1e-4, 0.75)
    assert len(groups) == 3                                            # head, block 3, final norm
    assert sum(p.numel() for g in groups for p in g["params"]) == sum(p.numel() for p in m.parameters() if p.requires_grad)
    m.train()
    m(torch.randn(2, 3, 64, 64)).sum().backward()
    assert net.patch_embed.proj.weight.grad is None and net.blocks[2].mlp.fc1.weight.grad is None
    assert net.blocks[3].mlp.fc1.weight.grad is not None
    cfg["model"]["train_blocks"] = 0                                   # the head and final norm only
    assert {n for n, p in runs.build_model(cfg).backbone.net.named_parameters() if p.requires_grad} <= {"norm.weight", "norm.bias"}
    cfg["model"]["train_blocks"] = 5
    with pytest.raises(ValueError):
        runs.build_model(cfg)


def test_vit_sizes_drop_path_resolution_and_dermfm_zero_weights():
    from pathlib import Path
    from skincancer import runs
    from skincancer.models import DERMFM_ZERO_WEIGHTS, PanDermViT
    cfg = load_config("tests/configs/tiny_vit.yaml")
    cfg["model"]["drop_path"] = 0.2
    dp = runs.build_model(cfg)
    assert dp.backbone.net.blocks[-1].drop_path1.drop_prob == pytest.approx(0.2)
    cfg["data"]["img_size"] = 96                                        # another input size: a 6 x 6 grid
    m96 = runs.build_model(cfg)
    assert m96.backbone.net.pos_embed.shape == (1, 37, 64) and m96(torch.randn(1, 3, 96, 96)).shape == (1, 2)
    big = PanDermViT(pretrained=False)                                  # DermFM-Zero's ViT-L/16 layout
    assert big.num_features == 1024 and len(big.net.blocks) == 24
    with pytest.raises(ValueError):
        PanDermViT(pretrained=True, size="tiny")                        # only the ViT-L has weights
    if Path(DERMFM_ZERO_WEIGHTS).exists():                              # gated and local, never in git
        sd = torch.load(DERMFM_ZERO_WEIGHTS, map_location="cpu", weights_only=True)
        loaded = PanDermViT(pretrained=True).net.state_dict()
        assert all(torch.equal(loaded[k], v) for k, v in sd.items())


def test_isic2019_labels_and_one_image_per_lesion(tmp_path, monkeypatch):
    import json
    from skincancer.data import extra

    def rec(i, top, dx3, lesion):
        return {"isic_id": f"ISIC_{i}", "copyright_license": "CC-0", "files": {"full": {"url": "x"}},
                "metadata": {"acquisition": {"image_type": "dermoscopic"},
                             "clinical": {"diagnosis_1": top, "diagnosis_3": dx3, "lesion_id": lesion,
                                          "anatom_site_1": "Trunk"}}}
    rows = [rec(1, "Malignant", "Melanoma Invasive", "IL_a"), rec(2, "Malignant", "Melanoma Invasive", "IL_a"),
            rec(3, "Benign", "Nevus", "IL_b"), rec(4, "Benign", "Nevus", None),
            rec(5, "Indeterminate", "Solar or actinic keratosis", "IL_c"), rec(6, "Malignant", "Basal cell carcinoma", "IL_d")]
    (tmp_path / "isic2019").mkdir()
    (tmp_path / "isic2019" / "metadata.json").write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(extra, "ISIC2019_PER_CLASS", 10)
    df = extra.isic2019_rows(tmp_path).set_index("image_id")
    lab = df["label_cancer"]
    assert lab["isic2019_ISIC_1"] == "cancer" and lab["isic2019_ISIC_6"] == "cancer"
    assert lab["isic2019_ISIC_3"] == "not_cancer" and lab.isna()["isic2019_ISIC_5"]   # actinic keratosis: left out
    assert df.loc["isic2019_ISIC_4", "group_id"] == "isic2019_ISIC_4"                     # no lesion id: its own group
    picked = df.index[df["in_subsample"]]
    assert sorted(picked) == ["isic2019_ISIC_1", "isic2019_ISIC_3", "isic2019_ISIC_4", "isic2019_ISIC_6"]   # one per lesion
    monkeypatch.setattr(extra, "ISIC2019_PER_CLASS", 1)
    again = extra.isic2019_rows(tmp_path)
    assert again["in_subsample"].sum() == 2 and again.groupby("label_binary")["in_subsample"].sum().tolist() == [1, 1]


def test_derm1m_selection_rules():
    import pandas as pd
    from skincancer.data.derm1m import POOL, select, source_group
    rows = []
    for k in range(8):   # one video, 8 frames of mycosis fungoides: capped at 5
        rows.append({"filename": f"youtube/abcdefghijk_frame_{k}_0.jpg", "source": "youtube", "disease_label": "mycosis fungoides", "caption": "patch on the trunk"})
    rows += [
        {"filename": "pubmed/PMC1_fig1_0.jpg", "source": "pubmed_english", "disease_label": "cutaneous t-cell lymphoma", "caption": "plaque"},
        {"filename": "pubmed/PMC2_fig1_0.jpg", "source": "pubmed_english", "disease_label": "mycosis fungoides", "caption": "H&E stain, x40"},   # histology
        {"filename": "pubmed/PMC3_fig1_0.jpg", "source": "pubmed_english", "disease_label": "eczema, mycosis fungoides, psoriasis", "caption": "rash"},   # differential
        {"filename": "pubmed/PMC4_fig1_0.jpg", "source": "pubmed_english", "disease_label": "mycosis fungoides", "caption": "lesions of the oral mucosa"},   # not skin
        {"filename": "IIYI/1_1.png", "source": "IIYI_chinese", "disease_label": "onychomycosis", "caption": "nail"},   # not mycosis fungoides
    ]
    rows += [{"filename": f"youtube/v{k:010d}_frame_1_0.jpg", "source": "youtube", "disease_label": "psoriasis", "caption": "plaques"} for k in range(20)]
    rows += [{"filename": f"pubmed/PMC9{k}_fig2_0.jpg", "source": "pubmed_english", "disease_label": "eczema", "caption": "eczema"} for k in range(5)]
    rows += [{"filename": f"pubmed/PMC8{k}_fig2_0.jpg", "source": "pubmed_english", "disease_label": "lichen planus", "caption": "white lace",
              "body_location": "tongue"} for k in range(5)]                                     # not skin, by body location
    s = select(pd.DataFrame(rows).assign(body_location=lambda d: d.get("body_location", pd.Series(dtype=object)).fillna("no body location information")))
    mf = s[s["label_binary"] == 1]
    assert len(mf) == 6 and set(mf["source"]) == {"youtube", "pubmed_english"}
    assert not s["label"].str.contains("onychomycosis|,").any()
    assert not s["filename"].str.contains("PMC4_|PMC8").any()
    pool = s[s["label_binary"] == 0]["source"].value_counts()
    assert pool["youtube"] == min(20, POOL * 5) and pool["pubmed_english"] == min(5, POOL * 1)   # a pool, matched later
    assert s["rank"].is_unique
    assert source_group("youtube/abcdefghijk_frame_3_1.jpg") == "yt_abcdefghijk"
    assert source_group("pubmed/00_PMC9_fig-g002_1.jpg") == "pubmed_00_PMC9_fig-g002"


def test_derm1m_rashes_matched_by_source_and_tone():
    import numpy as np
    import pandas as pd
    from skincancer.data.derm1m import match, tone
    assert (tone(40.0), tone(10.0), tone(-20.0), tone(np.nan)) == ("light", "medium", "dark", "unknown")
    mf = pd.DataFrame({"source": ["yt", "yt", "yt", "pm"], "tone": ["dark", "dark", "light", "dark"], "label_binary": 1.0})
    rash = pd.DataFrame({"source": ["yt"] * 6 + ["pm", "yt"], "tone": ["light", "light", "dark", "medium", "dark", "dark", "light", "dark"],
                         "label_binary": 0.0})
    sel = pd.concat([mf, rash], ignore_index=True)
    sel["rank"] = np.arange(len(sel))
    sel["exclude_reason"] = None
    sel.loc[6, "exclude_reason"] = "review_not_skin"      # the first dark youtube rash was dropped by the review
    used = match(sel)
    r = sel[used & (sel["label_binary"] == 0)]
    assert sorted(r.index) == [4, 8, 9, 11]   # yt: first light, next two dark; pm has no dark rash, so the next dark one from yt
    assert r["tone"].value_counts().to_dict() == {"dark": 3, "light": 1}


def test_model_folders_by_name():
    from skincancer.paths import exp_dir, results_dir
    assert exp_dir("panderm").as_posix() == "runs/panderm"
    assert exp_dir("tiny", "r").as_posix() == "r/tiny" and results_dir("panderm-c1", "r").as_posix() == "r/panderm-c1"


def test_derm1m_test_is_test_only():
    from skincancer.runs import is_test_only
    assert is_test_only("derm1m_test") and is_test_only("ext_mcrsl") and not is_test_only("train_extra")


def test_step1_gate(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gate", Path(__file__).resolve().parents[1] / "scripts/step1_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    head = "reference: c\n  b     split     metric  a_value  b_value    diff   ci_lo  ci_hi supported    n\n"
    def log(rows):
        f = tmp_path / "c.log"
        f.write_text(head + "".join(f"  i {s} {m} 0.8 0.8 {d} -0.1 0.1 {sp} 100\n" for s, m, d, sp in rows))
        return str(f)
    up = [("val", "auc", -0.01, "no"), ("val", "source_auc", 0.01, "no"), ("midas_val", "auc", 0.02, "no"), ("ddi_val", "auc", 0.01, "no")]
    assert gate.verdict(log(up))[0]                                             # higher on all three
    mixed = up[:2] + [("midas_val", "auc", -0.02, "no"), ("ddi_val", "auc", 0.01, "no")]
    assert not gate.verdict(log(mixed))[0] and gate.verdict(log(mixed), "guard")[0]
    worse = up[:3] + [("ddi_val", "auc", -0.05, "yes")]                         # a supported loss
    assert not gate.verdict(log(worse), "guard")[0]
    unseen = [("val", "source_auc", -0.03, "yes"), ("midas_val", "auc", 0.01, "no"), ("ddi_val", "auc", -0.01, "no")]
    assert gate.verdict(log(unseen), "unseen")[0]                                # val does not count here


def test_blend_averages_two_models_and_guards_test_sets(tmp_path):
    import pandas as pd
    from skincancer.derive import make_blend
    for exp, p in (("panderm-a", [.2, .4]), ("panderm-b", [.6, .0])):
        d = tmp_path / "runs" / exp / "avg"
        (d / "preds").mkdir(parents=True)
        (d / "config.yaml").write_text("name: x\ndata:\n  label_col: label_cancer\n")
        for split in ("val", "ddi_hold"):
            pd.DataFrame({"image_id": ["u", "v"], "p_not_cancer": [1 - x for x in p],
                          "p_cancer": p}).to_csv(d / f"preds/{split}.csv", index=False)
    runs_dir, ledger = str(tmp_path / "runs"), tmp_path / "ledger.csv"
    out = make_blend(["panderm-a", "panderm-b"], "panderm-k", ["val"], runs_dir, ledger=ledger)
    assert pd.read_csv(out / "preds/val.csv")["p_cancer"].round(6).tolist() == [0.4, 0.2]
    with pytest.raises(SystemExit):                                             # a test set needs --final
        make_blend(["panderm-a", "panderm-b"], "panderm-k", ["ddi_hold"], runs_dir, ledger=ledger)
    make_blend(["panderm-a", "panderm-b"], "panderm-k", ["ddi_hold"], runs_dir, final=True, ledger=ledger)
    with pytest.raises(SystemExit):                                             # and is looked at once
        make_blend(["panderm-a", "panderm-b"], "panderm-k", ["ddi_hold"], runs_dir, final=True, ledger=ledger)



def test_extra_set_split_by_patient_60_20_20():
    """DDI-2-style split (section 12): by patient, stratified by cancer x skin type, near-duplicates
    of a validation / test image excluded and of a training image kept in training."""
    import numpy as np
    import pandas as pd
    from skincancer.data.split_extra import SETS, split_set
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"image_id": [f"i{k}" for k in range(n)], "group_id": [f"p{k // 2}" for k in range(n)],
                       "label_cancer": rng.choice(["cancer", "not_cancer"], n, p=[0.15, 0.85]),
                       "fst_bucket": rng.choice(["I-III", "IV", None], n)})
    dup_eval, dup_train = np.zeros(n, bool), np.zeros(n, bool)
    dup_eval[:2], dup_train[2:4] = True, True
    names, _, strata = SETS["ddi2"]
    out = split_set(df, names, [0.6, 0.2, 0.2], 2026, dup_eval, dup_train, strata)
    assert list(out["split"][:2]) == ["excluded"] * 2 and list(out["split"][2:4]) == ["train_extra"] * 2
    share = out["split"].value_counts(normalize=True)
    assert abs(share["train_extra"] - 0.6) < 0.03 and abs(share["ddi_val"] - 0.2) < 0.03 and abs(share["ddi_hold"] - 0.2) < 0.03
    assert pd.DataFrame({"g": df["group_id"], "s": out["split"]}).groupby("g")["s"].nunique().max() == 1


def test_new_validation_parts_are_not_test_only():
    from skincancer.runs import is_test_only
    assert not is_test_only("derm1m_val") and not is_test_only("ddi_val") and is_test_only("ddi_hold")


def test_skinnet_student_is_skinnet_from_random_weights():
    """SkinNet-KD's student (DECISIONS.md, section 19): SkinNet's network, 2.8M parameters, no outside weights."""
    from skincancer import runs
    from skincancer.models import SkinNet
    cfg = load_config("configs/skinnet-labels.yaml")
    m = runs.build_model(cfg)
    assert isinstance(m.backbone, SkinNet) and m.dim == 256
    assert 2.7e6 < sum(p.numel() for p in m.parameters()) < 2.9e6
    assert m(torch.randn(2, 3, 64, 64)).shape == (2, 2)
    blk = m.backbone.stages[0][0].eval()                                 # blocks start as the identity
    x = torch.rand(1, 32, 8, 8)
    assert torch.allclose(blk(x), x)
    for key, value in (("weights", "dermfm_zero"), ("grad_checkpointing", True), ("drop_path", 0.1)):
        bad = load_config("configs/skinnet-labels.yaml")
        bad["model"][key] = value
        with pytest.raises(ValueError):
            runs.build_model(bad)
    kd = load_config("configs/skinnet-kd.yaml")                         # one difference: the teacher
    assert {k: v for k, v in kd["train"].items() if k != "kd"} == cfg["train"] and kd["model"] == cfg["model"]
    assert kd["data"] == cfg["data"] and kd["train"]["kd"]["weight"] == 0.5


def test_sam_step_moves_weights_and_restores_batch_norm_once():
    from skincancer.regularize import sam_step
    import contextlib
    torch.manual_seed(0)
    m = Classifier(2, arch="skinnet", width=8, depths=[1, 1, 1, 1])
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    x, y = torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 0, 1])
    bn = next(mm for mm in m.modules() if isinstance(mm, torch.nn.BatchNorm2d))
    before = [p.detach().clone() for p in m.parameters()]
    n_before = int(bn.num_batches_tracked)
    m.train()
    out, loss = sam_step(m, lambda mm: (lambda o: (o, torch.nn.functional.cross_entropy(o, y)))(mm(x)), opt, scaler,
                         0.05, contextlib.nullcontext)
    assert out.shape == (4, 2) and torch.isfinite(loss)
    assert any(not torch.equal(a, b) for a, b in zip(before, m.parameters()))   # a step was taken
    assert bn.momentum == 0.1                                                    # momentum restored
    assert int(bn.num_batches_tracked) - n_before == 2                           # both passes counted, ...
    # ... but the second pass, at momentum 0, left the running statistics as the first pass set them


def test_distill_loss():
    from skincancer.regularize import distill_loss
    F = torch.nn.functional
    torch.manual_seed(0)
    logits, y = torch.randn(8, 2), torch.randint(0, 2, (8,))
    ce = F.cross_entropy(logits, y)
    # a teacher that is certain of the labels: the teacher's half is the labels' cross-entropy
    assert distill_loss(logits, ce, F.one_hot(y, 2).float(), 1.0) == pytest.approx(ce.item(), abs=1e-5)
    # a teacher that agrees with the student adds nothing
    same = torch.softmax(logits, 1)
    assert distill_loss(logits, ce, same, 0.5) == pytest.approx(0.5 * ce.item(), abs=1e-6)
    # at temperature T the student is softened by T and the teacher's part scaled by T^2
    T, pt = 2.0, torch.softmax(torch.randn(8, 2), 1)
    kl = F.kl_div(F.log_softmax(logits / T, 1), pt, reduction="batchmean")
    assert distill_loss(logits, ce, pt, 0.5, T) == pytest.approx(0.5 * ce.item() + 0.5 * T * T * kl.item(), abs=1e-5)


def test_teacher_sees_the_students_pixels_and_averages_its_runs(tmp_path):
    """SkinNet-KD's teacher (section 19): the student's normalisation undone, the teacher's applied;
    the runs' probabilities averaged; frozen; refuses runs that do not fit the student."""
    import yaml
    from skincancer import runs
    from skincancer.distill import Teacher
    student = load_config("configs/skinnet-labels.yaml")
    student["data"]["img_size"] = 64
    dirs = []
    for s in (0, 1):
        cfg = load_config("tests/configs/tiny_vit.yaml")
        cfg["data"]["norm"] = "half"
        torch.manual_seed(s)
        d = tmp_path / f"s{s}"
        d.mkdir()
        (d / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        torch.save(runs.build_model(cfg).state_dict(), d / "best.pt")
        dirs.append(str(d))
    t = Teacher(dirs, student, torch.device("cpu"))
    assert all(not p.requires_grad for m in t.models for p in m.parameters()) and not t.models[0].training
    raw = torch.rand(3, 3, 64, 64)                                       # pixels in [0, 1]
    mean, std = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    from skincancer.data.dataset import NORMS
    assert torch.allclose(mean.flatten(), torch.tensor(NORMS["imagenet"][0])) and torch.allclose(std.flatten(), torch.tensor(NORMS["imagenet"][1]))
    x = (raw - mean) / std                                                # as the student's loader gives it
    assert torch.allclose(t.to_teacher(x), (raw - 0.5) / 0.5, atol=1e-5)  # as DermFM-Zero's loader would
    p = t(x)
    expected = torch.stack([torch.softmax(m((raw - 0.5) / 0.5), 1) for m in t.models]).mean(0)
    assert p.shape == (3, 2) and torch.allclose(p.sum(1), torch.ones(3)) and torch.allclose(p, expected, atol=1e-5)
    wrong = dict(student, data=dict(student["data"], img_size=96))
    with pytest.raises(ValueError, match="px"):
        Teacher(dirs, wrong, torch.device("cpu"))
    with pytest.raises(ValueError):
        Teacher([], student, torch.device("cpu"))
