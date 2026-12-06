"""Tahap G: fine-tuning IndoBERT (indobenchmark/indobert-base-p2) sesuai BAB 3.

    python src/train_indobert.py --mode smoke      # uji cepat: 64 sampel, 1 epoch (boleh di CPU)
    python src/train_indobert.py --mode tune       # 6 konfigurasi (3 LR x 2 batch) x 4 epoch, eval val tiap epoch
    python src/train_indobert.py --mode final      # konfigurasi terbaik x 5 seed, skor di test

Detail:
- AutoModelForSequenceClassification = satu linear layer di atas representasi [CLS] (pooled) [7].
- max_length 128, dynamic padding, class-weighted cross-entropy (bobot N / (K * n_c) dari train).
- AdamW, weight decay 0.01, warmup 10%, linear decay, fp16 jika GPU.
- Tuning hemat: tiap (LR, batch) dilatih 4 epoch; epoch dengan macro-F1 validation tertinggi dipilih.
- Final: dilatih ulang dengan epoch terpilih untuk 5 seed; model dari seed dengan macro-F1
  VALIDATION terbaik disimpan untuk memprediksi korpus (test tidak dipakai untuk memilih).
- Tuning bisa dilanjutkan jika terputus: konfigurasi yang sudah ada di indobert_tuning.csv dilewati.
"""
from __future__ import annotations

import argparse
import gc
import math
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

from common import (ID2LABEL, LABEL2ID, LABELS, METRICS, MODELS, PARAMS, PREDS, PROCESSED,
                    compute_metrics, confusion, ensure_dirs, load_json, save_json, set_seed)

CFG = PARAMS["indobert"]


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[i])
        return item


def load_split(name: str, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / f"{name}.csv", dtype={"comment_id": str}, keep_default_na=False)
    if limit:
        per = max(1, limit // len(LABELS))
        df = pd.concat([g.sample(min(len(g), per), random_state=0) for _, g in df.groupby("label")])
    return df.reset_index(drop=True)


def class_weights(y: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(LABELS)).astype(float)
    counts[counts == 0] = 1.0
    return torch.tensor(len(y) / (len(LABELS) * counts), dtype=torch.float)


def per_device_batch(batch: int) -> tuple[int, int]:
    cap = CFG.get("max_per_device_batch", "auto")
    if cap == "auto":
        cap = 32
        if torch.cuda.is_available():
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            cap = 16 if vram < 10 else 32
    cap = int(cap)
    if batch <= cap:
        return batch, 1
    return cap, batch // cap  # batch efektif tetap sama lewat gradient accumulation


def local_base(checkpoint: str) -> str:
    """Simpan salinan lokal model dasar (format safetensors) sekali saja.

    Repo indobenchmark hanya punya pytorch_model.bin, sehingga transformers mengunduh ulang
    konversi safetensors (~500 MB) di latar belakang setiap kali model dimuat. Dengan salinan
    lokal, tune (6x) dan final (5x) memuat dari disk tanpa unduhan.
    """
    from pathlib import Path
    if Path(checkpoint).exists():
        return checkpoint
    from transformers import AutoModel, AutoTokenizer
    dst = MODELS / "_base" / checkpoint.replace("/", "__")
    if not (dst / "config.json").exists():
        print(f"Menyimpan salinan lokal {checkpoint} -> {dst} (sekali saja)")
        try:
            m = AutoModel.from_pretrained(checkpoint, use_safetensors=False)  # tanpa kepala klasifikasi
        except TypeError:
            m = AutoModel.from_pretrained(checkpoint)
        dst.mkdir(parents=True, exist_ok=True)
        m.save_pretrained(dst, safe_serialization=True)
        AutoTokenizer.from_pretrained(checkpoint).save_pretrained(dst)
        del m
    return str(dst)


def build_trainer(checkpoint, tok, train_ds, val_ds, weights, lr, batch, epochs, seed, out_dir):
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer,
                              TrainingArguments)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits, labels, weight=weights.to(outputs.logits.device))
            return (loss, outputs) if return_outputs else loss

    def metrics_fn(ev):
        logits, labels = ev
        return compute_metrics(labels, np.argmax(logits, axis=-1))

    set_seed(seed)  # inisialisasi classification head bergantung pada seed
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    bs, accum = per_device_batch(batch)
    steps_per_epoch = math.ceil(len(train_ds) / (bs * accum))
    warmup = int(math.ceil(steps_per_epoch * epochs * CFG["warmup_ratio"]))  # 10% dari total langkah
    args = TrainingArguments(
        output_dir=str(out_dir), learning_rate=lr, per_device_train_batch_size=bs,
        gradient_accumulation_steps=accum, per_device_eval_batch_size=64, num_train_epochs=epochs,
        weight_decay=CFG["weight_decay"], warmup_steps=warmup, lr_scheduler_type="linear",
        eval_strategy="epoch", save_strategy="no", logging_strategy="epoch", report_to="none",
        seed=seed, data_seed=seed, fp16=torch.cuda.is_available(), dataloader_num_workers=0,
        disable_tqdm=False,
    )
    return WeightedTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                           data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics_fn)


def free(*objs):
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def prepare(checkpoint: str, limit: int | None):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(checkpoint)
    splits = {n: load_split(n, limit) for n in ("train", "val", "test")}
    ds, enc_len = {}, {}
    for n, d in splits.items():
        full = tok(d["bert_text"].tolist(), truncation=False)
        enc_len[n] = np.array([len(x) for x in full["input_ids"]])
        enc = tok(d["bert_text"].tolist(), truncation=True, max_length=CFG["max_length"])
        ds[n] = TextDataset(enc, d["label"].map(LABEL2ID).values)
    trunc = {n: float((l > CFG["max_length"]).mean()) for n, l in enc_len.items()}
    stats = {"max_length": CFG["max_length"], "persen_terpotong": trunc,
             "median_token": {n: float(np.median(l)) for n, l in enc_len.items()},
             "p95_token": {n: float(np.percentile(l, 95)) for n, l in enc_len.items()}}
    return tok, splits, ds, stats


def mode_tune(checkpoint, tok, ds, weights, smoke=False):
    path = METRICS / ("indobert_tuning_smoke.csv" if smoke else "indobert_tuning.csv")
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    lrs = [float(x) for x in CFG["learning_rates"]]
    bss = [int(x) for x in CFG["batch_sizes"]]
    epochs, seed = (1, CFG["tuning_seed"]) if smoke else (int(CFG["max_epochs"]), CFG["tuning_seed"])
    if smoke:
        lrs, bss = lrs[:1], bss[:1]
    for lr in lrs:
        for bs in bss:
            if len(done) and ((done["lr"] == lr) & (done["batch_size"] == bs)).any():
                print(f"[lewati] lr={lr} batch={bs} sudah ada")
                continue
            t0 = time.time()
            tr = build_trainer(checkpoint, tok, ds["train"], ds["val"], weights, lr, bs, epochs, seed,
                               MODELS / "_tmp")
            tr.train()
            rows = [{"lr": lr, "batch_size": bs, "epoch": int(round(h["epoch"])),
                     "val_macro_f1": h["eval_macro_f1"], "val_accuracy": h["eval_accuracy"],
                     "val_netral_f1": h.get("eval_netral_f1"), "menit": round((time.time() - t0) / 60, 2)}
                    for h in tr.state.log_history if "eval_macro_f1" in h]
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(path, index=False)
            print(pd.DataFrame(rows).round({"val_macro_f1": 4, "val_accuracy": 4, "val_netral_f1": 4}).to_string(index=False))
            free(tr)
    shutil.rmtree(MODELS / "_tmp", ignore_errors=True)
    best = done.sort_values(["val_macro_f1", "epoch"], ascending=[False, True]).iloc[0]
    best_cfg = {"lr": float(best["lr"]), "batch_size": int(best["batch_size"]), "epochs": int(best["epoch"]),
                "val_macro_f1": float(best["val_macro_f1"])}
    if not smoke:
        save_json(best_cfg, METRICS / "indobert_best_config.json")
    print("\nTabel tuning (macro-F1 validation):")
    print(done.pivot_table(index=["lr", "batch_size"], columns="epoch", values="val_macro_f1").round(4).to_string())
    print(f"Konfigurasi terbaik: {best_cfg}")
    return best_cfg


def mode_final(checkpoint, tok, splits, ds, weights, best_cfg, seeds, smoke=False):
    tag = "_smoke" if smoke else ""
    results, best_val, best_seed = [], -1.0, None
    for seed in seeds:
        out_dir = MODELS / f"_seed{seed}"
        tr = build_trainer(checkpoint, tok, ds["train"], ds["val"], weights, best_cfg["lr"],
                           best_cfg["batch_size"], best_cfg["epochs"], seed, out_dir)
        tr.train()
        val_pred = np.argmax(tr.predict(ds["val"]).predictions, axis=-1)
        test_pred = np.argmax(tr.predict(ds["test"]).predictions, axis=-1)
        vm = compute_metrics(ds["val"].labels, val_pred)
        tm = compute_metrics(ds["test"].labels, test_pred)
        tm.update({"seed": seed, "val_macro_f1": vm["macro_f1"],
                   "confusion_matrix": confusion(ds["test"].labels, test_pred)})
        results.append(tm)
        splits["test"].assign(pred=[ID2LABEL[p] for p in test_pred])[
            ["comment_id", "text", "label", "pred"]].to_csv(PREDS / f"test_indobert_seed{seed}{tag}.csv", index=False)
        print(f"seed {seed}: val macro-F1 {vm['macro_f1']:.4f} | test macro-F1 {tm['macro_f1']:.4f} "
              f"| test acc {tm['accuracy']:.4f}")
        if vm["macro_f1"] > best_val:
            best_val, best_seed = vm["macro_f1"], seed
            dest = MODELS / f"indobert_best{tag}"
            shutil.rmtree(dest, ignore_errors=True)
            tr.save_model(str(dest))
            tok.save_pretrained(str(dest))
        free(tr)
        shutil.rmtree(out_dir, ignore_errors=True)

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion_matrix"} for r in results])
    num = df.drop(columns=["seed"])
    summary = {"config": best_cfg, "seeds": seeds, "best_seed_by_val": best_seed,
               "mean": num.mean().to_dict(), "std": num.std(ddof=1).fillna(0).to_dict(), "per_seed": results}
    save_json(summary, METRICS / f"indobert_seeds{tag}.json")
    print(f"\nIndoBERT TEST ({len(seeds)} seed): macro-F1 {summary['mean']['macro_f1']:.4f} ± "
          f"{summary['std']['macro_f1']:.4f} | accuracy {summary['mean']['accuracy']:.4f} ± "
          f"{summary['std']['accuracy']:.4f} | F1 netral {summary['mean']['netral_f1']:.4f} ± "
          f"{summary['std']['netral_f1']:.4f}")
    print(f"Model disimpan (seed terbaik di validation = {best_seed}): outputs/models/indobert_best{tag}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "tune", "final"], required=True)
    ap.add_argument("--checkpoint", default=CFG["checkpoint"], help="hanya untuk uji; penelitian pakai default")
    ap.add_argument("--smoke-n", type=int, default=64)
    args = ap.parse_args()
    ensure_dirs()
    print(f"torch.cuda.is_available() = {torch.cuda.is_available()}"
          + (f" | GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    if args.mode != "smoke" and not torch.cuda.is_available():
        print("PERINGATAN: tidak ada GPU. Training penuh di CPU akan sangat lama.")

    smoke = args.mode == "smoke"
    args.checkpoint = local_base(args.checkpoint)
    tok, splits, ds, stats = prepare(args.checkpoint, args.smoke_n if smoke else None)
    if not smoke:
        save_json(stats, METRICS / "indobert_token_stats.json")
    print(f"Komentar terpotong di {CFG['max_length']} token: "
          + ", ".join(f"{k} {v:.1%}" for k, v in stats["persen_terpotong"].items()))
    weights = class_weights(ds["train"].labels)
    print("Class weights: " + ", ".join(f"{ID2LABEL[i]}={w:.3f}" for i, w in enumerate(weights.tolist())))

    if smoke:
        best = mode_tune(args.checkpoint, tok, ds, weights, smoke=True)
        mode_final(args.checkpoint, tok, splits, ds, weights, best, [CFG["final_seeds"][0]], smoke=True)
        print("SMOKE TEST OK")
    elif args.mode == "tune":
        mode_tune(args.checkpoint, tok, ds, weights)
    else:
        p = METRICS / "indobert_best_config.json"
        if not p.exists():
            sys.exit("Jalankan --mode tune dulu.")
        mode_final(args.checkpoint, tok, splits, ds, weights, load_json(p), [int(s) for s in CFG["final_seeds"]])


if __name__ == "__main__":
    main()
