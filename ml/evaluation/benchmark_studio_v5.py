"""Select on development/validation, then audit untouched application and dataset splits."""
import argparse
import base64
import io
import json
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

from ml.evaluation.benchmark_studio import captured_cases, scan_cases, synthetic_cases
from ml.models.cnn import InkSenseCNN
from ml.recognition.engine import RecognitionEngine
from ml.recognition.v5 import CLASSES, augment_batch, fuse_digits, views_for
from ml.training.finetune_studio_v5 import SEED, application_samples, pool, to_tensor, validation_ids

ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("standard", "stroke", "larger", "center", "multiview")


def tensor_for(engine, image, adaptive):
    with_alpha = image.convert("RGBA")
    rgb = Image.alpha_composite(Image.new("RGBA", with_alpha.size, "white"), with_alpha).convert("RGB")
    route = engine.input_profile(rgb) if adaptive else "baseline"
    return engine.processors[route].preprocess(rgb)["tensor"]


def cache_inputs(engine, cases):
    preprocessed = []
    for label, image, name, _ in cases:
        variants = []
        for adaptive in (False, True):
            start = time.perf_counter()
            try:
                pixels = tensor_for(engine, image, adaptive)
            except ValueError:
                pixels = None
            variants.append((pixels, 1000 * (time.perf_counter() - start)))
        preprocessed.append((CLASSES.index(label), name, variants))
    return preprocessed


def logits(model, batch):
    with torch.inference_mode():
        return torch.cat([model(part) for part in batch.split(256)])


def fit_temperature(logit, labels):
    labels = torch.as_tensor(labels.astype(np.int64))
    grid = np.unique(np.r_[np.geomspace(.65, 3.0, 65), 1.0])
    with torch.inference_mode():
        losses = [torch.nn.functional.cross_entropy(logit / float(t), labels).item() for t in grid]
    return float(grid[int(np.argmin(losses))])


def stats(probabilities, labels, times, names=None):
    if not len(labels):
        return {"samples": 0}
    ranks = np.argsort(-probabilities, axis=1)[:, :5]
    confidence = probabilities[np.arange(len(labels)), ranks[:, 0]]
    valid = confidence > 0
    for row in ranks[~valid]:
        row[:] = -1
    predicted = ranks[:, 0]
    correct = predicted == labels
    present = np.unique(labels)
    precision, recall, f1, support = precision_recall_fscore_support(labels, predicted, labels=present, zero_division=0)
    calibration = []
    for low, high in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        group = (confidence >= low) & ((confidence <= high) if high == 1 else (confidence < high))
        if group.any():
            calibration.append({"samples": int(group.sum()), "confidence": float(confidence[group].mean()),
                                "accuracy": float(correct[group].mean())})
    report = {
        "samples": len(labels), "accuracy": float(correct.mean()), "macro_f1": float(f1.mean()),
        "top3": float((ranks[:, :3] == labels[:, None]).any(1).mean()),
        "top5": float((ranks == labels[:, None]).any(1).mean()),
        "ece": sum(row["samples"] * abs(row["accuracy"] - row["confidence"]) for row in calibration) / len(labels),
        "calibration": calibration, "rejected": int((~valid).sum()),
        "category_accuracy": {key: float(correct[mask].mean()) for key,mask in
            (("digits",labels < 10),("uppercase",(labels >= 10)&(labels < 36)),("lowercase",labels >= 36)) if mask.any()},
        "per_class": {CLASSES[index]: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                      for index,p,r,f,n in zip(present,precision,recall,f1,support)},
        "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times,95)),
        "latency_samples": len(times),
    }
    if names:
        rows = [{"fixture": name, "expected": CLASSES[label], "prediction": CLASSES[pred] if pred >= 0 else None,
                 "confidence": float(conf), "top5": [CLASSES[i] for i in rank if i >= 0]}
                for name,label,pred,conf,rank in zip(names,labels,predicted,confidence,ranks)]
        if len(rows) <= 30:
            report["examples"] = rows
        report["failures"] = [row for row in rows if row["expected"] != row["prediction"]][:24]
    return report


class Evaluator:
    def __init__(self, engine, candidate, temperatures):
        self.engine = engine
        self.candidate = candidate
        self.temperatures = temperatures

    def predict_views(self, pixels, model, variant, fusion=False):
        # Pixels here contain explicit input views grouped by example.
        shape = pixels.shape
        primary = self.candidate if model == "v5" else self.engine.models["characters"]
        temperature = self.temperatures["emnist"] if model == "v5" else 1.
        primary_probabilities = (logits(primary, pixels.flatten(0, 1)) / temperature).softmax(1).view(shape[0], shape[1], 62)
        result = primary_probabilities[:, 0]
        if variant == "multiview":
            result = .5 * result + .5 * primary_probabilities[:, 1:].mean(1)
        if fusion:
            specialist = self.engine.models["digits"]
            digit_probabilities = (logits(specialist, pixels[:, 0]) / self.temperatures["mnist"]).softmax(1)
            result = fuse_digits(result, digit_probabilities)
        return result

    def dataset(self, x, y, model, variant, fusion=False):
        if not len(y):
            return {"samples": 0}
        collected = []
        for group in x.split(256):
            views = group[:,None] if variant == "standard" else torch.stack([views_for(i[None], variant) for i in group])
            collected.append(self.predict_views(views, model, variant, fusion).numpy())
        # Per-example latency, including the input view transform, sampled across the set.
        times = []
        for index in np.linspace(0, len(y) - 1, min(128, len(y)), dtype=int):
            t = time.perf_counter()
            self.predict_views(views_for(x[index:index+1], variant)[None], model, variant, fusion)
            times.append((time.perf_counter()-t)*1000)
        return stats(np.concatenate(collected), np.asarray(y), times)

    def application(self, cases, key, variant="standard", fusion=False):
        if not cases:
            return {"samples":0}
        probabilities, labels, times, names = [], [], [], []
        for label, name, inputs in cases:
            pixels, preprocess_ms = inputs[int(key != "original_v3")]
            start = time.perf_counter()
            result = np.zeros(62, dtype=np.float32) if pixels is None else self.predict_views(
                views_for(pixels, variant)[None], "v5" if key == "v5" else "v3", variant, fusion)[0].numpy()
            times.append(preprocess_ms + (time.perf_counter()-start)*1000)
            probabilities.append(result)
            labels.append(label)
            names.append(name)
        return stats(np.stack(probabilities), np.asarray(labels), times, names)


def fit_audit_native(evaluator, data, variant, fused):
    images, labels = pool(data, train=False)
    outputs, times = [], []
    for first in range(0, len(labels), 1024):
        group = to_tensor(images, np.arange(first,min(len(labels),first+1024)))
        inputs = group[:,None] if variant == "standard" else torch.stack([views_for(i[None],variant) for i in group])
        outputs.append(evaluator.predict_views(inputs, "v5", variant, fused).numpy())
    for index in np.linspace(0, len(labels)-1, 128, dtype=int):
        pixels = to_tensor(images,np.array([index]))
        t = time.perf_counter()
        evaluator.predict_views(views_for(pixels,variant)[None],"v5",variant,fused)
        times.append(1000*(time.perf_counter()-t))
    return stats(np.concatenate(outputs),np.asarray(labels),times)


def saved_cases(history):
    if not history.is_file():
        return []
    cases = []
    with sqlite3.connect(history.resolve().as_uri() + "?mode=ro", uri=True) as db:
        # These are the two previously recovered, explicitly user-labeled reports.
        for record,label in ((9,"H"),(10,"4")):
            row = db.execute("SELECT payload FROM history WHERE id=? AND kind='character'", (record,)).fetchone()
            if not row:
                continue
            source = json.loads(row[0]).get("preprocessing",{}).get("grayscale")
            if source:
                img = Image.open(io.BytesIO(base64.b64decode(source.split(",",1)[1]))).convert("RGBA")
                cases.append((label,img,f"previously-verified-{record}","reported"))
    return cases


def brief(name, rows):
    parts = [f"{k}={v['accuracy']:.4f}/{v['macro_f1']:.4f}" for k,v in rows.items() if v["samples"]]
    print(name, " ".join(parts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--samples", type=Path, default=ROOT/"runtime/studio-samples")
    parser.add_argument("--history", type=Path, default=ROOT/"runtime/history.sqlite3")
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--official", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    engine = RecognitionEngine()
    candidate = InkSenseCNN(62).eval()
    candidate.load_state_dict(torch.load(args.training/"candidate.pth",weights_only=True,map_location="cpu"))
    images, labels = pool(args.data)
    selection_ids,calibration_ids,audit_ids = validation_ids(labels)
    cal = to_tensor(images,calibration_ids)
    cal = torch.cat((cal,augment_batch(cal,torch.Generator().manual_seed(SEED+3),amount=1)))
    cal_y = np.tile(labels[calibration_ids],2)
    digit_mask = cal_y < 10
    temperatures = {"emnist":fit_temperature(logits(candidate,cal),cal_y),
                    "mnist":fit_temperature(logits(engine.models["digits"],cal[digit_mask]),cal_y[digit_mask])}
    evaluator = Evaluator(engine,candidate,temperatures)
    native = to_tensor(images,selection_ids)
    shift = augment_batch(native,torch.Generator().manual_seed(SEED+2),amount=1)
    fixed = {"native":(native,labels[selection_ids]),"shifted":(shift,labels[selection_ids])}
    clean_cases = list(synthetic_cases())
    scan = list(scan_cases())
    app = {"clean":cache_inputs(engine,[case for case in clean_cases if case[3]=="dev"]),
           "scan":cache_inputs(engine,[case for case in scan if case[3]=="dev"]),
           "development":cache_inputs(engine,list(captured_cases(args.samples,"development")))}
    baseline = {name:evaluator.dataset(x,y,"v3","standard") for name,(x,y) in fixed.items()}
    baseline.update({name:evaluator.application(cases,"v4") for name,cases in app.items()})
    brief("V4 validation:",baseline)
    variants = {}
    for variant in VARIANTS:
        runs = {name:evaluator.dataset(x,y,"v5",variant) for name,(x,y) in fixed.items()}
        runs.update({name:evaluator.application(cases,"v5",variant) for name,cases in app.items()})
        variants[variant] = runs
        brief(variant,runs)

    def acceptable(record):
        return (record["native"]["accuracy"] >= baseline["native"]["accuracy"]-.012
                and record["native"]["macro_f1"] >= baseline["native"]["macro_f1"]-.015
                and record["shifted"]["macro_f1"] >= baseline["shifted"]["macro_f1"]+.004
                and record["clean"]["macro_f1"] >= baseline["clean"]["macro_f1"]-.015
                and record["scan"]["macro_f1"] >= baseline["scan"]["macro_f1"]-.02
                and (not record["development"]["samples"] or record["development"]["accuracy"] >= baseline["development"]["accuracy"]))

    def quality(record):
        return sum(record[key]["macro_f1"] * weight for key,weight in
                   (("native",.33),("shifted",.39),("clean",.18),("scan",.10)))

    eligible = [variant for variant,runs in variants.items() if acceptable(runs)]
    best = max(eligible or VARIANTS,key=lambda key:quality(variants[key]))
    fused = {name:evaluator.dataset(x,y,"v5",best,True) for name,(x,y) in fixed.items()}
    fused.update({name:evaluator.application(cases,"v5",best,True) for name,cases in app.items()})
    brief(f"specialist with {best}:", fused)
    use_fusion = (bool(eligible) and acceptable(fused) and quality(fused) >= quality(variants[best])+.004
                  and fused["clean"]["macro_f1"] >= variants[best]["clean"]["macro_f1"]
                  and fused["development"].get("accuracy",0) >= variants[best]["development"].get("accuracy",0))
    decision = {"production":"v5" if eligible else "v4", "variant":best, "fusion":use_fusion,
                "temperatures":temperatures, "eligible":eligible}
    # Lock selection before opening independent application cohorts or official test IDX.
    (args.output/"deployment.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    print("Frozen selection:",decision,flush=True)
    report = {"decision":decision,"selection":{"v4":baseline,"v5_variants":variants,"specialist":fused}}
    audit_x = to_tensor(images,audit_ids)
    audit = {"native":(audit_x,labels[audit_ids]),
             "shifted":(augment_batch(audit_x,torch.Generator().manual_seed(SEED+4),amount=1),labels[audit_ids])}
    suites = {"clean_holdout":[case for case in clean_cases if case[3]=="holdout"],
              "scan_holdout":[case for case in scan if case[3]=="holdout"],
              "browser_synthetic":list(captured_cases(args.samples,"browser")),
              "human_heldout":list(captured_cases(args.samples,"heldout")),
              "previously_reported":saved_cases(args.history)}
    report["audit"] = {}
    for key,(pixels,expected) in audit.items():
        report["audit"][key] = {
            "v4":evaluator.dataset(pixels,expected,"v3","standard"),
            "v5":evaluator.dataset(pixels,expected,"v5",best),
            "v5_specialist":evaluator.dataset(pixels,expected,"v5",best,True),
        }
        brief("Audit "+key,report["audit"][key])
    for key, cases in suites.items():
        cached = cache_inputs(engine,cases)
        report["audit"][key] = {
            "original_v3":evaluator.application(cached,"original_v3"),
            "v4":evaluator.application(cached,"v4"),
            "v5":evaluator.application(cached,"v5",best),
            "v5_specialist":evaluator.application(cached,"v5",best,True),
        }
        brief("Audit "+key,report["audit"][key])
    if args.official:
        report["official_independent_v5"] = fit_audit_native(evaluator,args.data,best,use_fusion)
        brief("Official test after selection:",{"V5":report["official_independent_v5"]})
    audit_candidate = "v5_specialist" if use_fusion else "v5"
    limits = (("native","accuracy",.015),("shifted","macro_f1",.0),
              ("clean_holdout","macro_f1",.028),("scan_holdout","macro_f1",.035))
    blocked = [f"{cohort} {metric}" for cohort,metric,tolerance in limits
               if report["audit"][cohort][audit_candidate][metric] < report["audit"][cohort]["v4"][metric] - tolerance]
    if args.official:
        legacy = json.loads((ROOT/"artifacts/emnist_v3/test_metrics.json").read_text())
        final = report["official_independent_v5"]
        for metric,tolerance in (("accuracy",.012),("macro_f1",.015)):
            if final[metric] < legacy[metric]-tolerance:
                blocked.append(f"official {metric}")
    # This is a release guard, never a search over alternative profiles on audit data.
    release = {**decision,"production":"v4" if blocked else decision["production"],"audit_blocks":blocked}
    report["release"] = release
    (args.output/"deployment.json").write_text(json.dumps(release,indent=2),encoding="utf-8")
    print("Release decision:",release,flush=True)
    (args.output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    main()

