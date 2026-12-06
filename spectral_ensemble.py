import argparse
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def spectra(frame, bands, task):
    x = frame[bands].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("В спектральных каналах есть пропуски или бесконечности.")
    if task == "materials":
        total = x.sum(axis=1, keepdims=True)
        x = x / np.where(total != 0, total, 1)
    return x


def augment(x, seed):
    """Мягкое изменение формы спектра с повторной нормировкой."""
    rng = np.random.default_rng(seed)
    t = np.linspace(-1, 1, x.shape[1])
    slope, curve = rng.normal(0, 0.015, size=(2, len(x), 1))
    changed = x * np.clip(1 + slope * t + curve * (t**2 - 1 / 3), 0.9, 1.1)
    total = changed.sum(axis=1, keepdims=True)
    return changed / np.where(total != 0, total, 1)


def class_weights(y, classes):
    """По одному весу на класс, в порядке classes."""
    counts = np.bincount(np.searchsorted(classes, y), minlength=len(classes))
    return len(y) / (len(classes) * counts)


def sample_weights(y, classes):
    return class_weights(y, classes)[np.searchsorted(classes, y)]


def make_cnn(n_bands, n_classes):
    from torch import nn

    return nn.Sequential(
        nn.Conv1d(1, 16, kernel_size=7, padding=3),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Conv1d(16, 32, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.MaxPool1d(2),
        nn.Flatten(),
        nn.Linear(32 * (n_bands // 4), 32),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(32, n_classes),
    )


def fit_cnn(x, y, classes):
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(2)
    scaler = StandardScaler().fit(x)
    xx = torch.tensor(scaler.transform(x), dtype=torch.float32).unsqueeze(1)
    yy = torch.tensor(np.searchsorted(classes, y), dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(xx, yy), batch_size=128, shuffle=True
    )
    model = make_cnn(x.shape[1], len(classes))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights(y, classes), dtype=torch.float32)
    )
    model.train()
    for _ in range(25):
        for batch, target in loader:
            optimizer.zero_grad()
            loss_fn(model(batch), target).backward()
            optimizer.step()

    # Храним обычные массивы, чтобы joblib не зависел от класса модели.
    state = {name: value.detach().cpu().numpy() for name, value in model.state_dict().items()}
    return {"scaler": scaler, "state": state}


def cnn_probabilities(fitted, x, classes):
    import torch

    model = make_cnn(x.shape[1], len(classes))
    model.load_state_dict({name: torch.from_numpy(v) for name, v in fitted["state"].items()})
    model.eval()
    xx = torch.tensor(fitted["scaler"].transform(x), dtype=torch.float32).unsqueeze(1)
    with torch.inference_mode():
        return torch.softmax(model(xx), dim=1).numpy()


def fit_component(name, x, y, classes):
    if name.startswith("lr_"):
        k = int(name.split("_")[1])
        return [make_pipeline(
            SelectKBest(f_classif, k=k),
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1500),
        ).fit(x, y, logisticregression__sample_weight=sample_weights(y, classes))]

    if name.startswith("cat_"):
        depth = int(name.split("_")[1])
        return [CatBoostClassifier(
            iterations=250, depth=depth, learning_rate=0.08,
            random_seed=42, thread_count=4, verbose=False, allow_writing_files=False,
        ).fit(x, y, sample_weight=sample_weights(y, classes))]

    if name == "cnn":
        return fit_cnn(x, y, classes)

    scaler = StandardScaler().fit(x)
    scaled = scaler.transform(x)
    models = []
    for seed, layers in [(42, (64, 32)), (43, (48,))]:
        xx, yy = scaled, y
        if name == "mlp_aug":
            xx = np.vstack([scaled, scaler.transform(augment(x, seed))])
            yy = np.concatenate([y, y])
        net = MLPClassifier(
            hidden_layer_sizes=layers, alpha=0.01, batch_size=128,
            max_iter=120, random_state=seed,
        ).fit(xx, yy, sample_weight=sample_weights(yy, classes))
        models.append(make_pipeline(scaler, net))
    return models


def component_probabilities(name, fitted, x, classes):
    if name == "cnn":
        return cnn_probabilities(fitted, x, classes)
    result = np.zeros((len(x), len(classes)))
    for model in fitted:
        columns = np.searchsorted(classes, model.classes_)
        result[:, columns] += model.predict_proba(x)
    return result / len(fitted)


def average_probabilities(probabilities, members):
    return np.mean([probabilities[name] for name in members], axis=0)


def variants_for(task, cnn):
    if task == "objects":
        variants = {
            "LR-100": ("lr_100",),
            "CatBoost depth 5": ("cat_5",),
            "CatBoost depth 6": ("cat_6",),
            "LR + CatBoost": ("lr_100", "cat_5"),
            "LR + CatBoost depth 6": ("lr_100", "cat_6"),
        }
        if cnn:
            variants.update({
                "CNN": ("cnn",),
                "LR + CatBoost + CNN": ("lr_100", "cat_5", "cnn"),
                "LR + CatBoost depth 6 + CNN": ("lr_100", "cat_6", "cnn"),
            })
        return variants

    return {
        "LR-10": ("lr_10",),
        "LR-20": ("lr_20",),
        "LR-30": ("lr_30",),
        "LR mean": ("lr_10", "lr_20", "lr_30"),
        "MLP": ("mlp",),
        "MLP augmented": ("mlp_aug",),
        "CatBoost": ("cat_5",),
        "LR-10 + MLP": ("lr_10", "mlp"),
        "LR-10 + MLP augmented": ("lr_10", "mlp_aug"),
        "LR-10 + CatBoost": ("lr_10", "cat_5"),
        "MLP + CatBoost": ("mlp", "cat_5"),
        "MLP augmented + CatBoost": ("mlp_aug", "cat_5"),
        "LR-10 + MLP + CatBoost": ("lr_10", "mlp", "cat_5"),
        "LR-10 + MLP augmented + CatBoost": ("lr_10", "mlp_aug", "cat_5"),
    }


def evaluate(x, y, days, classes, variants):
    names = sorted({name for members in variants.values() for name in members})
    oof = {name: np.empty((len(x), len(classes))) for name in names}

    for day in sorted(np.unique(days)):
        check = days == day
        if not np.array_equal(np.unique(y[~check]), classes):
            raise ValueError(f"Без дня {day} в обучении пропадает класс.")
        print(f"Отложенный день {day}: {check.sum()} строк", flush=True)
        for name in names:
            fitted = fit_component(name, x[~check], y[~check], classes)
            oof[name][check] = component_probabilities(name, fitted, x[check], classes)

    scores = []
    for label, members in variants.items():
        pred = classes[average_probabilities(oof, members).argmax(axis=1)]
        scores.append({
            "variant": label,
            "macro_f1": f1_score(y, pred, labels=classes, average="macro"),
            "accuracy": accuracy_score(y, pred),
        })

    table = pd.DataFrame(scores).sort_values("macro_f1", ascending=False, kind="stable")
    winner = table.iloc[0]["variant"]
    pred = classes[average_probabilities(oof, variants[winner]).argmax(axis=1)]
    per_day = []
    for day in sorted(np.unique(days)):
        check = days == day
        per_day.append({
            "day": day,
            "rows": int(check.sum()),
            "macro_f1": f1_score(
                y[check], pred[check], labels=np.unique(y[check]), average="macro"
            ),
        })
    return table, pd.DataFrame(per_day), variants[winner]


def predict_csv(bundle, input_path, output_dir):
    frame = pd.read_csv(input_path, dtype={"id": str})
    if frame.empty or frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError("Входной CSV должен содержать строки с уникальными id.")

    task, classes = bundle["task"], bundle["classes"]
    x = spectra(frame, bundle["bands"], task)
    scores = {
        name: component_probabilities(name, fitted, x, classes)
        for name, fitted in bundle["components"].items()
    }
    probabilities = average_probabilities(scores, bundle["members"])
    labels = classes[probabilities.argmax(axis=1)]
    submission = pd.DataFrame({"id": frame["id"], "label": labels})
    submission.to_csv(output_dir / f"submission_{task}.csv", index=False)

    details = pd.DataFrame(probabilities, columns=classes)
    details.insert(0, "id", frame["id"])
    details["label"] = labels
    details.to_csv(output_dir / f"probabilities_{task}.csv", index=False)
    print(f"Предсказаний: {len(submission)}\n{submission['label'].value_counts()}")


def main(task):
    parser = argparse.ArgumentParser(description=f"Модели для задачи {task}.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("ensemble_results") / task)
    parser.add_argument("--predict", type=Path, help="Новый CSV для сохранённой модели")
    if task == "objects":
        parser.add_argument("--cnn", action="store_true", help="Добавить 1D-CNN (PyTorch)")
    args = parser.parse_args()
    model_path = args.out_dir / f"{task}.joblib"

    with threadpool_limits(limits=1):
        if args.predict is not None:
            bundle = joblib.load(model_path)
            if "members" not in bundle:
                parser.error("Это модель из предыдущей версии. Сначала переобучите её без --predict.")
            prediction_dir = args.out_dir / "prediction"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            predict_csv(bundle, args.predict, prediction_dir)
            return

        train = pd.read_csv(args.data_dir / f"train_{task}.csv")
        if task == "materials":
            train = train.loc[train["label"] != "MIXED"].copy()

        bands = [column for column in train if column.startswith("band_")]
        x = spectra(train, bands, task)
        y = train["label"].to_numpy()
        days = train["capture_group"].str.split("_").str[0].to_numpy()
        classes = np.unique(y)
        cnn = getattr(args, "cnn", False)
        if cnn:
            try:
                version("torch")
            except ImportError as error:
                parser.error(f"Для --cnn установите torch: {error}")

        table, day_scores, members = evaluate(x, y, days, classes, variants_for(task, cnn))
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"Выбранные модели: {', '.join(members)}", flush=True)
        bundle = {
            "task": task, "bands": bands, "classes": classes, "members": members,
            "components": {
                name: fit_component(name, x, y, classes) for name in members
            },
        }

        args.out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out_dir / "scores.csv", index=False)
        day_scores.to_csv(args.out_dir / "scores_by_day.csv", index=False)
        joblib.dump(bundle, model_path)
        predict_csv(
            joblib.load(model_path), args.data_dir / f"input_{task}.csv", args.out_dir
        )
        packages = ["numpy", "pandas", "scikit-learn", "catboost", "joblib", "threadpoolctl"]
        if "cnn" in members:
            packages.append("torch")
        versions = "\n".join(f"{package}=={version(package)}" for package in packages)
        (args.out_dir / "versions.txt").write_text(versions + "\n", encoding="utf-8")
