import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def read_spectra(frame, bands):
    x = frame[bands].to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("В спектральных каналах есть пропуски или бесконечности.")
    return x


def prepare_spectra(x, task):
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


def component_features(name, x):
    if name.startswith("lr_log_"):
        # Умеренно сжимаем каналы с большим вкладом в нормированный спектр.
        return np.log1p(x.shape[1] * x)
    return x


def fit_component(name, x, y, classes):
    x = component_features(name, x)
    if name.startswith("lr_"):
        channels = name.rsplit("_", 1)[1]
        k = "all" if channels == "all" else int(channels)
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
    x = component_features(name, x)
    result = np.zeros((len(x), len(classes)))
    for model in fitted:
        columns = np.searchsorted(classes, model.classes_)
        if name.startswith("cat_"):
            result[:, columns] += model.predict_proba(x, thread_count=4)
        else:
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
        "LR all bands": ("lr_all",),
        "LR-10 log spectrum": ("lr_log_10",),
        "LR mean": ("lr_10", "lr_20", "lr_30"),
        "LR mean + MLP": ("lr_10", "lr_20", "lr_30", "mlp"),
        "LR mean + augmented MLP": ("lr_10", "lr_20", "lr_30", "mlp_aug"),
        "MLP": ("mlp",),
        "MLP augmented": ("mlp_aug",),
        "CatBoost": ("cat_5",),
        "LR-10 + MLP": ("lr_10", "mlp"),
        "LR-10 + MLP augmented": ("lr_10", "mlp_aug"),
        "LR-10 log spectrum + MLP augmented": ("lr_log_10", "mlp_aug"),
        "LR-10 + CatBoost": ("lr_10", "cat_5"),
        "MLP + CatBoost": ("mlp", "cat_5"),
        "MLP augmented + CatBoost": ("mlp_aug", "cat_5"),
        "LR-10 + MLP + CatBoost": ("lr_10", "mlp", "cat_5"),
        "LR-10 + MLP augmented + CatBoost": ("lr_10", "mlp_aug", "cat_5"),
    }


def evaluate(x, y, days, classes, variants):
    names = sorted({name for members in variants.values() for name in members})
    oof = {name: np.empty((len(x), len(classes))) for name in names}
    fit_seconds = dict.fromkeys(names, 0.0)
    folds = []

    for day in sorted(np.unique(days)):
        check = days == day
        if not np.array_equal(np.unique(y[~check]), classes):
            raise ValueError(f"Без дня {day} в обучении пропадает класс.")
        print(f"Отложенный день {day}: {check.sum()} строк", flush=True)
        trained = {}
        train_x, check_x = x[~check], x[check]
        for name in names:
            started = perf_counter()
            fitted = fit_component(name, train_x, y[~check], classes)
            fit_seconds[name] += perf_counter() - started
            trained[name] = fitted
            oof[name][check] = component_probabilities(name, fitted, check_x, classes)
        folds.append((check, trained))

    scores = []
    for label, members in variants.items():
        pred = classes[average_probabilities(oof, members).argmax(axis=1)]
        scores.append({
            "variant": label,
            "macro_f1": f1_score(y, pred, labels=classes, average="macro"),
            "accuracy": accuracy_score(y, pred),
            "fit_seconds": sum(fit_seconds[name] for name in members),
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
            "macro_f1": f1_score(y[check], pred[check],
                                 labels=np.unique(y[check]), average="macro", zero_division=0),
            "accuracy": accuracy_score(y[check], pred[check]),
        })
    return table, pd.DataFrame(per_day), variants[winner], pred, folds


def predict_scores(components, members, x, classes):
    scores = {
        name: component_probabilities(name, components[name], x, classes)
        for name in members
    }
    return average_probabilities(scores, members)


def noise_scores(raw, y, classes, task, members, folds, clean_pred):
    """Возмущаем только отложенные пиксели, перед обработкой спектров."""
    records = []
    levels = (0, 0.01, 0.03, 0.05, 0.10)
    intensity = np.abs(raw).mean(axis=1, keepdims=True)
    for kind in ("gaussian", "dropout"):
        for repeat in range(3):
            rng = np.random.default_rng(42 + repeat)
            base = rng.standard_normal(raw.shape) if kind == "gaussian" else rng.random(raw.shape)
            for level in levels:
                pred = clean_pred
                if level:
                    if kind == "gaussian":
                        changed = np.maximum(0, raw + level * intensity * base)
                    else:
                        changed = np.where(base < level, 0, raw)
                    pred = np.empty_like(y)
                    for check, trained in folds:
                        x = prepare_spectra(changed[check], task)
                        scores = predict_scores(trained, members, x, classes)
                        pred[check] = classes[scores.argmax(axis=1)]
                records.append({
                    "noise": kind, "level": level, "seed": 42 + repeat,
                    "macro_f1": f1_score(y, pred, labels=classes,
                                         average="macro", zero_division=0),
                })
    return pd.DataFrame(records)


def save_figures(out_dir, task, classes, confusion, noise, bands, x, y):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    title = "Материалы" if task == "materials" else "Предметы"
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titleweight": "bold", "figure.facecolor": "#ffffff",
    })

    ratios = confusion / confusion.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    cells = ax.imshow(ratios, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=25, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set(xlabel="Предсказанный класс", ylabel="Истинный класс")
    ax.set_title(f"{title} · матрица ошибок", loc="left", pad=16)
    for i, j in np.ndindex(ratios.shape):
        ax.text(j, i, f"{ratios[i, j]:.0%}\n{confusion[i, j]}", ha="center",
                va="center", color="white" if ratios[i, j] > 0.52 else "#12263a",
                fontsize=9)
    fig.colorbar(cells, ax=ax, shrink=0.82, format=PercentFormatter(1), pad=0.03)
    fig.savefig(out_dir / "confusion.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, layout="constrained")
    top = noise["macro_f1"].max()
    bottom = noise["macro_f1"].min()
    padding = max(0.015, (top - bottom) * 0.15)
    for ax, (kind, heading, xlabel) in zip(axes, [
        ("gaussian", "Гауссов шум", "σ / средний сигнал пикселя"),
        ("dropout", "Обнуление измерений", "Вероятность обнуления канала"),
    ]):
        stats = noise.loc[noise["noise"] == kind].groupby("level")["macro_f1"].agg(
            ["mean", "min", "max"]
        )
        ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.19, color="#157c80")
        ax.plot(stats.index, stats["mean"], marker="o", color="#157c80", linewidth=2)
        ax.axhline(stats["mean"].iloc[0], color="#8492a1", linestyle="--", linewidth=1)
        ax.set_xticks(stats.index)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set(title=heading, xlabel=xlabel, ylim=(max(0, bottom-padding), min(1, top+padding)))
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Macro-F1")
    fig.suptitle(f"{title} · устойчивость на отложенных днях", fontsize=15, fontweight="bold")
    fig.savefig(out_dir / "noise.png", dpi=170)
    plt.close(fig)

    if task == "materials":
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True,
                                 layout="constrained")
        channels = np.arange(len(bands))
        for ax, label, color in zip(axes.flat, classes, plt.get_cmap("tab10").colors):
            low, middle, high = np.quantile(x[y == label], [0.25, 0.5, 0.75], axis=0)
            ax.fill_between(channels, low, high, color=color, alpha=0.18)
            ax.plot(channels, middle, color=color, linewidth=1.8)
            ax.set_title(f"{label}  ·  n = {(y == label).sum()}", loc="left")
            ax.grid(axis="y", alpha=0.20)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        fig.supxlabel("Индекс спектрального канала")
        fig.supylabel("Доля сигнала в канале")
        fig.suptitle("Материалы · медианный спектр и межквартильный диапазон",
                     fontsize=15, fontweight="bold")
        fig.savefig(out_dir / "material_spectra.png", dpi=170)
        plt.close(fig)


def predict_csv(bundle, input_path, output_dir):
    frame = pd.read_csv(input_path, dtype={"id": str})
    if frame.empty or frame["id"].isna().any() or not frame["id"].is_unique:
        raise ValueError("Входной CSV должен содержать строки с уникальными id.")

    task, classes = bundle["task"], bundle["classes"]
    x = prepare_spectra(read_spectra(frame, bundle["bands"]), task)
    probabilities = predict_scores(bundle["components"], bundle["members"], x, classes)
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
    parser.add_argument("--plots", action="store_true", help="Сохранить графики и расчёты шума")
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
        raw = read_spectra(train, bands)
        x = prepare_spectra(raw, task)
        y = train["label"].to_numpy()
        days = train["capture_group"].str.split("_").str[0].to_numpy()
        classes = np.unique(y)
        cnn = getattr(args, "cnn", False)
        if cnn:
            try:
                version("torch")
            except ImportError as error:
                parser.error(f"Для --cnn установите torch: {error}")

        started = perf_counter()
        table, day_scores, members, pred, folds = evaluate(
            x, y, days, classes, variants_for(task, cnn)
        )
        cv_seconds = perf_counter() - started
        print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        print(f"Выбранные модели: {', '.join(members)}", flush=True)
        started = perf_counter()
        bundle = {
            "task": task, "bands": bands, "classes": classes, "members": members,
            "components": {
                name: fit_component(name, x, y, classes) for name in members
            },
        }
        final_fit_seconds = perf_counter() - started

        args.out_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out_dir / "scores.csv", index=False)
        day_scores.to_csv(args.out_dir / "scores_by_day.csv", index=False)
        counts = confusion_matrix(y, pred, labels=classes)
        pd.DataFrame(counts, index=classes, columns=classes).to_csv(
            args.out_dir / "confusion.csv", index_label="true_label"
        )
        joblib.dump(bundle, model_path)
        predict_csv(
            joblib.load(model_path), args.data_dir / f"input_{task}.csv", args.out_dir
        )
        packages = ["numpy", "pandas", "scikit-learn", "catboost", "joblib", "threadpoolctl"]
        if cnn:
            packages.append("torch")
        if args.plots:
            print("Проверяем устойчивость к шуму", flush=True)
            noise = noise_scores(raw, y, classes, task, members, folds, pred)
            noise.to_csv(args.out_dir / "noise.csv", index=False)
            save_figures(args.out_dir, task, classes, counts, noise, bands, x, y)
            packages.append("matplotlib")
        versions = "\n".join(f"{package}=={version(package)}" for package in packages)
        (args.out_dir / "versions.txt").write_text(versions + "\n", encoding="utf-8")
        summary = {
            "task": task, "winner": str(table.iloc[0]["variant"]), "members": members,
            "rows": len(y), "days": len(folds),
            "macro_f1": float(table.iloc[0]["macro_f1"]),
            "accuracy": float(table.iloc[0]["accuracy"]),
            "model_bytes": model_path.stat().st_size,
            "cv_seconds": cv_seconds, "final_fit_seconds": final_fit_seconds,
        }
        (args.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
