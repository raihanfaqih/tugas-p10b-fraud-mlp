import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ================= 1. KONFIGURASI (DARI LEMBAR PARAMETER NIM) =================
DATA_PATH = Path("transaksi_fraud.csv")
OUTPUT_DIR = Path("hasil")
HIDDEN_LAYERS = [32]        # 1 hidden layer berisi 32 neuron
LEARNING_RATE = 0.01        # eta = 0,01
MOMENTUM = 0.95             # beta = 0,95
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 10
SEED = 42

NUM_COLS = [
    "amount_idr",
    "hour",
    "distance_from_home_km",
    "card_age_days",
    "txn_count_24h",
    "amount_to_avg_ratio",
    "failed_pin_24h",
]
CAT_COLS = ["merchant_category", "channel"]


# ================= 2. FUNGSI PRAPROSES ANTI-BOCOR =================
def load_and_preprocess(csv_path: Path):
    df_raw = pd.read_csv(csv_path)
    df = df_raw.drop(columns=["transaction_id"]).copy()

    # Redam skewness ekstrem pada nominal rupiah dengan log(1 + x)
    df["amount_idr"] = np.log1p(df["amount_idr"])

    # One-hot encoding untuk fitur kategorikal
    df = pd.get_dummies(df, columns=CAT_COLS, dtype=float)

    y = df["is_fraud"].values.astype(float).reshape(-1, 1)
    X_df = df.drop(columns=["is_fraud"])
    indices = np.arange(len(df_raw))

    # Split stratified 70% latih / 15% validasi / 15% uji (seed = 42)
    X_tr_df, X_tmp_df, y_train, y_tmp, idx_train, idx_tmp = train_test_split(
        X_df, y, indices, test_size=0.30, stratify=y, random_state=SEED
    )
    X_va_df, X_te_df, y_val, y_test, idx_val, idx_test = train_test_split(
        X_tmp_df, y_tmp, idx_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    # Fit scaler HANYA pada data latih & HANYA untuk fitur numerik (kolom 0/1 tetap)
    scaler = StandardScaler()
    X_tr_df = X_tr_df.copy()
    X_va_df = X_va_df.copy()
    X_te_df = X_te_df.copy()
    X_tr_df[NUM_COLS] = scaler.fit_transform(X_tr_df[NUM_COLS])
    X_va_df[NUM_COLS] = scaler.transform(X_va_df[NUM_COLS])
    X_te_df[NUM_COLS] = scaler.transform(X_te_df[NUM_COLS])

    return (
        df_raw,
        X_tr_df.values.astype(float),
        X_va_df.values.astype(float),
        X_te_df.values.astype(float),
        y_train,
        y_val,
        y_test,
        idx_test,
    )


# ================= 3. KOMPONEN MLP DARI NOL (NUMPY) =================
def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def init_params(layer_sizes: list[int], seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    params = {}
    for l in range(1, len(layer_sizes)):
        n_in, n_out = layer_sizes[l - 1], layer_sizes[l]
        # Inisialisasi Xavier uniform (direkomendasikan untuk tanh & sigmoid)
        limit = np.sqrt(6.0 / (n_in + n_out))
        params[f"W{l}"] = rng.uniform(-limit, limit, size=(n_out, n_in))
        params[f"b{l}"] = np.zeros((1, n_out))
    return params


def forward(X_batch: np.ndarray, params: dict[str, np.ndarray], num_layers: int):
    cache = {"A0": X_batch}
    A = X_batch
    for l in range(1, num_layers):
        Z = A @ params[f"W{l}"].T + params[f"b{l}"]
        A = np.tanh(Z)
        cache[f"A{l}"] = A
    ZL = A @ params[f"W{num_layers}"].T + params[f"b{num_layers}"]
    AL = sigmoid(ZL)
    cache[f"A{num_layers}"] = AL
    return AL, cache


def weighted_bce_loss(
    y_true: np.ndarray, y_pred: np.ndarray, pos_w: float, neg_w: float
) -> float:
    p = np.clip(y_pred, 1e-12, 1.0 - 1e-12)
    w = np.where(y_true == 1.0, pos_w, neg_w)
    return float(-np.mean(w * (y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))))


def backward(
    y_true: np.ndarray,
    params: dict[str, np.ndarray],
    cache: dict[str, np.ndarray],
    num_layers: int,
    pos_w: float,
    neg_w: float,
) -> dict[str, np.ndarray]:
    N = y_true.shape[0]
    w = np.where(y_true == 1.0, pos_w, neg_w)
    # Turunan weighted BCE terhadap logit output sigmoid
    dZ = w * (cache[f"A{num_layers}"] - y_true) / N
    grads = {}
    for l in range(num_layers, 0, -1):
        A_prev = cache[f"A{l - 1}"]
        grads[f"dW{l}"] = dZ.T @ A_prev
        grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True)
        if l > 1:
            # Turunan tanh(z) = 1 - a^2
            dZ = (dZ @ params[f"W{l}"]) * (1.0 - A_prev ** 2)
    return grads


# ================= 4. GRADIENT CHECKING NUMERIK =================
def run_gradient_check(
    X_small: np.ndarray, y_small: np.ndarray, pos_w: float, neg_w: float, eps: float = 1e-6
) -> float:
    layer_sizes = [X_small.shape[1], 5, 1]
    num_layers = len(layer_sizes) - 1
    params = init_params(layer_sizes, seed=123)
    _, cache = forward(X_small, params, num_layers)
    grads = backward(y_small, params, cache, num_layers, pos_w, neg_w)

    analytic, numeric = [], []
    for l in range(1, num_layers + 1):
        for pkey, gkey in [(f"W{l}", f"dW{l}"), (f"b{l}", f"db{l}")]:
            p, g = params[pkey], grads[gkey]
            it = np.nditer(p, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = p[idx]
                p[idx] = orig + eps
                lp = weighted_bce_loss(
                    y_small, forward(X_small, params, num_layers)[0], pos_w, neg_w
                )
                p[idx] = orig - eps
                lm = weighted_bce_loss(
                    y_small, forward(X_small, params, num_layers)[0], pos_w, neg_w
                )
                p[idx] = orig
                numeric.append((lp - lm) / (2.0 * eps))
                analytic.append(g[idx])
                it.iternext()

    a, n = np.array(analytic), np.array(numeric)
    return float(np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-12))


# ================= 5. PELATIHAN & EVALUASI =================
def train_and_evaluate(
    X_train, y_train, X_val, y_val, X_test, y_test, pos_w: float, neg_w: float, beta: float
):
    rng = np.random.default_rng(SEED)
    layer_sizes = [X_train.shape[1]] + HIDDEN_LAYERS + [1]
    num_layers = len(layer_sizes) - 1
    params = init_params(layer_sizes, seed=SEED)
    velocities = {k: np.zeros_like(v) for k, v in params.items()}

    train_hist, val_hist = [], []
    best_val, best_epoch, best_params, no_improve = float("inf"), 0, None, 0

    for epoch in range(1, MAX_EPOCHS + 1):
        perm = rng.permutation(len(X_train))
        Xs, ys = X_train[perm], y_train[perm]
        for start in range(0, len(X_train), BATCH_SIZE):
            Xb = Xs[start : start + BATCH_SIZE]
            yb = ys[start : start + BATCH_SIZE]
            _, cache = forward(Xb, params, num_layers)
            grads = backward(yb, params, cache, num_layers, pos_w, neg_w)

            # SGD dengan momentum: v <- beta*v + g, theta <- theta - eta*v
            for l in range(1, num_layers + 1):
                for pkey, gkey in [(f"W{l}", f"dW{l}"), (f"b{l}", f"db{l}")]:
                    velocities[pkey] = beta * velocities[pkey] + grads[gkey]
                    params[pkey] = params[pkey] - LEARNING_RATE * velocities[pkey]

        tr_loss = weighted_bce_loss(
            y_train, forward(X_train, params, num_layers)[0], pos_w, neg_w
        )
        va_loss = weighted_bce_loss(
            y_val, forward(X_val, params, num_layers)[0], pos_w, neg_w
        )
        train_hist.append(tr_loss)
        val_hist.append(va_loss)

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            best_params = {k: v.copy() for k, v in params.items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    # Pilih ambang terbaik HANYA pada data validasi (maksimalkan F1)
    val_prob = forward(X_val, best_params, num_layers)[0].ravel()
    best_t, best_val_f1 = 0.5, -1.0
    for t in np.linspace(0.05, 0.99, 189):
        score = f1_score(y_val.ravel(), (val_prob >= t).astype(int), zero_division=0)
        if score > best_val_f1:
            best_val_f1 = float(score)
            best_t = float(t)

    # Evaluasi akhir SEKALI pada data uji
    test_prob = forward(X_test, best_params, num_layers)[0].ravel()
    test_pred = (test_prob >= best_t).astype(int)
    yt = y_test.ravel().astype(int)
    cm = confusion_matrix(yt, test_pred)

    return {
        "beta": beta,
        "epochs_run": len(train_hist),
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val, 4),
        "threshold": round(best_t, 3),
        "val_f1": round(best_val_f1, 4),
        "precision": round(float(precision_score(yt, test_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, test_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, test_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(yt, test_prob)), 4),
        "confusion_matrix": cm.tolist(),
        "train_hist": train_hist,
        "val_hist": val_hist,
        "test_prob": test_prob,
        "test_pred": test_pred,
    }


def save_plots(res_mom, res_nomom, out_dir: Path):
    # 1. Kurva loss latih & validasi (beta = 0.95)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ep = range(1, len(res_mom["train_hist"]) + 1)
    ax.plot(ep, res_mom["train_hist"], label="Train Loss (beta=0.95)", linewidth=2)
    ax.plot(ep, res_mom["val_hist"], label="Validation Loss (beta=0.95)", linewidth=2)
    ax.axvline(
        res_mom["best_epoch"],
        color="red",
        linestyle="--",
        label=f"Best Epoch ({res_mom['best_epoch']})",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Binary Cross-Entropy")
    ax.set_title("Kurva Loss Latih dan Validasi (beta = 0.95)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "kurva_loss.png", dpi=150)
    plt.close(fig)

    # 2. Perbandingan validation loss: beta=0.95 vs beta=0.0
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(
        range(1, len(res_mom["val_hist"]) + 1),
        res_mom["val_hist"],
        label=f"beta=0.95 (F1 Uji={res_mom['f1']:.4f})",
        linewidth=2,
    )
    ax.plot(
        range(1, len(res_nomom["val_hist"]) + 1),
        res_nomom["val_hist"],
        label=f"beta=0.0 (F1 Uji={res_nomom['f1']:.4f})",
        linewidth=2,
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted Validation Loss")
    ax.set_title("Perbandingan Konvergensi: Momentum 0.95 vs Tanpa Momentum")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "perbandingan_momentum.png", dpi=150)
    plt.close(fig)

    # 3. Confusion matrix berdampingan
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, res, title in [
        (axes[0], res_mom, "beta = 0.95"),
        (axes[1], res_nomom, "beta = 0.0"),
    ]:
        cm = np.array(res["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Fraud"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Aktual Normal", "Aktual Fraud"])
        ax.set_title(
            f"Confusion Matrix ({title})\nF1={res['f1']:.4f} | t*={res['threshold']:.3f}"
        )
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                label = ["TN", "FP", "FN", "TP"][i * 2 + j]
                ax.text(
                    j,
                    i,
                    f"{label}\n{cm[i, j]}",
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=11,
                    fontweight="bold",
                )
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Berkas {DATA_PATH} tidak ditemukan. Letakkan di akar folder proyek."
        )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw, X_train, X_val, X_test, y_train, y_val, y_test, idx_test = (
        load_and_preprocess(DATA_PATH)
    )

    # Class weight seimbang (rata-rata bobot = 1,0)
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    w_pos = len(y_train) / (2.0 * n_pos)
    w_neg = len(y_train) / (2.0 * n_neg)

    # Gradient checking pada jaringan kecil sebelum training penuh
    gc_err = run_gradient_check(X_train[:8, :4], y_train[:8], w_pos, w_neg)
    print(f"[Gradient Check] Selisih relatif = {gc_err:.3e} (batas < 1.000e-05)")
    assert gc_err < 1e-5, "Gradient check gagal! Periksa rumus backward."

    # Jalankan eksperimen utama (beta = 0.95) & pembanding (beta = 0.0)
    res_mom = train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test, w_pos, w_neg, MOMENTUM
    )
    res_nomom = train_and_evaluate(
        X_train, y_train, X_val, y_val, X_test, y_test, w_pos, w_neg, 0.0
    )

    save_plots(res_mom, res_nomom, OUTPUT_DIR)

    # Ambil 5 contoh False Negative paling rendah peluangnya untuk bahan analisis
    test_df = df_raw.iloc[idx_test].copy()
    test_df["prob_fraud"] = res_mom["test_prob"]
    test_df["pred"] = res_mom["test_pred"]
    fn_df = test_df[(test_df["is_fraud"] == 1) & (test_df["pred"] == 0)].sort_values(
        "prob_fraud"
    )
    top_fn = (
        fn_df[
            [
                "transaction_id",
                "amount_idr",
                "hour",
                "merchant_category",
                "channel",
                "amount_to_avg_ratio",
                "is_foreign",
                "new_device",
                "prob_fraud",
            ]
        ]
        .head(5)
        .round(4)
        .to_dict(orient="records")
    )

    n_params = (X_train.shape[1] * HIDDEN_LAYERS[0] + HIDDEN_LAYERS[0]) + (
        HIDDEN_LAYERS[0] + 1
    )
    summary = {
        "konfigurasi": {
            "hidden_layers": HIDDEN_LAYERS,
            "aktivasi_hidden": "tanh",
            "aktivasi_output": "sigmoid",
            "learning_rate": LEARNING_RATE,
            "momentum": MOMENTUM,
            "batch_size": BATCH_SIZE,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "seed": SEED,
            "jumlah_fitur": int(X_train.shape[1]),
            "jumlah_parameter": int(n_params),
            "class_weight": {"w_neg": round(w_neg, 4), "w_pos": round(w_pos, 4)},
        },
        "gradient_check_rel_error": float(f"{gc_err:.3e}"),
        "eksperimen_momentum": {
            k: v
            for k, v in res_mom.items()
            if k not in ["train_hist", "val_hist", "test_prob", "test_pred"]
        },
        "eksperimen_tanpa_momentum": {
            k: v
            for k, v in res_nomom.items()
            if k not in ["train_hist", "val_hist", "test_prob", "test_pred"]
        },
        "contoh_false_negative": top_fn,
    }

    with open(OUTPUT_DIR / "metrik.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== HASIL UTAMA (DATA UJI) ===")
    for r in [res_mom, res_nomom]:
        print(
            f"beta={r['beta']:.2f} | Best Epoch={r['best_epoch']:3d}/{r['epochs_run']:3d} | "
            f"t*={r['threshold']:.3f} | P={r['precision']:.4f} | R={r['recall']:.4f} | "
            f"F1={r['f1']:.4f} | PR-AUC={r['pr_auc']:.4f} | CM={r['confusion_matrix']}"
        )
    print(f"\nSelesai! Grafik dan metrik tersimpan di folder '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()