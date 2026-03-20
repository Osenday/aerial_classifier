# -*- coding: utf-8 -*-
"""utils.py
Módulo compartido para todos los scripts de clasificación aérea.
Contiene: transforms, datasets, funciones de entrenamiento/evaluación,
logging a Comet ML y visualizaciones.

Importado por cada script de modelo (inception_v4.py, resnet18.py, etc.)
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from PIL import Image as PILImage

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# ─────────────────────────────────────────────────────────────────────────────
# Constantes compartidas
# ─────────────────────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
COMET_PROJECT = "aerial_45_comparison"   # mismo proyecto → comparación side-by-side


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────
def get_transforms(input_size: int):
    """
    Devuelve (train_transforms, eval_transforms) adaptados al input_size
    del modelo.

    Train — augmentación robusta para imágenes aéreas:
      · RandomHorizontalFlip + RandomVerticalFlip: sin orientación canónica
      · RandomRotation(90): rotaciones de cuadrícula típicas en aerial
      · ColorJitter: variaciones de iluminación/sensor/altitud

    Eval — determinista: solo Resize + ToTensor + Normalize.
    """
    train_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(degrees=90),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


# ─────────────────────────────────────────────────────────────────────────────
# Dataset & DataLoaders
# ─────────────────────────────────────────────────────────────────────────────
def get_dataloaders(dataset_root: str, input_size: int, batch_size: int):
    """
    Construye train/val/test DataLoaders desde un directorio con estructura
    estándar ImageFolder: <root>/train/, <root>/val/, <root>/test/

    Retorna:
        train_loader, val_loader, test_loader,
        train_dataset (para acceder a .classes y .samples),
        test_dataset  (para la visualización de predicciones)
    """
    train_tf, eval_tf = get_transforms(input_size)

    train_ds = datasets.ImageFolder(os.path.join(dataset_root, "train"), transform=train_tf)
    val_ds   = datasets.ImageFolder(os.path.join(dataset_root, "val"),   transform=eval_tf)
    test_ds  = datasets.ImageFolder(os.path.join(dataset_root, "test"),  transform=eval_tf)

    loader_kwargs = dict(batch_size=batch_size, num_workers=2, pin_memory=True)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    print(f"Clases: {len(train_ds.classes)} | "
          f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    return train_loader, val_loader, test_loader, train_ds, test_ds


# ─────────────────────────────────────────────────────────────────────────────
# Comet ML — inicialización del experimento
# ─────────────────────────────────────────────────────────────────────────────
def init_experiment(model_name: str, params: dict):
    """
    Inicializa un experimento de Comet ML dentro del proyecto compartido.
    El nombre del experimento es el nombre del modelo para fácil identificación
    en la vista de comparación del dashboard.

    Retorna el objeto experiment ya configurado.
    """
    import comet_ml
    from google.colab import userdata
    userdata.get('COMET_API_KEY')           # valida que la key existe

    comet_ml.init(project_name=COMET_PROJECT)
    experiment = comet_ml.Experiment()
    experiment.set_name(model_name)
    experiment.add_tag(model_name)
    experiment.log_parameters(params)
    return experiment


# ─────────────────────────────────────────────────────────────────────────────
# Evaluación durante entrenamiento (por epoch)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, dataloader, loss_fn, device, experiment,
             epoch=None, phase="val"):
    """
    Pasa completo sobre dataloader sin gradientes.
    Loggea loss y accuracy a Comet ML.
    Retorna (avg_loss, accuracy).
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.no_grad():
        for imgs, lbls in dataloader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            out  = model(imgs)
            loss = loss_fn(out, lbls)
            bs   = imgs.size(0)
            total_loss += loss.item() * bs
            correct    += (torch.argmax(out, 1) == lbls).sum().item()
            total      += bs

    avg_loss = total_loss / total
    accuracy = correct / total
    metrics  = {f"{phase}_loss": avg_loss, f"{phase}_accuracy": accuracy}

    if epoch is not None:
        experiment.log_metrics(metrics, epoch=epoch)
    else:
        experiment.log_metrics(metrics)

    return avg_loss, accuracy


# ─────────────────────────────────────────────────────────────────────────────
# Evaluación final (test set) — devuelve predicciones para métricas detalladas
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_with_predictions(model, dataloader, loss_fn, device, experiment,
                               phase="test"):
    """
    Como evaluate(), pero acumula predicciones y etiquetas reales.
    Necesario para confusion matrix y classification report.

    Retorna (avg_loss, accuracy, all_preds [np], all_labels [np])
    """
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, lbls in tqdm(dataloader, desc=f"[{phase}] inference"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            out   = model(imgs)
            loss  = loss_fn(out, lbls)
            bs    = imgs.size(0)
            preds = torch.argmax(out, 1)
            total_loss += loss.item() * bs
            correct    += (preds == lbls).sum().item()
            total      += bs
            all_preds.append(preds.cpu().numpy())
            all_labels.append(lbls.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = correct / total
    experiment.log_metrics({f"{phase}_loss": avg_loss, f"{phase}_accuracy": accuracy})

    return avg_loss, accuracy, np.concatenate(all_preds), np.concatenate(all_labels)


# ─────────────────────────────────────────────────────────────────────────────
# Training loop con validación por epoch y early stopping
# ─────────────────────────────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, criterion, optimizer,
                device, experiment, model_name,
                epochs=10, patience=3):
    """
    Entrena el modelo con:
      · Validación al final de cada epoch
      · Early stopping basado en val_loss
      · Logging de loss, accuracy y tiempo por epoch a Comet ML

    Retorna history dict con claves: train_loss, train_acc, val_loss, val_acc
    """
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss, epochs_no_improve, best_state = float("inf"), 0, None

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        t0 = time.time()

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [{model_name}]")
        for imgs, lbls in loop:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out  = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()

            bs          = imgs.size(0)
            total_loss += loss.item() * bs
            correct    += (torch.max(out, 1)[1] == lbls).sum().item()
            total      += bs
            loop.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = total_loss / total
        train_acc  = correct / total
        epoch_time = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        experiment.log_metrics({
            "train_loss"    : train_loss,
            "train_accuracy": train_acc,
            "epoch_time_sec": epoch_time,   # para comparar velocidad entre modelos
        }, epoch=epoch)

        val_loss, val_acc = evaluate(
            model, val_loader, criterion, device, experiment,
            epoch=epoch, phase="val"
        )
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train  loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Val    loss={val_loss:.4f} acc={val_acc:.4f} | "
              f"Time {epoch_time:.1f}s")

        # ── Early stopping ────────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss     = val_loss
            epochs_no_improve = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            print(f"  ✓ Mejor val_loss → estado guardado (epoch {epoch+1})")
        else:
            epochs_no_improve += 1
            print(f"  · Sin mejora: {epochs_no_improve}/{patience}")
            if epochs_no_improve >= patience:
                print(f"  ⚑ Early stopping en epoch {epoch+1}.")
                break

    if best_state:
        model.load_state_dict(best_state)
        print("Pesos del mejor epoch restaurados.")

    return history


# ─────────────────────────────────────────────────────────────────────────────
# Visualizaciones
# ─────────────────────────────────────────────────────────────────────────────
def plot_dataset_sample(train_dataset, experiment, n=36):
    """Muestra n imágenes aleatorias del train set y las loggea a Comet."""
    mean_np = np.array(IMAGENET_MEAN)
    std_np  = np.array(IMAGENET_STD)
    classes = train_dataset.classes

    plt.figure(figsize=(10, 10))
    for i, idx in enumerate(np.random.choice(len(train_dataset), n, replace=False)):
        plt.subplot(6, 6, i + 1)
        plt.xticks([]); plt.yticks([]); plt.grid(False)
        img_t, lbl = train_dataset[idx]
        img_np = np.clip(std_np * img_t.permute(1, 2, 0).numpy() + mean_np, 0, 1)
        plt.imshow(img_np)
        plt.title(classes[lbl], fontsize=7)
    plt.tight_layout()
    experiment.log_figure(figure_name="dataset_sample", figure=plt)
    plt.show()


def plot_augmentation_preview(train_dataset, train_transforms, model_name, experiment):
    """8 versiones augmentadas de la misma imagen. Loggea a Comet."""
    mean_np = np.array(IMAGENET_MEAN)
    std_np  = np.array(IMAGENET_STD)
    raw_pil = PILImage.open(train_dataset.samples[0][0]).convert("RGB")

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    fig.suptitle(f"Augmentation preview — {model_name}", fontsize=12)
    for ax in axes.flatten():
        img_np = np.clip(std_np * train_transforms(raw_pil).permute(1,2,0).numpy() + mean_np, 0, 1)
        ax.imshow(img_np); ax.axis("off")
    plt.tight_layout()
    experiment.log_figure(figure_name="augmentation_preview", figure=plt)
    plt.show()


def plot_training_curves(history, model_name, experiment):
    """Curvas de loss y accuracy (train vs val). Loggea a Comet."""
    epochs_ran = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Training curves — {model_name}", fontsize=13)

    axes[0].plot(epochs_ran, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs_ran, history["val_loss"],   label="Val Loss")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[0].legend(); axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(epochs_ran, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs_ran, history["val_acc"],   label="Val Acc")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    experiment.log_figure(figure_name="training_curves", figure=plt)
    plt.show()


def plot_confusion_matrix(test_labels, test_preds, class_names, model_name, experiment):
    """
    Confusion matrix normalizada por filas (recall por clase).
    Con 45 clases se omiten las anotaciones numéricas (ilegibles).
    Muestra además el Top-10 de pares más confundidos en consola.
    """
    cm      = confusion_matrix(test_labels, test_preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cm_norm,
        annot=False,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.3,
        linecolor="lightgrey",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix (normalised) — {model_name}", fontsize=13, pad=12)
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=7)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0,  fontsize=7)
    plt.tight_layout()
    experiment.log_figure(figure_name="confusion_matrix_normalised", figure=plt)
    plt.show()

    # Top-10 pares más confundidos
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    flat_idx = np.argsort(cm_no_diag.ravel())[::-1][:10]
    row_idx, col_idx = np.unravel_index(flat_idx, cm_no_diag.shape)
    print("\nTop-10 pares más confundidos (verdadero → predicho):")
    for r, c in zip(row_idx, col_idx):
        print(f"  {class_names[r]:30s} → {class_names[c]:30s}  ({cm_no_diag[r, c]})")


def plot_sample_predictions(model, test_dataset, class_names,
                             model_name, device, experiment,
                             n_rows=5, n_cols=4):
    """Grilla de predicciones individuales: azul=correcto, rojo=error."""
    mean_np    = np.array(IMAGENET_MEAN)
    std_np     = np.array(IMAGENET_STD)
    n_images   = n_rows * n_cols
    random_idx = np.random.choice(len(test_dataset), n_images, replace=False)

    plt.figure(figsize=(3 * n_cols, 4 * n_rows))
    plt.suptitle(f"Sample predictions — {model_name}", fontsize=12, y=1.01)
    model.eval()
    for i, idx in enumerate(random_idx):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.xticks([]); plt.yticks([]); plt.grid(False)
        img_t, true_idx = test_dataset[idx]
        with torch.no_grad():
            out      = model(img_t.unsqueeze(0).to(device))
            pred_idx = torch.argmax(torch.softmax(out, 1), 1).item()
        img_np = np.clip(std_np * img_t.permute(1,2,0).numpy() + mean_np, 0, 1)
        color  = "blue" if pred_idx == true_idx else "red"
        plt.imshow(img_np)
        plt.xlabel(
            f"T: {class_names[true_idx]}\nP: {class_names[pred_idx]}",
            color=color, fontsize=7
        )
    plt.tight_layout()
    experiment.log_figure(figure_name="sample_predictions", figure=plt)
    plt.show()
