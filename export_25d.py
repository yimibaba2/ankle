"""2.5D ResNet-18 for chronic ankle instability after lateral ankle sprain.

Use torch, torchvision, nibabel, numpy, pandas, scipy and scikit-learn.
The export path uses a fitted state dictionary. The training path was
reconstructed from Supplementary Method 2 and Tables 4 and 5. Training
requires ImageNet-1K V1 weights and an explicit positive class weight.
The numeric class weight was unspecified in the supplement.

Each CSV row contains case (a de-identified folder name) and label
(1 for CAI, 0 for coper). Each folder
under --images holds F_preprocessed.nii.gz and its aligned ATFP mask
L_preprocessed.nii.gz. The output includes the predicted CAI probability
and 512 features from global average pooling before the classifier.

Examples:
    python export_25d.py --csv data/valida-d.csv --images data/valida --checkpoint weights/best_model_2_5d-optimized.pth --out results/valida.csv
    python export_25d.py --train --csv data/train-d.csv --images data/train --val-csv data/valida-d.csv --val-images data/valida --pos-weight WEIGHT --out runs/25d/best_model_2_5d-optimized.pth
Replace WEIGHT with a positive number from the chosen training protocol.
"""
import argparse
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import rotate, shift
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import Resize


BATCH_SIZE = 16
MAX_EPOCHS = 200
PATIENCE = 30


def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ATFPSliceDataset(Dataset):
    def __init__(self, csv_file, data_dir, img_size=224, augment=False):
        self.data_dir = Path(data_dir)
        self.augment = augment
        self.resizer = Resize((img_size, img_size))

        df = pd.read_csv(csv_file, dtype={"case": str})
        if df.empty or df["case"].isna().any() or not df["label"].isin([0, 1]).all():
            raise ValueError("Supply a case identifier and binary label for every row.")
        self.cases = df['case'].tolist()
        self.labels = df['label'].tolist()

        pos_count = sum(self.labels)
        print(f"{len(self.cases)} participants, {pos_count} CAI events")

    def __len__(self):
        return len(self.cases)

    def _z_score_normalize(self, data):
        mean = data.mean()
        std = data.std()
        if std < 1e-8:
            return data - mean
        return (data - mean) / std

    def _augment(self, slab):
        # Use one geometric transform for all image slices and corresponding masks.
        for axis in (1, 2):
            if random.random() < 0.5:
                slab = np.flip(slab, axis=axis).copy()
        if random.random() < 0.6:
            angle = random.uniform(-20, 20)
            slab[:5] = rotate(slab[:5], angle, axes=(1, 2), reshape=False, order=1)
            slab[5:] = rotate(slab[5:], angle, axes=(1, 2), reshape=False, order=0)
        if random.random() < 0.5:
            offsets = (0, random.randint(-8, 8), random.randint(-8, 8))
            slab[:5] = shift(slab[:5], offsets, order=1)
            slab[5:] = shift(slab[5:], offsets, order=0)
        if random.random() < 0.4:
            slab[:5] += np.random.normal(0.0, 0.05, slab[:5].shape)
        return slab

    def __getitem__(self, idx):
        case_name = self.cases[idx]
        label = self.labels[idx]

        img_path = self.data_dir / case_name / "F_preprocessed.nii.gz"
        mask_path = self.data_dir / case_name / "L_preprocessed.nii.gz"

        if not img_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing image or mask for case: {case_name}")

        img_3d = nib.load(str(img_path)).get_fdata().astype(np.float32)
        mask_3d = nib.load(str(mask_path)).get_fdata().astype(np.float32)
        if img_3d.ndim != 3 or mask_3d.shape != img_3d.shape or img_3d.shape[2] < 5:
            raise ValueError("Expected aligned input arrays with at least five slices.")

        img_3d = np.nan_to_num(img_3d)
        mask_3d = np.nan_to_num(mask_3d)

        img_3d = self._z_score_normalize(img_3d)
        mask_3d = self._z_score_normalize(mask_3d)

        mask_area = (mask_3d > 0).sum(axis=(0, 1))
        if not mask_area.any():
            raise ValueError("The ATFP mask is empty.")
        max_z = int(mask_area.argmax())
        z_max = img_3d.shape[2]

        # Keep a full five-slice window near either boundary.
        z_start = min(max(0, max_z - 2), z_max - 5)
        window = slice(z_start, z_start + 5)
        image = np.moveaxis(img_3d[:, :, window], 2, 0)
        mask = np.moveaxis(mask_3d[:, :, window], 2, 0)
        x = torch.from_numpy(np.concatenate([image, mask], axis=0))
        x = torch.cat([self.resizer(x[:5]), self.resizer(x[5:])], dim=0)
        if self.augment:
            x = torch.from_numpy(self._augment(x.numpy()))

        return x, torch.tensor(label, dtype=torch.float32), case_name

    get_item = __getitem__


class ResNet18Classifier(nn.Module):
    def __init__(self, num_channels=10, dropout=0.5, freeze_backbone=False, pretrained=True):
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        if freeze_backbone:
            for param in self.backbone.layer1.parameters():
                param.requires_grad = False
            for param in self.backbone.layer2.parameters():
                param.requires_grad = False

        original_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        with torch.no_grad():
            avg_weight = original_conv.weight.mean(dim=1, keepdim=True)
            for c in range(num_channels):
                self.backbone.conv1.weight[:, c:c + 1] = avg_weight

        # Three hidden linear layers and one output unit, as in the fitted checkpoint.
        self.backbone.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(64, 1)
        )

    def forward(self, x, return_features=False):
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)

        # Export the 512 pooled features before the classification head.
        features = x
        x = self.backbone.fc(x)

        if return_features:
            return x.squeeze(1), features
        return x.squeeze(1)


@torch.no_grad()
def validation_auc(model, loader, device):
    model.eval()
    labels = []
    logits = []
    for images, targets, _ in loader:
        labels.extend(targets.tolist())
        logits.extend(model(images.to(device)).cpu().tolist())
    return roc_auc_score(labels, logits)


def train_model(model, training, validation, pos_weight, output, device):
    if output.exists():
        raise FileExistsError(f"Choose a new output path for this run: {output}")
    if set(training.labels) != {0, 1} or set(validation.labels) != {0, 1}:
        raise ValueError("Training and validation both require the two outcome classes.")
    # BatchNorm requires at least two samples. The 474-case study cohort has no singleton.
    train_loader = DataLoader(training, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=(len(training) % BATCH_SIZE == 1))
    val_loader = DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=1e-6
    )
    # Weighted binary cross-entropy on logits for numerical stability.
    weight = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    best_auc = float("-inf")
    stale_epochs = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for images, labels, _ in train_loader:
            optimizer.zero_grad()
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        score = validation_auc(model, val_loader, device)
        scheduler.step()
        print(f"Epoch {epoch}/{MAX_EPOCHS} | Temporal validation AUC: {score:.4f}")
        if score > best_auc:
            best_auc = score
            stale_epochs = 0
            temp = output.with_suffix(".pth.tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(output)
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break
    print(f"Best temporal validation AUC: {best_auc:.4f} | Checkpoint: {output}")


@torch.no_grad()
def extract_predictions_and_features(model, dataset, device, batch_size=BATCH_SIZE):
    model.eval()
    predictions, labels, cases, features = [], [], [], []
    for images, targets, names in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        logits, pooled = model(images.to(device), return_features=True)
        predictions.extend(torch.sigmoid(logits).cpu().tolist())
        labels.extend(targets.tolist())
        cases.extend(names)
        features.extend(pooled.cpu().tolist())
    return predictions, labels, cases, features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New .pth for training or .csv for export")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Train using the supplementary protocol")
    mode.add_argument("--checkpoint", type=Path, help="Fitted model for prediction and feature export")
    parser.add_argument("--val-csv", type=Path)
    parser.add_argument("--val-images", type=Path)
    parser.add_argument("--pos-weight", type=float, help="Positive class weight for the training loss")
    args = parser.parse_args()
    if args.train:
        if args.val_csv is None or args.val_images is None:
            parser.error("Training requires --val-csv and --val-images.")
        if args.pos_weight is None or not np.isfinite(args.pos_weight) or args.pos_weight <= 0:
            parser.error("Training requires an explicit, finite --pos-weight greater than zero.")
        if args.out.suffix.lower() != ".pth":
            parser.error("Use a .pth output for training.")
    elif args.out.suffix.lower() != ".csv" or args.out.resolve() == args.csv.resolve():
        parser.error("Choose an output CSV different from the input CSV.")

    set_seed(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ATFPSliceDataset(args.csv, args.images, augment=args.train)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = ResNet18Classifier(pretrained=args.train).to(device)
    if args.train:
        validation = ATFPSliceDataset(args.val_csv, args.val_images, augment=False)
        train_model(model, dataset, validation, args.pos_weight, args.out, device)
        return

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    predictions, labels, cases, features = extract_predictions_and_features(model, dataset, device)
    frame = pd.DataFrame({"case_name": cases, "true_label": labels, "predicted_prob": predictions})
    pooled = pd.DataFrame(features, columns=[f"feature_{i}" for i in range(512)])
    pd.concat([frame, pooled], axis=1).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
