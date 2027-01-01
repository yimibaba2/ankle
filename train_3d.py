"""3D ResNet-18 for chronic ankle instability after lateral ankle sprain.

Use torch, numpy, pandas, scipy, nibabel and scikit-learn. The encoder below
implements the MedicalNet ResNet-18 configuration with projection shortcuts.
Architecture reference: https://github.com/Tencent/MedicalNet/blob/master/models/resnet.py

Under --data-root, provide train-d.csv and valida-d.csv with columns case
(de-identified folder name) and label (1 for CAI, 0 for coper). Place the
corresponding case folders under preprocessed_data_pilot-TrainN4/ and
preprocessed_data_pilot-validaN4/. Each folder holds F_preprocessed.nii.gz
and its aligned ATFP mask L_preprocessed.nii.gz.

This implementation follows Supplementary Method 3 and Tables 4 and 5.
Relative to the available training source, the blur probability, binary mask
handling and first-layer initialization follow the written protocol. The
per-epoch test evaluation is omitted. This is a reconstruction for future
runs. Historical preprocessing and training cannot be inferred from weights.

Examples:
    python train_3d.py --data-root data --pretrain weights/medicalnet.pth
    python train_3d.py --data-root data --checkpoint weights/best_model18-3.pth
"""
import argparse
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import gaussian_filter, rotate, shift, zoom
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset


INPUT_SHAPE = (96, 96, 64)
BATCH_SIZE = 16


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class ATFPDataset(Dataset):
    def __init__(self, csv_file, data_dir, transform=True, target_shape=INPUT_SHAPE):
        self.csv_file = Path(csv_file)
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_shape = target_shape
        df = pd.read_csv(self.csv_file, dtype={"case": str})
        if df["case"].isna().any() or set(df["label"]) != {0, 1}:
            raise ValueError("Each cohort needs case identifiers and both binary outcome classes.")
        self.cases = df['case'].tolist()
        self.labels = df['label'].tolist()
        print(f"{len(self.cases)} participants, {sum(self.labels)} CAI events")

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        case_name = self.cases[idx]
        label = self.labels[idx]
        image_path = self.data_dir / case_name / "F_preprocessed.nii.gz"
        mask_path = self.data_dir / case_name / "L_preprocessed.nii.gz"
        if not image_path.exists() or not mask_path.exists():
            raise FileNotFoundError(f"Missing image or mask for case: {case_name}")

        image = nib.load(str(image_path)).get_fdata().astype(np.float32)
        mask = nib.load(str(mask_path)).get_fdata().astype(np.float32)

        if image.ndim != 3 or mask.shape != image.shape:
            raise ValueError("Expected aligned 3D image and mask volumes.")
        if not np.isfinite(image).all() or not np.isfinite(mask).all():
            raise ValueError("Non-finite image or mask values.")

        scale = np.asarray(self.target_shape) / np.asarray(image.shape)
        image = self._normalize(zoom(image, scale, order=1))
        mask = zoom((mask > 0.5).astype(np.float32), scale, order=0)
        if not mask.any():
            raise ValueError("The resized ATFP mask is empty.")
        img = np.stack([image, mask], axis=0)

        if self.transform:
            img = self._augment(img)

        return torch.tensor(img, dtype=torch.float32), torch.tensor(label, dtype=torch.float32), case_name

    def _normalize(self, data):
        mean = data.mean()
        std = data.std()
        if std == 0:
            return data - mean
        return (data - mean) / (std + 1e-8)

    def _augment(self, img):
        # Apply the same spatial transform to both channels. Preserve binary masks.
        for axis in (1, 2, 3):
            if random.random() < 0.5:
                img = np.flip(img, axis=axis).copy()
        if random.random() < 0.6:
            angle = random.uniform(-10, 10)
            axes = random.choice([(0, 1), (0, 2), (1, 2)])
            img[0] = rotate(img[0], angle, axes=axes, order=1, reshape=False)
            img[1] = rotate(img[1], angle, axes=axes, order=0, reshape=False)
        if random.random() < 0.5:
            offsets = [random.randint(-3, 3) for _ in range(3)]
            img[0] = shift(img[0], offsets, order=1)
            img[1] = shift(img[1], offsets, order=0)

        # Intensity augmentation applies only to the MRI channel.
        if random.random() < 0.4:
            noise_std = random.uniform(0.05, 0.10)
            img[0] += np.random.normal(0, noise_std, img[0].shape)
        if random.random() < 0.6:
            sigma = random.uniform(0.3, 0.8)
            img[0] = gaussian_filter(img[0], sigma=sigma)

        return img


def read_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    # Earlier fitted files also stored an unused MedicalNet segmentation head.
    return {key: value for key, value in state.items() if not key.startswith("backbone.conv_seg.")}


class ResidualBlock3D(nn.Module):
    def __init__(self, in_channels, channels, stride, dilation):
        super().__init__()
        options = dict(kernel_size=3, padding=dilation, dilation=dilation, bias=False)
        self.conv1 = nn.Conv3d(in_channels, channels, stride=stride, **options)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, **options)
        self.bn2 = nn.BatchNorm3d(channels)
        self.downsample = nn.Identity()
        if in_channels != channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(channels),
            )

    def forward(self, x):
        hidden = torch.relu(self.bn1(self.conv1(x)))
        residual = self.bn2(self.conv2(hidden))
        return torch.relu(residual + self.downsample(x))


def residual_stage(in_channels, channels, stride=1, dilation=1):
    return nn.Sequential(
        ResidualBlock3D(in_channels, channels, stride, dilation),
        ResidualBlock3D(channels, channels, 1, dilation),
    )


class MedicalNetEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = residual_stage(64, 64)
        self.layer2 = residual_stage(64, 128, stride=2)
        self.layer3 = residual_stage(128, 256, dilation=2)
        self.layer4 = residual_stage(256, 512, dilation=4)

    def forward(self, x):
        x = self.maxpool(torch.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.layer4(x)


class Classifier3DResNet18(nn.Module):
    def __init__(self, pretrain_path=None, device="cpu"):
        super().__init__()
        self.backbone = MedicalNetEncoder()
        if pretrain_path is not None:
            self._initialize_backbone(read_weights(pretrain_path))
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(512, 1)
        self.to(device)

    def _initialize_backbone(self, state):
        if "classifier.weight" in state or "backbone.classifier.weight" in state:
            raise ValueError("Use --checkpoint to load a fitted study classifier.")
        kernel = state.get("conv1.weight")
        if kernel is None or kernel.ndim != 5 or kernel.shape[1] == 0:
            raise ValueError("Missing MedicalNet conv1.weight tensor.")
        # Average the loaded pretrained kernels over input channels, then copy to both inputs.
        state["conv1.weight"] = kernel.mean(dim=1, keepdim=True).repeat(1, 2, 1, 1, 1)
        encoder = {key: value for key, value in state.items()
                   if key.startswith(("conv1.", "bn1.", "layer1.", "layer2.", "layer3.", "layer4."))}
        self.backbone.load_state_dict(encoder, strict=True)

    def forward(self, x):
        features = self.global_pool(self.backbone(x)).flatten(1)
        return self.classifier(features).squeeze(1)


def calculate_auc(model, data_loader, device):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for imgs, labels, _ in data_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)
            all_logits.extend(logits.cpu().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    if len(set(all_labels)) < 2:
        raise ValueError("Both outcome classes are required for AUC.")
    return roc_auc_score(all_labels, all_logits)


def train_model(model, train_loader, val_loader, device, epochs=500, lr=0.001, patience_limit=50,
                output=Path("runs/3d/best_model18-3.pth")):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Choose a new output path for this run: {output}")
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=20)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = float("-inf")
    patience = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for imgs, labels, _ in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        # Training AUC is a progress metric computed on augmented inputs.
        train_auc = calculate_auc(model, train_loader, device)
        val_auc = calculate_auc(model, val_loader, device)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            patience = 0
            temp = output.with_suffix(".pth.tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(output)
        else:
            patience += 1
        print(
            f"Epoch {epoch + 1}/{epochs} | Loss: {epoch_loss:.4f} | Train AUC: {train_auc:.4f} "
            f"| Val AUC: {val_auc:.4f} | Patience: {patience}/{patience_limit}"
        )

        scheduler.step(val_auc)

        if patience >= patience_limit:
            print(f"\nEarly stopping triggered at Epoch {epoch + 1}")
            print(f"  Best Val AUC: {best_val_auc:.4f}")
            break

    model.load_state_dict(read_weights(output))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pretrain", type=Path, help="Train from a MedicalNet ResNet-18 checkpoint")
    mode.add_argument("--checkpoint", type=Path, help="Evaluate a fitted classifier on the validation cohort")
    parser.add_argument("--output", type=Path, default=Path("runs/3d/best_model18-3.pth"))
    args = parser.parse_args()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_dataset = ATFPDataset(args.data_root / "valida-d.csv",
                              args.data_root / "preprocessed_data_pilot-validaN4", transform=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    model = Classifier3DResNet18(args.pretrain, device)
    if args.checkpoint:
        model.load_state_dict(read_weights(args.checkpoint), strict=True)
    else:
        train_dataset = ATFPDataset(args.data_root / "train-d.csv",
                                    args.data_root / "preprocessed_data_pilot-TrainN4", transform=True)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        model = train_model(model, train_loader, val_loader, device, output=args.output)
        print(f"Training AUC (augmented): {calculate_auc(model, train_loader, device):.4f}")
    print(f"Temporal validation AUC: {calculate_auc(model, val_loader, device):.4f}")


if __name__ == "__main__":
    main()
