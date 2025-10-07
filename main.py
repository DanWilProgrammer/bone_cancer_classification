"""
VUMC Bone Cancer AI Project - Segmentation + Patient-Level Classification
Combined 3D segmentation and patient-level classification for bone cancer imaging

Dependencies (suggested):
- python>=3.8
- numpy, scipy
- torch, torchvision
- nibabel or SimpleITK
- pydicom
- scikit-learn
- pyradiomics (optional)

Usage examples:
  python main.py --mode generate_synthetic
  python main.py --mode train_seg --data_dir ./data --out_dir ./out
  python main.py --mode train_cls --data_dir ./data --out_dir ./out
  python main.py --mode eval_cls --ckpt ./out/cls_best.pt --data_dir ./data
"""

import os
import argparse
import random
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam

# --------------------------- Utilities ---------------------------

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# --------------------------- Dataset ---------------------------

class BoneCancerDataset(Dataset):
    def __init__(self, data_dir, split='train', patch_size=(128,128,64), use_mask=True, use_dose=False, classification_labels=None):
        self.data_dir = Path(data_dir)
        self.patients = sorted([p for p in self.data_dir.iterdir() if p.is_dir()])
        self.patch_size = patch_size
        self.use_mask = use_mask
        self.use_dose = use_dose
        self.classification_labels = classification_labels  # dict: patient_name -> label

    def __len__(self):
        return len(self.patients)

    def __getitem__(self, idx):
        p = self.patients[idx]
        image_path = p / 'image.nii.gz'
        seg_path = p / 'seg.nii.gz'
        dose_path = p / 'dose.nii.gz'

        img = np.load(image_path) if image_path.suffix=='.npz' else np.load(image_path)  # placeholder
        img = np.expand_dims(img, 0)

        channels = [img]
        if self.use_dose and dose_path.exists():
            dose = np.load(dose_path)
            dose = np.expand_dims(dose, 0)
            channels.append(dose)

        x = np.concatenate(channels, axis=0)

        y_mask = None
        if self.use_mask and seg_path.exists():
            seg = np.load(seg_path) if seg_path.suffix=='.npz' else np.load(seg_path)
            seg = np.expand_dims(seg, 0)
            y_mask = seg

        y_cls = None
        if self.classification_labels is not None:
            y_cls = self.classification_labels[p.name]

        return {'image': torch.from_numpy(x).float(),
                'mask': None if y_mask is None else torch.from_numpy(y_mask).float(),
                'label': None if y_cls is None else torch.tensor(y_cls, dtype=torch.long)}

# --------------------------- UNet3D Segmentation ---------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class UNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=[32,64,128,256]):
        super().__init__()
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for f in features:
            self.encs.append(DoubleConv(in_channels, f))
            self.pools.append(nn.MaxPool3d(2))
            in_channels = f
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        self.upconvs = nn.ModuleList()
        self.decs = nn.ModuleList()
        rev = list(reversed(features))
        in_ch = features[-1]*2
        for f in rev:
            self.upconvs.append(nn.ConvTranspose3d(in_ch, f, 2, stride=2))
            self.decs.append(DoubleConv(in_ch, f))
            in_ch = f
        self.final_conv = nn.Conv3d(in_ch, out_channels, 1)

    def forward(self, x):
        skip_connections = []
        for enc, pool in zip(self.encs, self.pools):
            x = enc(x)
            skip_connections.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.upconvs, self.decs, reversed(skip_connections)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)
        return self.final_conv(x)

# --------------------------- Patient-level Classifier ---------------------------

class TumorFeatureClassifier(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=16, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes)
        )
    def forward(self, x):
        return self.net(x)

# --------------------------- Feature Extraction ---------------------------

def extract_features_from_mask(mask, image=None):
    mask = mask[0]
    volume = mask.sum()
    if image is not None:
        tumor_pixels = image[0][mask>0]
        mean_intensity = tumor_pixels.mean() if len(tumor_pixels)>0 else 0.0
        max_intensity = tumor_pixels.max() if len(tumor_pixels)>0 else 0.0
    else:
        mean_intensity, max_intensity = 0.0, 0.0
    return np.array([volume, mean_intensity, max_intensity], dtype=np.float32)

# --------------------------- Training / Evaluation Loops ---------------------------

def train_segmentation(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    for batch in loader:
        x = batch['image'].to(device)
        y = batch['mask'].to(device)
        optimizer.zero_grad()
        logits = model(x)
        bce = F.binary_cross_entropy_with_logits(logits, y)
        dice = dice_loss(logits, y)
        loss = bce + dice
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)

def train_classification(unet_model, classifier, loader, optimizer, device):
    classifier.train()
    features = []
    labels = []
    unet_model.eval()
    for batch in loader:
        x = batch['image'].to(device)
        y_cls = batch['label'].to(device)
        with torch.no_grad():
            logits_mask = unet_model(x)
            pred_mask = (torch.sigmoid(logits_mask) > 0.5).cpu().numpy()
            x_np = x.cpu().numpy()
            for i in range(x_np.shape[0]):
                feat = extract_features_from_mask(pred_mask[i:i+1], x_np[i:i+1])
                features.append(feat)
                labels.append(y_cls[i].cpu().numpy())
    features = torch.from_numpy(np.stack(features)).float().to(device)
    labels = torch.tensor(labels).to(device)
    optimizer.zero_grad()
    outputs = classifier(features)
    loss = nn.CrossEntropyLoss()(outputs, labels)
    loss.backward()
    optimizer.step()
    return loss.item()

# --------------------------- Dice Loss ---------------------------

def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    b = pred.size(0)
    pred_flat = pred.view(b, -1)
    target_flat = target.view(b, -1)
    intersect = (pred_flat * target_flat).sum(1)
    union = pred_flat.sum(1) + target_flat.sum(1)
    dice = (2 * intersect + eps) / (union + eps)
    return 1 - dice.mean()

# --------------------------- CLI / Orchestration ---------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['generate_synthetic','train_seg','train_cls','eval_cls'], default='train_seg')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--out_dir', type=str, default='./out')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    seed_everything()

    # Synthetic placeholder
    dataset = BoneCancerDataset(args.data_dir, use_mask=True, classification_labels={})
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    if args.mode == 'train_seg':
        model = UNet3D(in_channels=1, out_channels=1).to(device)
        optimizer = Adam(model.parameters(), lr=args.lr)
        for ep in range(args.epochs):
            loss = train_segmentation(model, loader, optimizer, device)
            print(f'Segmentation Epoch {ep+1}/{args.epochs}, Loss={loss:.4f}')
    elif args.mode == 'train_cls':
        unet_model = UNet3D(in_channels=1, out_channels=1).to(device)
        classifier = TumorFeatureClassifier(input_dim=3, hidden_dim=16, num_classes=2).to(device)
        optimizer = Adam(classifier.parameters(), lr=args.lr)
        for ep in range(args.epochs):
            loss = train_classification(unet_model, classifier, loader, optimizer, device)
            print(f'Classification Epoch {ep+1}/{args.epochs}, Loss={loss:.4f}')

