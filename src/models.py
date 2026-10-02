"""Real reconstruction and PatchCore-style anomaly detectors."""
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights
from .config import ROOT, SIZE, SEED

os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
torch.set_num_threads(min(4, os.cpu_count() or 1))


def choose_device(name="auto"):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def image_tensor(image, size=SIZE):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, paths, size=SIZE, preload=False):
        self.paths, self.size = paths, size
        self.cache = None
        if preload:
            # Decode large PNGs once. Repeated disk decoding otherwise dominates
            # GPU training; this changes neither pixels nor training order.
            self.cache = []
            for path in paths:
                with Image.open(path) as image:
                    self.cache.append(image_tensor(image, size))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.cache is not None:
            return self.cache[index]
        with Image.open(self.paths[index]) as image:
            return image_tensor(image, self.size)


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(24, 48, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(48, 96, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(96, 16, 4, 2, 1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(16, 96, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(96, 48, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(48, 24, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(24, 3, 4, 2, 1), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x))


class PatchFeatures(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        x = self.stem((x - self.mean) / self.std)
        f2 = self.layer2(x)
        f3 = self.layer3(f2)
        f2 = nn.functional.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = nn.functional.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = nn.functional.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


def greedy_coreset(features, count=2048, projection_dim=128, seed=SEED):
    """Projected farthest-first centers, returned in ORIGINAL feature space."""
    if len(features) <= count:
        return features
    generator = torch.Generator(device=features.device).manual_seed(seed)
    projection = torch.randn(features.shape[1], projection_dim, device=features.device,
                             generator=generator) / projection_dim ** .5
    projected = features @ projection
    nearest = torch.full((len(features),), float("inf"), device=features.device)
    current = seed % len(features)
    indices = []
    for _ in range(count):
        indices.append(current)
        distance = ((projected - projected[current]) ** 2).sum(dim=1)
        nearest = torch.minimum(nearest, distance)
        nearest[current] = -1  # Do not select the same row twice for tied embeddings.
        current = int(nearest.argmax())
    return features[indices].contiguous()


def nearest_distances(queries, bank, chunk_size=1024):
    """Exact Euclidean distance, bounded temporary query-memory usage."""
    if len(bank) == 0:
        raise ValueError("Empty patch memory")
    values = []
    for chunk in queries.split(chunk_size):
        d2 = (chunk.square().sum(1)[:, None] + bank.square().sum(1)[None, :]
              - 2 * (chunk @ bank.T))
        values.append(d2.clamp_min(0).min(dim=1).values.sqrt())
    return torch.cat(values)


def fit_patchcore(paths, device, size=SIZE, bank_size=2048, candidate_limit=60000, patches_per_image=128):
    torch.manual_seed(SEED)
    features = PatchFeatures().to(device)
    generator = np.random.default_rng(SEED)
    candidates, priorities = None, None
    loader = torch.utils.data.DataLoader(ImageDataset(paths, size), batch_size=4, shuffle=False)
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            spatial = features(batch.to(device))
            # Equal per-image sampling; uniform priority reservoir.
            patches = spatial.permute(0, 2, 3, 1).reshape(len(batch), -1, spatial.shape[1])
            selection = [generator.choice(patches.shape[1], min(patches_per_image, patches.shape[1]), replace=False)
                         for _ in batch]
            new = torch.cat([patches[k, selection[k]] for k in range(len(batch))]).cpu()
            keys = generator.random(len(new))
            candidates = new if candidates is None else torch.cat([candidates, new])
            priorities = keys if priorities is None else np.concatenate([priorities, keys])
            if len(candidates) > candidate_limit:
                keep = np.argpartition(priorities, -candidate_limit)[-candidate_limit:]
                candidates, priorities = candidates[keep], priorities[keep]
            if i % 25 == 0:
                print(f"features {min((i+1)*4,len(paths))}/{len(paths)}", flush=True)
        print(f"Greedy coreset {len(candidates)} -> {bank_size}", flush=True)
        bank = greedy_coreset(candidates.to(device), bank_size).cpu()
    return features, bank


def fit_autoencoder(paths, device, epochs=30, size=SIZE):
    torch.manual_seed(SEED)
    model = Autoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(SEED)
    loader = torch.utils.data.DataLoader(ImageDataset(paths, size, preload=True), batch_size=16,
                                        shuffle=True, generator=generator)
    losses = []
    for epoch in range(epochs):
        total = 0.
        model.train()
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(paths))
        print(f"AE epoch {epoch+1}/{epochs} MSE={losses[-1]:.6f}", flush=True)
    return model.eval(), losses


class Detector:
    def __init__(self, method, model, device, size=SIZE, bank=None, calibration=None):
        self.method, self.model, self.device = method, model.eval().to(device), device
        self.size = size
        self.bank = bank.to(device) if bank is not None else None
        self.calibration = calibration

    def infer(self, image):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        batch = image_tensor(image, self.size).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            if self.method.startswith("patchcore"):
                features = self.model(batch)[0]
                h, w = features.shape[1:]
                queries = features.permute(1, 2, 0).reshape(-1, features.shape[0])
                small = nearest_distances(queries, self.bank).reshape(1, 1, h, w)
                amap = nn.functional.interpolate(small, size=(self.size, self.size),
                                                 mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                amap = gaussian_filter(amap, sigma=4)
            else:
                reconstruction = self.model(batch)
                amap = (reconstruction - batch).square().mean(dim=1)[0].cpu().numpy()
                amap = gaussian_filter(amap, sigma=2)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        return dict(score=float(amap.max()), anomaly_map=amap, latency_ms=elapsed)

    @classmethod
    def load(cls, path, device=None, backbone=None):
        device = choose_device() if device is None else device
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        method = checkpoint["method"]
        if method.startswith("patchcore"):
            if backbone is None:
                backbone = PatchFeatures(pretrained=False)
                state = torch.load(Path(path).parent.parent / "backbone.pt", map_location="cpu", weights_only=True)
                backbone.load_state_dict(state)
            model = backbone
        else:
            model = Autoencoder()
            model.load_state_dict(checkpoint["state_dict"])
        return cls(method, model, device, checkpoint["size"], checkpoint.get("bank"), checkpoint["calibration"])
