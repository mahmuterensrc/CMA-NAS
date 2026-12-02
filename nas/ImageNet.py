import os
import shutil
import time
import itertools
from copy import deepcopy
from typing import Optional

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import autocast, GradScaler

# --- FFCV imports ---
from ffcv.loader import Loader, OrderOption
from ffcv.transforms import (
    ToTensor,
    ToDevice,
    ToTorchImage,
    NormalizeImage,
    RandomHorizontalFlip,
    Squeeze,
)
from ffcv.fields.decoders import (
    RandomResizedCropRGBImageDecoder,
    CenterCropRGBImageDecoder,
)

# Project modules
from config import Config
from builder import NASModelBuilder


class ModelEMA:
    """Exponential Moving Average (EMA) for better generalization."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay

    def update(self, model: nn.Module) -> None:
        with torch.no_grad():
            for m_param, e_param in zip(model.parameters(), self.module.parameters()):
                e_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)
            for m_buffer, e_buffer in zip(model.buffers(), self.module.buffers()):
                e_buffer.data.copy_(m_buffer.data)


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class ImageNetEvaluator:
    """Evaluates NAS architectures on ImageNet using FFCV for efficient data loading."""

    def __init__(
        self,
        dataset_path: str,
        local_storage_path: Optional[str] = None,
        memory_storage_path: Optional[str] = None,
    ):
        self.device = torch.device(Config.DEVICE)
        print(">>> Starting ImageNet evaluator (smart storage mode)...")

        self.dataset_path = dataset_path
        self.local_storage_path = local_storage_path
        self.memory_storage_path = memory_storage_path

        if self.local_storage_path:
            os.makedirs(self.local_storage_path, exist_ok=True)
        if self.memory_storage_path:
            os.makedirs(self.memory_storage_path, exist_ok=True)

        self.final_train_paths = []
        self.final_val_path = ""

        self.smart_load_files()
        self.setup_loaders()

    def check_space(self, path: str, needed_gb: float) -> bool:
        """Check whether the given path has enough free disk space in GB."""
        _, _, free = shutil.disk_usage(path)
        free_gb = free / (1024**3)
        # Reserve 3 GB of free space.
        return free_gb > (needed_gb + 3.0)

    def smart_copy(self, filename: str, estimated_size_gb: float) -> str:
        """Try local storage first, memory storage second, and the dataset source last."""
        src = os.path.join(self.dataset_path, filename)

        # 1. Check local storage if configured.
        if self.local_storage_path:
            local_dst = os.path.join(self.local_storage_path, filename)
            if os.path.exists(local_dst):
                print(f"{filename} is already in local storage.")
                return local_dst

            if self.check_space(self.local_storage_path, estimated_size_gb):
                print(f"Copying {filename} to local storage ({self.local_storage_path})...")
                try:
                    shutil.copy(src, local_dst)
                    return local_dst
                except Exception as e:
                    print(f"Local storage copy failed: {e}. Trying another location.")
                    if os.path.exists(local_dst):
                        os.remove(local_dst)  # Remove incomplete file.

        # 2. Check available memory if memory storage is configured.
        if self.memory_storage_path:
            memory_dst = os.path.join(self.memory_storage_path, filename)
            if os.path.exists(memory_dst):
                print(f"{filename} is already in memory storage.")
                return memory_dst

            ram_free = psutil.virtual_memory().available / (1024**3)
            if ram_free > (estimated_size_gb + 5.0):  # Reserve 5 GB for the OS.
                print(f"Copying {filename} to memory storage ({self.memory_storage_path})...")
                try:
                    shutil.copy(src, memory_dst)
                    return memory_dst
                except Exception as e:
                    print(f"Memory storage copy failed: {e}.")
                    if os.path.exists(memory_dst):
                        os.remove(memory_dst)

        # 3. Read directly from the dataset source as a last resort.
        print(f"Reading {filename} directly from the dataset directory.")
        return src

    def smart_load_files(self) -> None:
        print("\n>>> Smart storage manager is running...")

        def get_size(name: str) -> float:
            p = os.path.join(self.dataset_path, name)
            return os.path.getsize(p) / (1024**3) if os.path.exists(p) else 0.0

        # 1. Load validation data first.
        val_name = "val.beton"
        self.final_val_path = self.smart_copy(val_name, get_size(val_name))

        # 2. Load training shards in order.
        part_files = sorted(
            f
            for f in os.listdir(self.dataset_path)
            if f.startswith("train_part") and f.endswith(".beton")
        )

        for part_file in part_files:
            final_path = self.smart_copy(part_file, get_size(part_file))
            self.final_train_paths.append(final_path)

        local_directory = (
            os.path.normcase(os.path.abspath(self.local_storage_path))
            if self.local_storage_path
            else None
        )
        memory_directory = (
            os.path.normcase(os.path.abspath(self.memory_storage_path))
            if self.memory_storage_path
            else None
        )

        print("\nFinal storage plan:")
        print(f"   Validation : {self.final_val_path}")
        for i, p in enumerate(self.final_train_paths):
            path_directory = os.path.normcase(os.path.abspath(os.path.dirname(p)))
            if local_directory and path_directory == local_directory:
                source_type = "LOCAL"
            elif memory_directory and path_directory == memory_directory:
                source_type = "MEMORY"
            else:
                source_type = "DATASET"
            print(f"   Train Part {i}: {p} [{source_type}]")
        print("-" * 40)

    def setup_loaders(self) -> None:
        imagenet_mean = np.array(Config.NORM_MEAN) * 255
        imagenet_std = np.array(Config.NORM_STD) * 255

        system_cpu_count = os.cpu_count() or 1
        actual_workers = min(Config.NUM_WORKERS, system_cpu_count)

        print(
            f">>> Worker count: configured={Config.NUM_WORKERS}, "
            f"available={system_cpu_count}, selected={actual_workers}"
        )

        train_pipeline = {
            "image": [
                RandomResizedCropRGBImageDecoder((224, 224)),
                RandomHorizontalFlip(),
                ToTensor(),
                ToDevice(self.device, non_blocking=True),
                ToTorchImage(),
                NormalizeImage(imagenet_mean, imagenet_std, np.float16),
            ],
            "label": [ToTensor(), ToDevice(self.device, non_blocking=True), Squeeze()],
        }

        val_pipeline = {
            "image": [
                CenterCropRGBImageDecoder((224, 224), ratio=224 / 256),
                ToTensor(),
                ToDevice(self.device, non_blocking=True),
                ToTorchImage(),
                NormalizeImage(imagenet_mean, imagenet_std, np.float16),
            ],
            "label": [ToTensor(), ToDevice(self.device, non_blocking=True), Squeeze()],
        }

        print(">>> Preparing data loaders...")

        self.train_loaders = [
            Loader(
                p,
                batch_size=Config.BATCH_SIZE,
                num_workers=actual_workers,
                order=OrderOption.RANDOM,
                pipelines=train_pipeline,
                os_cache=True,
            )
            for p in self.final_train_paths
        ]

        self.val_loader = Loader(
            self.final_val_path,
            batch_size=Config.BATCH_SIZE,
            num_workers=actual_workers,
            order=OrderOption.SEQUENTIAL,
            pipelines=val_pipeline,
            os_cache=True,
        )

        print(">>> Ready to train.")

    def train_imagenet(self, arch_matrix: np.ndarray) -> None:
        print(f">>> Building model (classes: {Config.NUM_CLASSES})...")
        model = NASModelBuilder(arch_matrix, num_classes=Config.NUM_CLASSES).to(self.device)
        ema_model = ModelEMA(model, decay=0.999)

        criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.SGD(
            model.parameters(),
            lr=Config.LEARNING_RATE,
            momentum=Config.MOMENTUM,
            weight_decay=Config.WEIGHT_DECAY,
        )

        total_batches = sum(len(loader) for loader in self.train_loaders)

        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=Config.LEARNING_RATE,
            steps_per_epoch=total_batches,
            epochs=Config.FINAL_EPOCHS,
            pct_start=0.05,
        )

        scaler = GradScaler()
        best_acc = 0.0

        for epoch in range(Config.FINAL_EPOCHS):
            model.train()
            batch_time = AverageMeter()
            losses = AverageMeter()
            end = time.time()

            print(f"\n[Epoch {epoch + 1}/{Config.FINAL_EPOCHS}] Training started...")

            combined_loader = itertools.chain(*self.train_loaders)

            for i, (images, target) in enumerate(combined_loader):
                optimizer.zero_grad()

                with autocast("cuda", dtype=torch.float16):
                    output = model(images)
                    loss = criterion(output, target)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), Config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                ema_model.update(model)

                losses.update(loss.item(), images.size(0))
                batch_time.update(time.time() - end)
                end = time.time()

                if i % 100 == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"Iter [{i}/{total_batches}] Time {batch_time.val:.3f} "
                        f"Loss {losses.val:.4f} LR {lr:.5f}"
                    )

            print(">>> Validation...")
            acc1 = self.validate(ema_model.module)

            is_best = acc1 > best_acc
            best_acc = max(acc1, best_acc)

            save_dict = {
                "epoch": epoch + 1,
                "arch_matrix": arch_matrix,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.module.state_dict(),
                "best_acc1": best_acc,
            }
            if is_best or (epoch + 1) % 5 == 0:
                self.save_checkpoint(save_dict, is_best)

            print(
                f"Epoch complete: validation accuracy (EMA): {acc1:.2f}% "
                f"(best: {best_acc:.2f}%)"
            )

    def validate(self, model: nn.Module) -> float:
        model.eval()
        top1 = AverageMeter()

        with torch.no_grad():
            for images, target in self.val_loader:
                with autocast("cuda", dtype=torch.float16):
                    output = model(images)

                acc1, _ = self.accuracy(output, target, topk=(1, 5))
                top1.update(acc1[0], images.size(0))

        return top1.avg.item()

    def save_checkpoint(self, state: dict, is_best: bool) -> None:
        save_dir = os.path.dirname(Config.ARCH_PATH)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        torch.save(state, Config.ARCH_PATH)
        if is_best:
            best_path = (
                os.path.join(save_dir, "model_best_imagenet.pth")
                if save_dir
                else "model_best_imagenet.pth"
            )
            torch.save(state, best_path)

    def accuracy(self, output: torch.Tensor, target: torch.Tensor, topk=(1,)):
        with torch.no_grad():
            maxk = max(topk)
            batch_size = target.size(0)
            _, pred = output.topk(maxk, 1, True, True)
            pred = pred.t()
            correct = pred.eq(target.view(1, -1).expand_as(pred))
            res = []
            for k in topk:
                correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
                res.append(correct_k.mul_(100.0 / batch_size))
            return res