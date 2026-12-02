import os
import io
import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
from config import Config
from builder import NASModelBuilder
from copy import deepcopy
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torchvision.transforms import v2
torch.set_float32_matmul_precision('high')

class FastCIFAR10(torch.utils.data.Dataset):
    def __init__(self, root, train=True, transform=None, device='cuda'):
        base_set = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        print(f">>> Loading data to VRAM ({'train' if train else 'test'})...")
        # Move the data to the GPU.
        self.data = torch.tensor(base_set.data).permute(0, 3, 1, 2).to(device)
        self.targets = torch.tensor(base_set.targets).long().to(device)
        
        # Apply transforms batch by batch in the training loop.
        
    def __getitem__(self, index):
        x = self.data[index]
        y = self.targets[index]
        return x, y

    def __len__(self):
        return len(self.data)


class FastCIFAR100(torch.utils.data.Dataset):
    """ CIFAR-100 için VRAM Optimize Dataset """
    def __init__(self, root, train=True, transform=None, device='cuda'):
        base_set = torchvision.datasets.CIFAR100(root=root, train=train, download=True)
        print(f">>> Loading FastCIFAR-100 to VRAM ({'train' if train else 'test'})...")
        # Move uint8 data to the GPU.
        self.data = torch.tensor(base_set.data).permute(0, 3, 1, 2).to(device)
        self.targets = torch.tensor(base_set.targets).long().to(device)
        
    def __getitem__(self, index):
        return self.data[index], self.targets[index]

    def __len__(self):
        return len(self.data)

class ModelEMA:
    """ Düzeltilmiş EMA: Bufferları kopyalar, Parametreleri ortalar """
    def __init__(self, model, decay=0.999):
        self.module = deepcopy(model)
        self.module.eval()
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            # 1. Update model parameters with EMA.
            for m_param, e_param in zip(model.parameters(), self.module.parameters()):
                e_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)
            
            # 2. Copy BatchNorm buffers.
            for m_buffer, e_buffer in zip(model.buffers(), self.module.buffers()):
                e_buffer.data.copy_(m_buffer.data)

class RealEvaluator:
    def __init__(self, subset_size=50000, is_search_mode=None):
        self.device = Config.DEVICE
        self.mixup_alpha = Config.MIXUP_ALPHA

        # --- Detect mode ---
        self.is_search_mode = subset_size <= 20000 if is_search_mode is None else is_search_mode

        if self.is_search_mode:
            print(">>> Mode: Fast search (balanced proxy)")
            self.batch_size = Config.NAS_BATCH_SIZE
            self.learning_rate = Config.NAS_LEARNING_RATE
            self.use_mixup = False

            self.transform = v2.Compose([
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD),
            ])
        else:
            print(">>> Mode: Final training (GPU augmentation: AutoAugment + AugMix)")
            self.use_mixup = Config.USE_MIXUP
            self.batch_size = Config.BATCH_SIZE
            self.learning_rate = Config.LEARNING_RATE
            
            # --- Strong augmentation pipeline ---
            aug_list = [
                v2.ToDtype(torch.float32, scale=True),
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomCrop(32, padding=4),
            ]
            
            # 1. AutoAugment.
            if getattr(Config, 'USE_AUTOAUGMENT', True):
                print(">>> AutoAugment: ACTIVE")
                aug_list.append(v2.AutoAugment(v2.AutoAugmentPolicy.CIFAR10))
            
            # 2. AugMix.
            print(">>> AugMix: ACTIVE (severity=3)")
            aug_list.append(v2.AugMix(severity=3, mixture_width=3))
                
            aug_list.extend([
                v2.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD),
                v2.RandomErasing(p=0.25),  # 3. Random erasing.
            ])
            self.transform = v2.Compose(aug_list)

        self.test_transform = v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=Config.NORM_MEAN, std=Config.NORM_STD),
        ])

        # --- Select dataset ---
        if Config.NUM_CLASSES == 10:
            print(">>> Dataset: Fast CIFAR-10")
            trainset = FastCIFAR10(root=Config.DATA_DIR, train=True, device=self.device)
            self.testset = FastCIFAR10(root=Config.DATA_DIR, train=False, transform=self.test_transform, device=self.device)
        elif Config.NUM_CLASSES == 100:
            print(">>> Dataset: Fast CIFAR-100")
            trainset = FastCIFAR100(root=Config.DATA_DIR, train=True, device=self.device)
            self.testset = FastCIFAR100(root=Config.DATA_DIR, train=False, device=self.device)
        else:
            print('No Dataset Found')

        subset_size = min(subset_size, len(trainset))
        if subset_size < len(trainset):
             self.train_subset = Subset(trainset, list(range(subset_size)))
             print(f">>> Using subset: {subset_size}")
             self.trainloader = DataLoader(self.train_subset, batch_size=self.batch_size, shuffle=True, pin_memory=False, num_workers=0, drop_last=True)
        else:
             self.trainloader = DataLoader(trainset, batch_size=self.batch_size, shuffle=True, pin_memory=False, num_workers=0, drop_last=True)

        self.testloader = DataLoader(self.testset, batch_size=self.batch_size, shuffle=False, num_workers=0)

        print(f">>> Evaluator ready | Train: {subset_size}, Test: {len(self.testset)}")

    # ---------------- Mixup ----------------
    def mixup_data(self, x, y, alpha=1.0):
        lam = np.random.beta(alpha, alpha) if alpha > 0 else 1
        index = torch.randperm(x.size(0)).to(self.device)
        return lam * x + (1 - lam) * x[index], y, y[index], lam

    # ---------------- CutMix ----------------
    def rand_bbox(self, size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        # uniform
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def cutmix_data(self, x, y, alpha=1.0):
        if alpha <= 0:
            return x, y, y, 1.0

        lam = np.random.beta(alpha, alpha)
        indices = torch.randperm(x.size(0)).to(self.device)
        shuffled_target = y[indices]

        bbx1, bby1, bbx2, bby2 = self.rand_bbox(x.size(), lam)

        # Use an out-of-place operation.
        x_new = x.clone()
        x_new[:, :, bbx1:bbx2, bby1:bby2] = x[indices, :, bbx1:bbx2, bby1:bby2]

        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size(-1) * x.size(-2)))
        return x_new, y, shuffled_target, lam

    # Shared loss for Mixup and CutMix.
    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    

    def accuracy(self,model):
        model.eval()
        test_correct = 0
        test_total = 0

        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for x, y in self.testloader:
                x = self.test_transform(x)
                out1 = model(x)
                out2 = model(torch.flip(x, [3]))
                probs = torch.softmax(out1, 1) + torch.softmax(out2, 1)
                _, pred = torch.max(probs, 1)
                test_total += y.size(0)
                test_correct += (pred == y).sum().item()
        return test_correct/test_total
    
    # ---------------- Evaluate ----------------
    def evaluate(self, checkpoint=None):
        if checkpoint is None:
            print("ERROR: No checkpoint data was provided.")
            return 0, 0, []

        # 1. Build the model from the checkpoint architecture.
        if "arch_matrix" in checkpoint:
            arch_matrix = checkpoint["arch_matrix"]
        else:
            print("ERROR: 'arch_matrix' is missing from the checkpoint.")
            return 0, 0, []

        print(">>> Evaluator: Rebuilding the model with ModelBuilder...")
        model = NASModelBuilder(arch_matrix, num_classes=Config.NUM_CLASSES)
        model.to(self.device)

        # 2. Load model weights.
        if "state_dict" in checkpoint:
            try:
                state_dict = checkpoint["state_dict"]
                
                # Remove the prefix added by torch.compile.
                new_state_dict = {}
                for k, v in state_dict.items():
                    # Strip the prefix when present.
                    new_key = k.replace("_orig_mod.", "")
                    new_state_dict[new_key] = v
                model.load_state_dict(new_state_dict)  # Strict loading is now supported.
                print(">>> Weights loaded successfully (prefix removed).")
            
            except Exception as e:
                print(f"!!! Critical error: {e}")
                # Retry with non-strict loading.
                model.load_state_dict(checkpoint["state_dict"], strict=False)
                
        """try:
            print(">>> Enabling torch.compile...")
            model = torch.compile(model) 
        except Exception as e:
            print(f"WARNING: torch.compile failed: {e}")"""

        total_epochs = checkpoint.get("max_epochs", Config.FINAL_EPOCHS)
        start_epoch = checkpoint.get("epoch", 0)

        # Label smoothing.
        criterion = nn.CrossEntropyLoss(label_smoothing=getattr(Config, 'LABEL_SMOOTHING', 0.1))

        # --- 3. Optimizer ---
        optimizer = optim.SGD(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=Config.WEIGHT_DECAY,
            momentum=Config.MOMENTUM,
            nesterov=True 
        )   


        if "optimizer" in checkpoint and checkpoint["optimizer"] is not None:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
                print(">>> Optimizer state loaded.")
                # Restore optimizer state.
                for group in optimizer.param_groups:
                    if 'initial_lr' not in group:
                        group['initial_lr'] = group.get('lr', 0.001)
            except:
                print(">>> WARNING: Starting the optimizer from scratch.")

        # --- 4. Scheduler ---
        warmup_epochs = 5 if not self.is_search_mode else 0
        if start_epoch == 0 and warmup_epochs > 0:
            print(f">>> Starting training from scratch with {warmup_epochs} warmup epochs.")
            main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_epochs - warmup_epochs,
                eta_min=1e-6
            )
            warmup_scheduler = optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.001, total_iters=warmup_epochs
            )
            scheduler = optim.lr_scheduler.SequentialLR(
                optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs]
            )
        else:
            print(f">>> Resuming training without warmup (epoch {start_epoch}).")
            last_ep_idx = start_epoch - warmup_epochs - 1
            if last_ep_idx < -1: last_ep_idx = -1
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=total_epochs - warmup_epochs,
                eta_min=1e-6,
                last_epoch=last_ep_idx
            )

        if "scheduler" in checkpoint and checkpoint["scheduler"] is not None:
            try:
                scheduler.load_state_dict(checkpoint["scheduler"])
                print(">>> Scheduler state loaded.")
            except:
                print(">>> INFO: Scheduler was reconfigured.")

        ema_model = None
        use_ema = not self.is_search_mode  # Use EMA only during final training.

        if use_ema:
            print(">>> EMA (Exponential Moving Average)")
            ema_model = ModelEMA(model)
            if "model_ema" in checkpoint:
                try:
                    ema_model.module.load_state_dict(checkpoint["model_ema"])
                    print(">>> EMA state loaded from the checkpoint.")
                except:
                    pass

        best_acc = 0.0
        loss_hist = []
        last_epoch = start_epoch
        base_path = Config.ARCH_PATH.replace('.pth', '')  # For example, "nas_model".

        print(f">>> Training started: epoch {start_epoch + 1}/{total_epochs} | device: {self.device}")

        try:
            for epoch in range(start_epoch, total_epochs):
                model.train()
                running_loss = 0.0
                current_lr = optimizer.param_groups[0]['lr']

                # --- Training loop ---
                for inputs, labels in self.trainloader:
                    with torch.no_grad():
                        inputs = self.transform(inputs)
                    optimizer.zero_grad()
                    with autocast(device_type="cuda" if torch.cuda.is_available() else "cpu",dtype=torch.bfloat16):
                        if self.use_mixup:
                            if np.random.rand() > 0.5:
                                inputs, a, b, lam = self.cutmix_data(inputs, labels, self.mixup_alpha)
                            else:
                                inputs, a, b, lam = self.mixup_data(inputs, labels, self.mixup_alpha)

                            outputs = model(inputs)
                            loss = self.mixup_criterion(criterion, outputs, a, b, lam)
                        else:
                            outputs = model(inputs)
                            loss = criterion(outputs, labels)

                    loss.backward()
                    optimizer.step()
                    if use_ema:
                        ema_model.update(model)
                    running_loss += loss.detach()

                epoch_loss = running_loss.item() / len(self.trainloader)
                loss_hist.append(epoch_loss)
                scheduler.step()
                last_epoch = epoch + 1
                if total_epochs >300 and epoch >550:
                    print(f"Accuracy -> {self.accuracy(model=model)}  ",end="")
                print(f"[Epoch {last_epoch}/{total_epochs}] Loss: {epoch_loss:.4f} | LR: {current_lr:.6f}")

                # --- Periodic checkpoint ---
                if (not self.is_search_mode and last_epoch % 50 == 0) or os.path.exists("SAVE_ME"):
                    save_name = f"{base_path}_{last_epoch}.pth"
                    print(f"Accuracy -> {self.accuracy(model=model)} | ",end="")
                    print(f">>> Saving checkpoint: {save_name}")

                    chk_data = {
                        'epoch': last_epoch,
                        'max_epochs': total_epochs,
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'arch_matrix': arch_matrix,
                        'state_dict': model.state_dict(),  # Model weights.
                        'model_ema': ema_model.module.state_dict() if use_ema else None
                    }
                    torch.save(chk_data, save_name)

                if os.path.exists("SAVE_ME"):
                    os.remove("SAVE_ME")
                    break

        except KeyboardInterrupt:
            print("\n>>> Training interrupted.")
        except Exception as e:
            print(f"Unexpected error: {e}")

        # --- Save final model ---
        if not self.is_search_mode:
            print(">>> Training complete. Preparing the final checkpoint...")
            final_path = Config.ARCH_PATH.replace('nas_model.pth', 'finished.pth')

            # 2. Prepare the final checkpoint.
            final_data = {
                'epoch': last_epoch,
                'max_epochs': total_epochs,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'arch_matrix': arch_matrix,
                'state_dict': model.state_dict(),
                'model_ema': ema_model.module.state_dict() if use_ema else None
            }

            # 3. Save the standard checkpoint.
            save_dir = os.path.dirname(Config.ARCH_PATH)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            torch.save(final_data, final_path)
            print(f"Checkpoint saved (unified format): {final_path}")

        # --- Final test ---
        print(">>> Final evaluation...")
        model.eval()

        train_correct = 0
        train_total = 0
        with torch.no_grad():
            for x, y in self.trainloader:
                x = self.test_transform(x)
                outputs = model(x)
                _, pred = torch.max(outputs, 1)
                train_total += y.size(0)
                train_correct += (pred == y).sum().item()
                
        return train_correct / train_total, self.accuracy(model=model), loss_hist
    