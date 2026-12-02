import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import v2
from config import Config
from builder import NASModelBuilder
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# A100 Tensor Core optimization.
torch.set_float32_matmul_precision('high')

class FastCIFAR10Search(torch.utils.data.Dataset):
    """
    Search Modu için optimize edilmiş Veri Seti.
    Veriyi FLOAT32 ve NORMALIZE edilmiş şekilde VRAM'de saklar.
    """
    def __init__(self, root, train=True, device='cuda'):
        base_set = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        mode = "Train" if train else "Validation"
        print(f">>> [SearchData] Loading {mode} data (Float32) to VRAM...")
        
        data_tensor = torch.tensor(base_set.data).permute(0, 3, 1, 2).to(device)
        data_tensor = data_tensor.float() / 255.0
        
        mean = torch.tensor(Config.NORM_MEAN).view(1, 3, 1, 1).to(device)
        std = torch.tensor(Config.NORM_STD).view(1, 3, 1, 1).to(device)
        self.data = (data_tensor - mean) / std
        
        self.targets = torch.tensor(base_set.targets).long().to(device)
        
    def __getitem__(self, index):
        return self.data[index], self.targets[index]

    def __len__(self):
        return len(self.data)

class SearchEvaluator:
    def __init__(self, subset_size=50000, batch_size=None):
        self.device = Config.DEVICE
        self.batch_size = batch_size if batch_size else Config.NAS_BATCH_SIZE
        
        print(f">>> Starting SearchEvaluator (batch: {self.batch_size} | subset: {subset_size})")

        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomCrop(32, padding=4),
        ])

        full_trainset = FastCIFAR10Search(root=Config.DATA_DIR, train=True, device=self.device)
        self.valset = FastCIFAR10Search(root=Config.DATA_DIR, train=False, device=self.device)

        if subset_size < len(full_trainset):
            indices = list(range(subset_size))
            self.trainset = Subset(full_trainset, indices)
        else:
            self.trainset = full_trainset
            
        # Track model progress.
        self.model_status = {}  # {model_id: current_epoch}
        torch.backends.cudnn.benchmark = True
        self.status_lock = threading.Lock()
            
        print(">>> SearchEvaluator ready. Data is on the GPU as Float32.")

    def get_dataloader(self, is_train=True):
        dataset = self.trainset if is_train else self.valset
        return DataLoader(dataset, batch_size=self.batch_size, shuffle=is_train, num_workers=0, drop_last=is_train)

    def train_single_model(self, arch_matrix, epochs=25, model_id=0):
        """ Tekil Model Eğitimi (Optimize Edilmiş Bellek Yönetimi) """
        import gc  # Garbage collector.
        
        stream = torch.cuda.Stream()
        result_metrics = {}
        
        # Initialize progress state.
        with self.status_lock:
            self.model_status[model_id] = 0

        with torch.cuda.stream(stream):
            model = None
            optimizer = None
            scheduler = None
            
            try:
                model = NASModelBuilder(arch_matrix, num_classes=Config.NUM_CLASSES)
                model.to(self.device)
                model.train()

                optimizer = optim.SGD(model.parameters(), lr=Config.NAS_LEARNING_RATE, momentum=0.9, weight_decay=3e-4)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.001)
                criterion = nn.CrossEntropyLoss()
                
                train_loader = self.get_dataloader(is_train=True)
                val_loader = self.get_dataloader(is_train=False)  # Reuse the validation loader.
                
                loss_history = []
                
                for epoch in range(epochs):
                    epoch_loss = 0.0
                    steps = 0
                    
                    for x, y in train_loader:
                        x = self.augment(x)
                        optimizer.zero_grad(set_to_none=True)  # Release gradient buffers.
                        
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                            outputs = model(x)
                            loss = criterion(outputs, y)
                        
                        loss.backward()
                        optimizer.step()
                        epoch_loss += loss.item()
                        steps += 1
                    
                    scheduler.step()
                    avg_loss = epoch_loss / steps
                    loss_history.append(avg_loss)
                    
                    with self.status_lock:
                        self.model_status[model_id] = epoch + 1

                # --- Validation ---
                model.eval()
                correct = 0
                total = 0
                
                with torch.no_grad():
                    for x, y in val_loader:
                        # Use bfloat16 for validation.
                        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                            outputs = model(x)
                            _, predicted = torch.max(outputs.data, 1)
                        total += y.size(0)
                        correct += (predicted == y).sum().item()

                val_acc = correct / total
                
                result_metrics = {
                    "val_acc": val_acc,
                    "loss_history": loss_history,
                    "status": "success"
                }

            except Exception as e:
                print(f"!!! [Model {model_id}] Error: {e}")
                # Log the exception.
                result_metrics = {"val_acc": 0.0, "loss_history": [], "status": "failed"}
            
            finally:
                # --- Memory cleanup ---
                # 1. Release references.
                del model
                del optimizer
                del scheduler
                
                # 2. Run the garbage collector.
                gc.collect()
                
                # 3. Synchronize the GPU without blocking other threads with empty_cache().
                stream.synchronize()
        
        return result_metrics

    def _progress_monitor(self, stop_event, total_models):
        """ Arka planda çalışan kalp atışı monitörü (Dakikada bir) """
        while not stop_event.is_set():
            time.sleep(60)  # Wait one minute.
            if stop_event.is_set(): break
            
            status_msg = []
            with self.status_lock:
                for mid, epoch in self.model_status.items():
                    status_msg.append(f"M{mid+1}:Ep{epoch}")
            
            print(f">>> [Heartbeat] {' | '.join(status_msg)}")

    def evaluate_population(self, population, epochs=25):
        """ Orkestra Şefi: Paralel Eğitim ve Log Yönetimi """
        results = [0.0] * len(population)
        loss_histories = {}
        max_workers = getattr(Config, 'NAS_PARALLEL_JOBS',5)
        
        print(f"\n>>> [Parallel training] Training {len(population)} architectures with {max_workers} workers...")
        
        # Start the monitor thread.
        stop_event = threading.Event()
        monitor_thread = threading.Thread(target=self._progress_monitor, args=(stop_event, len(population)))
        monitor_thread.start()
        
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self.train_single_model, arch, epochs=epochs, model_id=i): i 
                for i, arch in enumerate(population)
            }
            
            for future in future_to_idx:
                idx = future_to_idx[future]
                try:
                    res = future.result()
                    if res["status"] == "success":
                        results[idx] = res["val_acc"]  # Return raw accuracy.
                        loss_histories[idx] = res["loss_history"]
                    else:
                        results[idx] = 0.0
                except Exception as e:
                    print(f"Model {idx} Exception: {e}")
                    results[idx] = 0.0

        # Stop the monitor.
        stop_event.set()
        monitor_thread.join()
        
        duration = time.time() - start_time
        
        # --- Iteration summary ---
        print("-" * 60)
        print(f"Iteration completed ({duration:.1f}s)")
        print(f"{'ID':<4} | {'Acc':<8} | {'Start Loss':<10} -> {'End Loss':<10} | {'Trend'}")
        print("-" * 60)
        
        for idx, acc in enumerate(results):
            if idx in loss_histories and loss_histories[idx]:
                hist = loss_histories[idx]
                start_l = hist[0]
                end_l = hist[-1]
                # Show a trend indicator.
                trend = "down" if end_l < start_l else "up"
                print(f"M{idx:<3} | {acc:.4f}   | {start_l:.4f}     -> {end_l:.4f}     | {trend}")
            else:
                print(f"M{idx:<3} | FAILED     | -            -> -            | -")
        print("-" * 60)

        return np.array(results), loss_histories