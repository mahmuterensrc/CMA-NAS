import torch


class Config:
    # --- Hardware ---
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use 0 on Windows or 4 on Linux.
    NUM_WORKERS = 0

    # --- Dataset settings ---
    USE_AUGMENTATION = True
    INPUT_SIZE = (32, 32)
    INPUT_CHANNELS = 3
    NUM_CLASSES = 10

    # NAS parameters
    BASE_CHANNELS = 64
    MAX_CHANNELS = 512
    MIN_SPATIAL_SIZE = 4
    SKIP_DENSITY_TARGET = 0.20
    EARLY_POOLING_RATIO = 0.33
    TARGET_FLOPS = 800e6
    TARGET_PARAMS = 30e6
    MAX_PARAMS_LIMIT = 80e6
    W_ACC = 10.0  # Proxy accuracy weight.
    W_FLOPS = 2.0  # Speed penalty.
    W_PARAMS = 1.0  # Model size penalty.
    PROXY_AUGMENTATION = "cutout"  # Options: "cutout", "standard", or "mixup".
    PROXY_VALIDATION_SPLIT = 0.2  # Fraction reserved for validation.

    # Use the same normalization for training and testing.
    NORM_MEAN = (0.485, 0.456, 0.406)
    NORM_STD = (0.229, 0.224, 0.225)

    # --- Training hyperparameters ---
    BATCH_SIZE = 128
    LEARNING_RATE = 0.1
    MIN_LR = 0.0001
    NAS_EPOCHS = 30  # Epochs per search evaluation.
    NAS_BATCH_SIZE = 128
    NAS_LEARNING_RATE = 0.0025
    LABEL_SMOOTHING = 0.1  # Reduce overconfidence.
    DROPOUT_RATE = 0.2  # Dropout rate for the final layer.
    DROP_PATH_PROB = 0.2
    USE_AUTOAUGMENT = True  # Enable stronger augmentation.
    WEIGHT_DECAY = 1e-4  # Regularization
    GRAD_CLIP = 5.0
    MOMENTUM = 0.9
    FINAL_EPOCHS = 50  # Epochs for final training.
    NAS_PARALLEL_JOBS = 5
    NAS_BATCHES_PER_ITER = 1

    USE_MIXUP = True
    MIXUP_ALPHA = 0.2

    # --- File paths ---
    DATA_DIR = './data'
    MODEL_PATH = 'nas_model_periodic_save.pth'
    ARCH_PATH = './checkpoints/nas_model.pth'