import torch
import torchvision.transforms as transforms
from PIL import Image
import torchvision
import numpy as np
import torch.nn.functional as F
import os

from config import Config

# --- Settings ---
IMAGE_PATH = os.path.join("test_images", "at.png")
MODEL_PATH = os.path.join("../test_log", "finished_jit.pt")

CIFAR100_LABELS = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
    'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
    'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
    'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
    'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
    'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
    'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
    'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
    'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
    'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
    'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
    'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
    'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]


def load_jit_model(path, device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model bulunamadı: {path}")

    model = torch.jit.load(path, map_location=device)
    model.eval()
    return model


def run_test(img_path=IMAGE_PATH):
    IMAGE_PATH=img_path
    device = Config.DEVICE
    print(f">>> Device: {device}")

    # 1. Load the JIT model.
    try:
        model = load_jit_model(MODEL_PATH, device)
        print(">>> JIT model loaded.")
    except Exception as e:
        print(f"Model loading error: {e}")
        return

    # 2. Load the image.
    if not os.path.exists(IMAGE_PATH):
        print(f"ERROR: {IMAGE_PATH} does not exist.")
        return

    img = Image.open(IMAGE_PATH).convert("RGB")

    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORM_MEAN, Config.NORM_STD)
    ])

    img_tensor = transform(img).unsqueeze(0).to(device)

    # 3. Predict.
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        top5_prob, top5_catid = torch.topk(probs, 5)

    print("\n" + "=" * 40)
    print("TOP-5 PREDICTIONS")
    print("=" * 40)

    for i in range(5):
        score = top5_prob[0][i].item() * 100
        idx = top5_catid[0][i].item()
        label = CIFAR100_LABELS[idx]

        bar = "#" * int(score / 2)
        print(f"{i+1}. {label:<15}: %{score:.2f} {bar}")


def compute_dataset_accuracy(model):
    device = Config.DEVICE
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(Config.INPUT_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(Config.NORM_MEAN, Config.NORM_STD)
    ])

    trainset = torchvision.datasets.CIFAR100(
        root=Config.DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    testset = torchvision.datasets.CIFAR100(
        root=Config.DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS
    )

    testloader = torch.utils.data.DataLoader(
        testset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS
    )

    train_correct = train_total = 0
    test_correct = test_total = 0

    with torch.no_grad():

        # Training accuracy.
        for x, y in trainloader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            train_correct += (pred == y).sum().item()
            train_total += y.size(0)

        # Test accuracy with horizontal-flip TTA.
        for x, y in testloader:
            x, y = x.to(device), y.to(device)

            out1 = model(x)
            out2 = model(torch.flip(x, [3]))

            probs = F.softmax(out1, 1) + F.softmax(out2, 1)
            pred = probs.argmax(1)

            test_correct += (pred == y).sum().item()
            test_total += y.size(0)

    print("\n" + "=" * 50)
    print(f"Train Accuracy: {train_correct / train_total:.4f}")
    print(f"Test  Accuracy: {test_correct / test_total:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    model = load_jit_model(MODEL_PATH, Config.DEVICE)

    compute_dataset_accuracy(model)
    run_test()