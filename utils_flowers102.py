import hashlib
import os
from pathlib import Path

import numpy as np
import torch
import torch.utils
import torchvision
from PIL import Image
from scipy.io import loadmat
from torchvision.models import resnet18, vgg19, vgg16, resnet34, resnet152, googlenet, alexnet

import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets


TORCH_HUB_DIR = './TorchHub'

IMAGENET_VAL_DIR = Path('./dataset/val')
IMAGENET_VAL_GT = Path('./dataset/ILSVRC2012_validation_ground_truth.txt')
IMAGENET_META_MAT = Path('./dataset/devkit/ILSVRC2012_devkit_t12/data/meta.mat')
FLOWERS102_DIR = Path('./dataset/flowers102')

os.environ['TORCH_HOME'] = './TorchHub'


_dataset_name = ['imagenet', 'flowers102']

_mean = {
    'imagenet': [0.485, 0.456, 0.406],
    'flowers102': [0.485, 0.456, 0.406],
}

_std = {
    'imagenet': [0.229, 0.224, 0.225],
    'flowers102': [0.229, 0.224, 0.225],
}

_size = {
    'imagenet': (224, 224),
    'flowers102': (224, 224),
}

_num = {
    'imagenet': 1000,
    'flowers102': 102,
}


class FlatImageDataset(Dataset):
    """Fallback dataset that assigns deterministic pseudo labels when ImageFolder fails."""

    def __init__(self, root: Path, transform=None, num_classes: int = 1000):
        self.root = Path(root)
        self.transform = transform
        self.num_classes = num_classes
        self.samples = sorted(
            [p for p in self.root.glob('*') if p.is_file() and p.suffix.lower() in {'.jpeg', '.jpg', '.png'}],
            key=lambda p: p.name,
        )
        if not self.samples:
            raise RuntimeError(f"{self.root.resolve()} 下没有可用图像，请确认数据解压是否成功")

    def __len__(self):
        return len(self.samples)

    def _deterministic_label(self, path: Path) -> int:
        stem_digits = ''.join(ch for ch in path.stem if ch.isdigit())
        if stem_digits:
            idx = int(stem_digits)
        else:
            idx = int(hashlib.md5(path.stem.encode('utf-8')).hexdigest(), 16)
        return idx % self.num_classes

    def __getitem__(self, idx):
        path = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self._deterministic_label(path)
        return img, label


class FlatImageNetValDataset(Dataset):
    """ImageNet val flat folder + official ground-truth labels mapped to model class_idx."""

    def __init__(self, root: Path, gt_file: Path, meta_mat_file: Path, transform=None, num_classes: int = 1000):
        self.root = Path(root)
        self.gt_file = Path(gt_file)
        self.meta_mat_file = Path(meta_mat_file)
        self.transform = transform
        self.num_classes = num_classes

        self.samples = sorted(
            [p for p in self.root.glob('*') if p.is_file() and p.suffix.lower() in {'.jpeg', '.jpg', '.png'}],
            key=lambda p: p.name,
        )
        if not self.samples:
            raise RuntimeError(f"{self.root.resolve()} 下没有可用图像，请确认数据解压是否成功")

        if not self.gt_file.exists():
            raise FileNotFoundError(f"找不到 ground-truth 文件: {self.gt_file.resolve()}")
        if not self.meta_mat_file.exists():
            raise FileNotFoundError(f"找不到 meta.mat 文件: {self.meta_mat_file.resolve()}")

        with open(self.gt_file, 'r', encoding='utf-8') as f:
            gt_labels = [int(line.strip()) for line in f if line.strip()]

        if len(gt_labels) != len(self.samples):
            raise RuntimeError(
                f"ground-truth 数量与图像数量不一致: labels={len(gt_labels)}, images={len(self.samples)}"
            )

        ilsvrc_id_to_class_idx = load_imagenet_id_to_class_idx(self.meta_mat_file)
        self.labels = [ilsvrc_id_to_class_idx[label] for label in gt_labels]

        for label in self.labels:
            if label < 0 or label >= self.num_classes:
                raise RuntimeError(f"发现非法标签: {label}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        with Image.open(path) as img:
            img = img.convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def load_imagenet_id_to_class_idx(meta_mat_path: Path):
    meta = loadmat(str(meta_mat_path), squeeze_me=True)['synsets']

    leaf_items = []
    for item in meta:
        ilsvrc_id = int(item[0])
        wnid = str(item[1])
        num_children = int(item[4])
        if 1 <= ilsvrc_id <= 1000 and num_children == 0:
            leaf_items.append((ilsvrc_id, wnid))

    if len(leaf_items) != 1000:
        raise RuntimeError(f"从 meta.mat 中解析出的叶子类数量异常: {len(leaf_items)}")

    sorted_wnids = sorted([wnid for _, wnid in leaf_items])
    wnid_to_class_idx = {wnid: idx for idx, wnid in enumerate(sorted_wnids)}

    return {ilsvrc_id: wnid_to_class_idx[wnid] for ilsvrc_id, wnid in leaf_items}


def get_norm(dataset):
    assert dataset in _dataset_name, _dataset_name
    mean = torch.FloatTensor(_mean[dataset])
    std = torch.FloatTensor(_std[dataset])
    normalize = transforms.Normalize(mean, std)
    unnormalize = transforms.Normalize(- mean / std, 1 / std)
    return normalize, unnormalize


def normalize(x):
    mean = torch.Tensor([0.485, 0.456, 0.406])
    std = torch.Tensor([0.229, 0.224, 0.225])
    return (x - mean.type_as(x)[None, :, None, None]) / std.type_as(x)[None, :, None, None]


def _build_imagenet_dataset(root: Path, transform):
    try:
        dataset = datasets.ImageFolder(str(root), transform=transform)
        if len(dataset) > 0:
            print(f"[INFO] 使用 ImageFolder 读取 ImageNet 数据: {root}")
            return dataset
    except (FileNotFoundError, RuntimeError):
        pass

    if IMAGENET_VAL_GT.exists() and IMAGENET_META_MAT.exists():
        print('[INFO] 检测到平铺验证集，使用官方 ground-truth + meta.mat')
        return FlatImageNetValDataset(
            root=root,
            gt_file=IMAGENET_VAL_GT,
            meta_mat_file=IMAGENET_META_MAT,
            transform=transform,
            num_classes=_num['imagenet'],
        )

    if IMAGENET_VAL_GT.exists():
        print('[WARN] 找到了 ground-truth，但缺少 meta.mat，无法正确对齐到模型类别索引')
        print('[WARN] 回退到伪标签模式')
    else:
        print('[WARN] 未找到按类分目录数据，也未找到 ground-truth，回退到伪标签模式')
    return FlatImageDataset(root, transform=transform, num_classes=_num['imagenet'])


def _build_flowers102_dataset(transform, split: str):
    root = FLOWERS102_DIR
    root.mkdir(parents=True, exist_ok=True)
    print(f'[INFO] 使用 Flowers102 数据集, split={split}, root={root}')
    return datasets.Flowers102(
        root=str(root),
        split=split,
        transform=transform,
        download=True,
    )


def get_data_loader(
    dataset_name,
    batch_size=64,
    test=False,
    max_samples=None,
    val_ratio=0.02,
    seed=123,
    num_workers=4,
):
    if dataset_name not in _dataset_name:
        raise Exception('Invalid Dataset')

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])

    generator = torch.Generator().manual_seed(seed)
    num_workers = max(1, min(num_workers, os.cpu_count() or 1))
    pin_memory = torch.cuda.is_available()

    if dataset_name == 'imagenet':
        data_root = IMAGENET_VAL_DIR
        if not data_root.exists():
            raise FileNotFoundError(
                f'ImageNet validation目录不存在: {data_root.resolve()}，请先解压 ILSVRC2012_img_val.tar 到该目录'
            )
        base_dataset = _build_imagenet_dataset(data_root, transform)

        if max_samples is not None:
            limit = min(int(max_samples), len(base_dataset))
            if limit <= 0:
                raise ValueError('max_samples 必须是正整数')
            indices = torch.randperm(len(base_dataset), generator=generator)[:limit].tolist()
            base_dataset = torch.utils.data.Subset(base_dataset, indices)

        dataset_len = len(base_dataset)
        if dataset_len == 0:
            raise RuntimeError(f'{data_root.resolve()} 下没有可用图像，请确认数据解压是否成功')

        if test:
            return DataLoader(
                base_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=pin_memory,
            )

        val_ratio = max(0.001, min(val_ratio, 0.5))
        val_size = max(1, int(dataset_len * val_ratio))
        train_size = dataset_len - val_size
        if train_size <= 0:
            raise ValueError('val_ratio 过大，导致没有可用的训练样本')

        train_dataset, val_dataset = torch.utils.data.random_split(
            base_dataset,
            [train_size, val_size],
            generator=generator,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return train_loader, val_loader

    # flowers102
    if test:
        test_dataset = _build_flowers102_dataset(transform, split='test')
        if max_samples is not None:
            limit = min(int(max_samples), len(test_dataset))
            if limit <= 0:
                raise ValueError('max_samples 必须是正整数')
            indices = torch.randperm(len(test_dataset), generator=generator)[:limit].tolist()
            test_dataset = torch.utils.data.Subset(test_dataset, indices)
        return DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

    train_dataset = _build_flowers102_dataset(transform, split='train')
    val_dataset = _build_flowers102_dataset(transform, split='val')

    if max_samples is not None:
        train_limit = min(int(max_samples), len(train_dataset))
        val_limit = min(max(1, int(max_samples * 0.2)), len(val_dataset))
        if train_limit <= 0:
            raise ValueError('max_samples 必须是正整数')
        train_indices = torch.randperm(len(train_dataset), generator=generator)[:train_limit].tolist()
        val_indices = torch.randperm(len(val_dataset), generator=generator)[:val_limit].tolist()
        train_dataset = torch.utils.data.Subset(train_dataset, train_indices)
        val_dataset = torch.utils.data.Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader


def _replace_classifier(model, out_features: int):
    if hasattr(model, 'fc') and isinstance(model.fc, torch.nn.Module):
        if hasattr(model.fc, 'in_features'):
            model.fc = torch.nn.Linear(model.fc.in_features, out_features)
            return model

    if hasattr(model, 'classifier'):
        classifier = model.classifier
        if isinstance(classifier, torch.nn.Sequential):
            for idx in range(len(classifier) - 1, -1, -1):
                if isinstance(classifier[idx], torch.nn.Linear):
                    classifier[idx] = torch.nn.Linear(classifier[idx].in_features, out_features)
                    return model
        elif isinstance(classifier, torch.nn.Linear):
            model.classifier = torch.nn.Linear(classifier.in_features, out_features)
            return model

    if hasattr(model, 'heads') and hasattr(model.heads, 'head') and isinstance(model.heads.head, torch.nn.Linear):
        model.heads.head = torch.nn.Linear(model.heads.head.in_features, out_features)
        return model

    raise RuntimeError(f'无法自动替换分类头: {model.__class__.__name__}')


def prepare_for_model(args, device):
    num_classes = _num[args.dataset]
    use_pretrained = args.dataset == 'imagenet'

    if args.network == 'ShuffleNet':
        weights = torchvision.models.ShuffleNet_V2_X1_0_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.shufflenet_v2_x1_0(weights=weights)

    elif args.network == 'MobileNetV2':
        weights = torchvision.models.MobileNet_V2_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.mobilenet_v2(weights=weights)

    elif args.network == 'EfficientNetB0':
        weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.efficientnet_b0(weights=weights)

    elif args.network == 'GoogLeNet':
        weights = torchvision.models.GoogLeNet_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.googlenet(weights=weights)

    elif args.network == 'ResNet18':
        weights = torchvision.models.ResNet18_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.resnet18(weights=weights)

    elif args.network == 'EfficientNetB4':
        weights = torchvision.models.EfficientNet_B4_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.efficientnet_b4(weights=weights)

    elif args.network == 'ResNet34':
        weights = torchvision.models.ResNet34_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.resnet34(weights=weights)

    elif args.network == 'ResNet50':
        weights = torchvision.models.ResNet50_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.resnet50(weights=weights)

    elif args.network == 'ResNet101':
        weights = torchvision.models.ResNet101_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.resnet101(weights=weights)

    elif args.network == 'ResNet152':
        weights = torchvision.models.ResNet152_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.resnet152(weights=weights)

    elif args.network == 'EfficientNetB7':
        weights = torchvision.models.EfficientNet_B7_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.efficientnet_b7(weights=weights)

    elif args.network == 'ViTB16':
        weights = torchvision.models.ViT_B_16_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.vit_b_16(weights=weights)

    elif args.network == 'VGG16BN':
        weights = torchvision.models.VGG16_BN_Weights.DEFAULT if use_pretrained else None
        model = torchvision.models.vgg16_bn(weights=weights)

    else:
        raise Exception(f'Invalid Models: {args.network}')

    if num_classes != 1000:
        model = _replace_classifier(model, num_classes)

    return model
