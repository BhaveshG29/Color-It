from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence
import numpy as np

import torch as t
from torch.utils.data import Dataset
from torchvision.datasets import STL10
from torchvision.datasets.utils import check_integrity, download_and_extract_archive
from torchvision.transforms import RandomHorizontalFlip, ToTensor

from colorimetry_lib import image_builder


# STL-10 unlabeled split: 100,000 RGB images, each 3 x 96 x 96 uint8.
_STL10_SIZE = 100_000
_IMAGE_SHAPE = (3, 96, 96)


def _prepare_unlabeled_file(root: str, download: bool) -> Path:
    """
    Ensures that the STL-10's unlabeled binary file is present and valid.
    Uses torchvision's download/extraction utilities without constructing STL10 itself, because constructing STL10 loads the whole split.
    """
    root_path = Path(root).expanduser()
    data_filename, data_md5 = STL10.train_list[2]
    data_path = root_path / STL10.base_folder / data_filename

    # This checks only the file this project uses, rather than all STL-10 splits.
    if check_integrity(str(data_path), data_md5):
        return data_path

    if not download:
        raise FileNotFoundError(f"STL-10 unlabeled data was not found or failed its integrity check: {data_path}. Set download=True to download it.")

    root_path.mkdir(parents=True, exist_ok=True)

    # This is the same archive download/extraction mechanism used by torchvision.datasets.STL10.download(), BUT without loading the image array.
    download_and_extract_archive(url=STL10.url, download_root=str(root_path), filename=STL10.filename, md5=STL10.tgz_md5)

    if not check_integrity(str(data_path), data_md5):
        raise RuntimeError(f"STL-10 unlabeled data is either still missing or corrupted after download: {data_path}")

    return data_path


class Dataset_Class(Dataset):
    def __init__(self, root:str = "../dataset", split:str = "unlabeled", indices:Optional[Sequence[int]] = None, download:bool = True, *, _data_path:Optional[Path] = None, _fallback_dataset:Optional[STL10] = None, _train:bool = False):
        super().__init__()

        if split != "unlabeled":
            raise ValueError("Dataset_Class expects split='unlabeled'; train/val/test are index-based subsets of this split.")

        self.root = os.fspath(Path(root).expanduser())
        self.indices = np.arange(_STL10_SIZE, dtype=np.int32)if indices is None else np.asarray(indices, dtype=np.int32)

        if self.indices.ndim != 1:
            raise ValueError("indices must be a one-dimensional sequence.")

        if self.indices.size and (np.any(self.indices < 0) or np.any(self.indices >= _STL10_SIZE)):
            raise IndexError("One or more indices are outside the STL-10 unlabeled split")

        self.to_tensor = ToTensor()
        self.randomflip = RandomHorizontalFlip(p=0.25) if _train else None
        
        self.dataset = _fallback_dataset
        self._data_path: Optional[str] = None
        self._data: Optional[np.memmap] = None
        self._memmap_pid: Optional[int] = None

        if self.dataset is not None:
            return

        try:
            data_path = Path(_data_path) if _data_path is not None else _prepare_unlabeled_file(self.root, download)
            self._data_path = os.fspath(data_path)

            # Opening a memmap maps the file; it does not read all image bytes into a NumPy array or materialize the complete dataset.
            self._data = self._open_memmap()
            self._memmap_pid = os.getpid()

        except Exception:
            # Fallback: Uses torchvision's original loading implementation if the memory-mapped route cannot be established.
            self.dataset = STL10(root=self.root,split="unlabeled", transform=None, download=download)

    def _open_memmap(self) -> np.memmap:
        if self._data_path is None:
            raise RuntimeError("The STL-10 memory-mapped file path is not set.")

        return np.memmap(self._data_path, dtype=np.uint8, mode="r", shape=(_STL10_SIZE, *_IMAGE_SHAPE))

    def _get_memmap(self) -> np.memmap:
        # Each DataLoader worker gets its own process-local mapping. The underlying file/page cache is shared by the OS.
        pid = os.getpid()

        if self._data is None or self._memmap_pid != pid:
            self._data = self._open_memmap()
            self._memmap_pid = pid

        return self._data

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, t.Tensor | int]:
        index = int(self.indices[idx])

        if self.dataset is not None:
            # Fallback path: torchvision returns a PIL image and an unused label.
            image, _ = self.dataset[index]
            rgb = self.to_tensor(image)
        else:
            # STL-10 stores each image as CHW with its two spatial axes swapped relative to torchvision's returned PIL image. This transpose reproduces torchvision's orientation exactly.
            raw_image = self._get_memmap()[index]
            image = np.ascontiguousarray(raw_image.transpose(2, 1, 0))

            # Converts uint8 HWC to f32 CHW in [0, 1], without a PIL intermediate or a per-sample ToTensor transform.
            rgb = t.from_numpy(image).permute(2, 0, 1).to(dtype=t.float32).div_(255.0)
        
        if self.randomflip is not None:
            rgb = self.randomflip(rgb)

        return {
                "rgb": rgb,
                "index": index,
                }


class Custom_Collator:
    def __call__(self, batch: list[dict]) -> dict[str, t.Tensor]:
        if not batch:
            raise ValueError("Empty batch")

        rgb = t.stack([sample["rgb"] for sample in batch], dim=0)

        return {
            "rgb": rgb,
            "index": t.tensor([sample["index"] for sample in batch], dtype=t.long),
        }


def split_dataset(root:str = "../dataset", seed:int = 42, download:bool = True, split_ratio: tuple[float, float, float] = (0.80, 0.10, 0.10)):
    """
    Randomly split STL-10's 100K unlabeled images into train/val/test.

    Default 80:10:10 split:
     Training = 80,000 images
     Validation = 10,000 images
     Testing = 10,000 images

    split_ratio: (train_ratio, validation_ratio, test_ratio); there sum must be 1.

    This returns (train_dataset, validation_dataset, test_dataset)
    """
    if len(split_ratio) != 3 or any(not 0 <= ratio <= 1 for ratio in split_ratio):
        raise ValueError("split_ratio must contain exactly three values between 0 and 1.")

    if abs(sum(split_ratio) - 1.0) > 1e-5:
        raise ValueError(f"Expected train_ratio + val_ratio + test_ratio = 1.0 but instead got sum {sum(split_ratio):.8f}.")

    dataset_size = _STL10_SIZE

    generator = t.Generator().manual_seed(seed)

    # int32 halves the permutation's storage compared with the default int64.
    permut = t.randperm(dataset_size, generator=generator, dtype=t.int32,).numpy()

    train_size = round(split_ratio[0] * dataset_size)
    val_size = round(split_ratio[1] * dataset_size)
    test_size = dataset_size - train_size - val_size

    if min(train_size, val_size, test_size) < 0:
        raise ValueError("The selected split ratios produce an invalid split.")

    train_idx = permut[:train_size]
    val_idx = permut[train_size : train_size + val_size]
    test_idx = permut[train_size + val_size :]

    try:
        # Downloads OR checks the data once. All three datasets then share the path and independently open mappings when needed.
        data_path = _prepare_unlabeled_file(root, download)

        train = Dataset_Class(root, split="unlabeled", indices=train_idx, download=False, _data_path=data_path, _train=True)
        val = Dataset_Class(root, split="unlabeled", indices=val_idx, download=False, _data_path=data_path, _train=False)
        test = Dataset_Class(root, split="unlabeled", indices=test_idx, download=False, _data_path=data_path, _train=False)

    except Exception:
        # If the memmap method fails, we preserve the old torchvision path and then load the full split once and share that one object across all subsets.
        base = STL10(root=root, split="unlabeled", transform=None, download=download)

        if len(base) != dataset_size:
            raise RuntimeError(f"Expected 100,000 STL-10 unlabeled images, but instead got {len(base)}.")

        train = Dataset_Class(root, split="unlabeled", indices=train_idx, download=False, _fallback_dataset=base, _train=True)
        val = Dataset_Class(root, split="unlabeled", indices=val_idx, download=False, _fallback_dataset=base, _train=False)
        test = Dataset_Class(root, split="unlabeled", indices=test_idx, download=False, _fallback_dataset=base, _train=False)

    return train, val, test
