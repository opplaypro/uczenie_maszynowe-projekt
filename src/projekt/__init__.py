# %% import libraries
from pathlib import Path

import monai
import numpy as np
import torch as t
from monai.networks.nets.unet import UNet
from numpy.typing import NDArray
from sklearn.model_selection import train_test_split as tts
from torch.utils.data import DataLoader, Dataset

RANDOM_STATE = 67


# %% load data method
def load_data(
    data_path: Path | None = None,
    ) -> tuple[NDArray, NDArray]:
    """loads data from `./data/` and returns loaded NDArray

    Parameters
    ----------
    data_path: Path, optional
        path to data folder, default is `./data/`

    Returns
    -------
    NDArray
        loaded array from images.npy
    NDArray
        loaded array from segmentations.npy
    """
    data_path: Path = data_path or Path() / "data"
    imgs_path: Path = data_path / "images.npy"
    segm_path: Path = data_path / "segmentations.npy"
    imgs: NDArray = np.load(imgs_path)
    segm: NDArray = np.load(segm_path)
    segm.astype(bool)
    return imgs, segm


# %%split data into train and test arrays
def split_data(
    imgs: NDArray | None = None,
    segm: NDArray | None = None,
    img_dims: tuple[int, int, int] | None = None,
) -> dict[str, NDArray | tuple] | None:
    """Splits given data to train and test arrays

    if any of (`imgs`, `segm`, `img_dims`) is `None`,
    it loads data manually and sets img_dims to default value

    Parameters
    ----------
    imgs: NDArray, optional
        numpy array of loaded or preprocessed images
    segm: NDArray
        numpy array of loaded or preprocessed segmentation markers
    img_dims: tuple[int, int, int]
        size of one 3D image, each value relates to a dimension
        in imgs and segm array sizes

    Returns
    -------
    pass
    """
    # force load raw data if none is specified
    if imgs is None or segm is None or img_dims is None:
        imgs, segm = load_data()
        # pad imgs and segm to have size: (640, 320, 384), from (640, 308, 384)
    imgs = np.pad(imgs, ((0, 0), (0, 12), (0, 0)), mode="constant")
    segm = np.pad(segm, ((0, 0), (0, 12), (0, 0)), mode="constant")
        # split into arrays 64x320x384
    imgs_arr = imgs.reshape(-1, 64, 320, 384)
    segm_arr = segm.reshape(-1, 64, 320, 384)
    img_dims = (64, 320, 384)

    split: list[NDArray] = tts(imgs_arr, segm_arr, test_size=0.2,
                               random_state=RANDOM_STATE)
    return {
        "train_imgs": split[0],
        "test_imgs": split[1],
        "train_segm": split[2],
        "test_segm": split[3],
        "img_dims": img_dims,
    }


# %% dataset class
class SimpleDataset(Dataset):
    """Simple dataset class for loading images and segmentations"""

    def __init__(self, imgs: NDArray, segm: NDArray) -> None:
        self.imgs = imgs
        self.segm = segm

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, index: int):
        return self.imgs[index], self.segm[index]


# %% run the code
net = UNet(
    spatial_dims=3,
    in_channels=1,
    out_channels=1,
    channels=(2, 4, 8, 16),
    strides=(2, 2, 2),
)
loaded = load_data(Path("../../data/"))
data = split_data(
    loaded[0], loaded[1], (64, 320, 384)
)
net.
print("ended")

# %%
