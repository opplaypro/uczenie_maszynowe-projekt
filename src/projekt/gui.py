import sys
from pathlib import Path

import numpy as np
import streamlit as st
from numpy.typing import NDArray
from streamlit.web import cli as stcli


def load_data() -> tuple[NDArray, NDArray]:
    """Loads `.npy` and `.npz` image arrays from `./data/`.

    Returns
    -------
    NDArray
        Loaded array from `images.npy`.
    NDArray
        Loaded array from `prostate/swi_image.npz`.
    """
    data_path: Path = Path() / "data"
    imgs_path: Path = data_path / "images.npy"
    npz_path: Path = data_path / "prostate" / "swi_image.npz"
    imgs: NDArray = np.load(imgs_path)
    with np.load(npz_path) as npz_data:
        npz_imgs: NDArray = npz_data[npz_data.files[0]]
    return imgs, npz_imgs


@st.cache_resource
def gui_load_data() -> tuple[NDArray, NDArray]:
    return load_data()


def normalize_to_uint8(img: NDArray) -> NDArray:
    if img.dtype == np.uint8:
        return img
    img_min = img.min()
    img_max = img.max()
    if img_max == img_min:
        return np.zeros_like(img, dtype=np.uint8)
    img_normalized = (img - img_min) / (img_max - img_min)
    img_uint8 = (img_normalized * 255).astype(np.uint8)
    return img_uint8


def run_gui() -> None:
    st.set_page_config(
        page_title="Projekt",
        layout="centered",
    )
    st.title("Projekt")

    imgs, npz_imgs = gui_load_data()
    n_frames = min(imgs.shape[0], npz_imgs.shape[0])
    idx = st.slider("Select frame", 0, n_frames - 1, 0)

    npy_slice = normalize_to_uint8(imgs[idx])

    npz_frame = npz_imgs[idx]
    if npz_frame.ndim == 3:
        channel_idx = st.sidebar.slider("Select NPZ channel", 0, npz_frame.shape[-1] - 1, 0)
        npz_frame = npz_frame[..., channel_idx]
    npz_slice = normalize_to_uint8(npz_frame)

    cols = st.columns(2)
    with cols[0]:
        st.subheader("NPY")
        st.image(npy_slice, caption="images.npy", use_column_width=True)
    with cols[1]:
        st.subheader("NPZ")
        st.image(npz_slice, caption="prostate/swi_image.npz", use_column_width=True)


def main() -> None:
    if st.runtime.exists():  # type: ignore
        run_gui()
    else:
        sys.argv = ["streamlit", "run", __file__]
        sys.exit(stcli.main())


if __name__ == "__main__":
    main()
