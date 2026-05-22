import pathlib

import numpy as np
from PIL import Image

import Imath
import OpenEXR


def write_png(output_dir, frame_idx, image):
    if isinstance(image, np.ndarray):
        image_cpu = image
    else:
        image_cpu = np.rot90(image.to_numpy(), k=1)
    
    # save image
    output_dir.mkdir(exist_ok=True)
    img = Image.fromarray((image_cpu * 255).astype(np.uint8))
    img.save(output_dir / f"frame_{frame_idx:04d}.png")


def _write_multilayer_exr(filename: str, layers: dict[str, np.ndarray], width: int, height: int):
    """
    Write a multi-layer OpenEXR file.

    layers: dict mapping channel names (e.g. "beauty.R") to float32 numpy arrays
            of shape (height, width)
    """
    header = OpenEXR.Header(width, height)
    header["compression"] = Imath.Compression(Imath.Compression.PIZ_COMPRESSION)
    header["channels"] = {
        name: Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))
        for name in layers
    }

    exr = OpenEXR.OutputFile(filename, header)
    exr.writePixels({name: arr.astype(np.float32).tobytes() for name, arr in layers.items()})
    exr.close()


def write_openexr(output_dir: pathlib.Path, frame_idx: int, beauty_gpu, spheremap_uv_img_gpu) -> None:
    """
    Write an OpenEXR file.
    :param output_dir: The output directory
    :param frame_idx: Index of the frame, used for naming the output file
    :param beauty_gpu: The non-tonemapped, linear image from [0, infinity)
    :param spheremap_uv_img_gpu: The UV of the image for spheremapping
    """
    
    if isinstance(beauty_gpu, np.ndarray):
        beauty_cpu = beauty_gpu
    else:
        beauty_cpu = np.rot90(beauty_gpu.to_numpy(), k=1)
    
    if isinstance(spheremap_uv_img_gpu, np.ndarray):
        spheremap_uv_img_cpu = spheremap_uv_img_gpu
    else:
        spheremap_uv_img_cpu = np.rot90(spheremap_uv_img_gpu.to_numpy(), k=1)
    
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"frame_{frame_idx:04d}.exr"
    
    _write_multilayer_exr(
        str(output_file),
        {
            "beauty.R": beauty_cpu[:, :, 0],
            "beauty.G": beauty_cpu[:, :, 1],
            "beauty.B": beauty_cpu[:, :, 2],
            "beauty.A": beauty_cpu[:, :, 3],
            "spheremapUV.R": spheremap_uv_img_cpu[:, :, 0],
            "spheremapUV.G": spheremap_uv_img_cpu[:, :, 1],
            "spheremapUV.B": np.zeros(spheremap_uv_img_cpu.shape[:-1]),
        },
        width=beauty_cpu.shape[1],
        height=beauty_cpu.shape[0],
    )
