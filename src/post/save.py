import numpy as np
from PIL import Image


def write_png(output_dir, t, img_gpu):
    image_cpu = np.rot90(img_gpu.to_numpy(), k=1)
    
    # save image
    output_dir.mkdir(exist_ok=True)
    img = Image.fromarray((image_cpu * 255).astype(np.uint8))
    img.save(output_dir / f"frame_{t:05f}.png")
