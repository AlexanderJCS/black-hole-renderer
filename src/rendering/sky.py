from PIL import Image
import numpy as np
import taichi as ti
import taichi.math as tm

from src import utils


pil = Image.open("resources/refined_galactic_plane_and_nebulae_1.png").convert("RGBA")
np_img = np.asarray(pil, dtype=np.float32) / 255.0
np_img = np.transpose(np_img, (1, 0, 2))

W, H = np_img.shape[0], np_img.shape[1]

spheremap_field = ti.Vector.field(4, dtype=ti.f32, shape=(W, H))
spheremap_field.from_numpy(np_img)


@ti.func
def sample_spheremap_uv(u: ti.f32, v: ti.f32) -> tm.vec3:
    # wrap u, clamp v
    u = u - ti.floor(u)                      # wrap to [0,1)
    v = ti.min(ti.max(v, 0.0), 1.0)          # clamp

    # continuous coordinates
    x = u * (W - 1)
    y = v * (H - 1)

    color_rgba = utils.bilinear(x, y, spheremap_field, 1, 0)
    color_rgb = tm.vec3(color_rgba[0], color_rgba[1], color_rgba[2])
    
    return color_rgb


@ti.func
def sky_color(ray_dir: ti.types.vector(3, dtype=ti.f32)) -> tm.vec3:
    # Sample the spheremap
    theta = ti.acos(ray_dir.y)
    phi = ti.atan2(ray_dir.z, ray_dir.x)
    u = (phi + tm.pi) / (2 * tm.pi)
    v = theta / tm.pi
    return sample_spheremap_uv(u, v)
