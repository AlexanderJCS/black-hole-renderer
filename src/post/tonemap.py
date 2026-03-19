import taichi as ti
import taichi.math as tm

from src import consts


@ti.func
def tonemap_aces(color):
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    return tm.clamp((color * (a * color + b)) / (color * (c * color + d) + e), 0.0, 1.0)


@ti.kernel
def tonemap(linear_image: ti.template(), srgb_image: ti.template()):
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        color = linear_image[x, y]
        srgb_image[x, y] = tonemap_aces(color)
