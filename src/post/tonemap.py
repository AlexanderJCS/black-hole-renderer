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
    """
    :param linear_image: RGBA linear image
    :param srgb_image: tonemapped, RGBA sRGB image.
    :return: None. Modifies srgb_image given linear_image.
    """
    
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        linear_color = linear_image[x, y]
        srgb_image[x, y] = tm.vec4(tonemap_aces(linear_color.rgb), linear_color.a)
