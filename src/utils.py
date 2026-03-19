import taichi as ti
import taichi.math as tm


@ti.func
def bilinear(x: ti.f32, y: ti.f32, field: ti.template(), x_wrap: ti.i32, y_wrap: ti.i32):
    """
    Bilinearly interpolate an image
    :param x: The x coordinate (from [0, image width))
    :param y: The y coordinate (from [0, image height])
    :param field: The image to interpolate
    :param x_wrap: The rule for wrapping the x-coordinate. 1 = wrap, 0 = clamp
    :param y_wrap: The rule for wrapping the y-coordinate. 1 = wrap, 0 = clamp
    :return: The interpolated value
    """
    
    w = field.shape[0]
    h = field.shape[1]
    
    x0 = ti.cast(ti.floor(x), ti.i32)
    y0 = ti.cast(ti.floor(y), ti.i32)
    x1 = (x0 + 1) % w if x_wrap == 1 else ti.min(x0 + 1, w - 1)
    y1 = (y0 + 1) % h if y_wrap == 1 else ti.min(y0 + 1, h - 1)
    
    sx = x - x0
    sy = y - y0
    
    c00 = field[x0, y0]
    c10 = field[x1, y0]
    c01 = field[x0, y1]
    c11 = field[x1, y1]
    
    c0 = tm.mix(c00, c10, sx)
    c1 = tm.mix(c01, c11, sx)
    return tm.mix(c0, c1, sy)


@ti.func
def rand_unit_vec():
    z = ti.random() * 2 - 1  # random z in [-1, 1]
    t = ti.random() * 2 * tm.pi  # random angle in [0, 2pi]
    r = tm.sqrt(1 - z * z)  # radius at z
    x = r * tm.cos(t)
    y = r * tm.sin(t)
    return tm.vec3(x, y, z)
