import taichi as ti
import taichi.math as tm


@ti.func
def trilinear(x: ti.f32, y: ti.f32, z: ti.f32,
              field: ti.template(),
              x_wrap: ti.i32,
              y_wrap: ti.i32,
              z_wrap: ti.i32):

    w = field.shape[0]
    h = field.shape[1]
    d = field.shape[2]

    x0 = ti.cast(ti.floor(x), ti.i32)
    y0 = ti.cast(ti.floor(y), ti.i32)
    z0 = ti.cast(ti.floor(z), ti.i32)

    x1 = (x0 + 1) % w if x_wrap == 1 else ti.min(x0 + 1, w - 1)
    y1 = (y0 + 1) % h if y_wrap == 1 else ti.min(y0 + 1, h - 1)
    z1 = (z0 + 1) % d if z_wrap == 1 else ti.min(z0 + 1, d - 1)

    sx = x - x0
    sy = y - y0
    sz = z - z0

    # 8 corners
    c000 = field[x0, y0, z0]
    c100 = field[x1, y0, z0]
    c010 = field[x0, y1, z0]
    c110 = field[x1, y1, z0]

    c001 = field[x0, y0, z1]
    c101 = field[x1, y0, z1]
    c011 = field[x0, y1, z1]
    c111 = field[x1, y1, z1]

    # interpolate x
    x00 = tm.mix(c000, c100, sx)
    x10 = tm.mix(c010, c110, sx)
    x01 = tm.mix(c001, c101, sx)
    x11 = tm.mix(c011, c111, sx)

    # interpolate y
    y0v = tm.mix(x00, x10, sy)
    y1v = tm.mix(x01, x11, sy)

    # interpolate z
    return tm.mix(y0v, y1v, sz)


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
