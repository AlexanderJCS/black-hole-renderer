import taichi as ti
import taichi.math as tm

import consts


@ti.func
def accretion_density(pos: ti.types.vector(3, dtype=ti.f32), height):
    # accretion_absorption if inside the cylinder (with a hole in the middle), otherwise 0
    # the cylinder's inner radius is R_MS, outer radius is R_S * 10, and height is 0.25
    
    density = 0.0
    r = tm.sqrt(pos.x ** 2 + pos.z ** 2)
    if consts.R_MS_SIM < r and abs(pos.y) < height:
        density = tm.pow(r, -0.75) * tm.pow(1.0 - tm.sqrt(consts.R_MS_SIM / r), 0.25)
        density *= consts.ACCRETION_ABSORPTION_COEFF
    
    return density


@ti.func
def disk_temperature(r, temp_scale=32000.0):
    r_in = consts.R_MS_SIM
    
    temp = 0.0
    if r > r_in:
        temp = tm.pow(r, -0.75) * tm.pow(1.0 - tm.sqrt(r_in / r), 0.25)
    
    return temp * temp_scale
