import taichi as ti
import taichi.math as tm

import numpy as np


color_csv = np.loadtxt("resources/blackbody_color.csv", delimiter=",", skiprows=1).astype(np.float32)

# The temperature as a function of row index is a linear function following the formula:
#   temp = 1000 + index * 100
color_srgb = color_csv[:, 1:4]  # sRGB
color_linear = np.where(color_srgb <= 0.04045, color_srgb / 12.92, ((color_srgb + 0.055) / 1.055) ** 2.4)

color_linear_gpu = ti.Vector.field(3, dtype=ti.f32, shape=color_linear.shape[0])
color_linear_gpu.from_numpy(color_linear)


@ti.func
def temp_to_color(temp) -> ti.types.vector(3, dtype=ti.f32):
    lookup_value = (temp - 1000.0) / 100.0  # The LUT starts at 1000K and has a step of 100K per index
    lookup_value = tm.clamp(lookup_value, 0.0, color_linear_gpu.shape[0] - 1.001)  # prevent out-of-bounds
    index = ti.cast(ti.floor(lookup_value), ti.i32)
    interpolant = lookup_value - index
    
    # ensure index+1 is in bounds. should be redundant due to the previous clamp, but just in case
    index = ti.min(index, color_linear_gpu.shape[0] - 2)
    
    lower_color = color_linear_gpu[index]
    upper_color = color_linear_gpu[index + 1]
    
    color = tm.mix(lower_color, upper_color, interpolant)
    
    return color


@ti.func
def temp_to_intensity(temp, t_ref=12000.0, t_vis=4000.0):
    norm = temp / t_ref
    
    # exponential suppression of cool temperatures
    vis_factor = 1.0 - tm.exp(-temp / t_vis)
    
    return tm.pow(norm, 4.0) * vis_factor
