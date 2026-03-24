import taichi as ti
import taichi.math as tm

from src import consts


@ti.func
def accretion_density(pos: ti.types.vector(3, dtype=ti.f32), height):
    # accretion_absorption if inside the cylinder (with a hole in the middle), otherwise 0
    # the cylinder's inner radius is R_MS, outer radius is R_S * 10, and height is 0.25
    
    density = 0.0
    r = tm.sqrt(pos.x ** 2 + pos.z ** 2)
    if consts.R_ISCO_SIM < r and abs(pos.y) < height:
        density = tm.pow(r, -0.75) * tm.pow(1.0 - tm.sqrt(consts.R_ISCO_SIM / r), 0.25)
        density *= 1 - tm.smoothstep(
            consts.ACCRETION_TAPER_START,
            consts.ACCRETION_TAPER_END,
            r
        )
        
        density *= consts.ACCRETION_ABSORPTION_COEFF
    
    return density


@ti.func
def disk_temperature(r):
    # Using the Shakura-Sunyaev disk model:
    # T(r) = ((3GMṀ) / (8πσr^3) * (1 - sqrt(r_in / r)))^(1/4)
    #
    #  where:
    #  T(r)   = disk temperature at radius r
    #  G      = gravitational constant
    #  M      = mass of the central object
    #  Ṁ      = mass accretion rate
    #  σ      = Stefan–Boltzmann constant
    #  r      = radius in the disk
    #  r_in   = inner edge of the disk (ICSO)
    # Dimensionality analysis:
    
    r_in = consts.R_ISCO_SIM
    
    temp = 0.0
    if r > r_in:
        # Compute the first term: (3GMṀ) / (8πσr^3)
        term_1 = ((3 * consts.G_SIM * consts.M_SIM * consts.ACCRETION_RATE_SIM) / (8 * tm.pi * consts.SIGMA_SB_SIM * r ** 3))
        
        # Compute the second term: (1 - sqrt(r_in / r))
        term_2 = 1 - tm.sqrt(r_in / r)
        
        # Combine
        temp = (term_1 * term_2) ** (1/4)
    
    return temp
