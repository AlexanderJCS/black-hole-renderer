import numpy as np


# -- SI UNITS --
G_SI = 6.6743e-11
C_SI = 299792458.0
M_SI = 20 * 1.989e30  # 20 solar masses
GM_SI = G_SI * M_SI
R_S_SI = 2 * GM_SI / C_SI ** 2

R_S_NORM = 1.0

# -- SCALES --
LENGTH_SCALE = R_S_NORM / R_S_SI

# In the simulation, seconds are not the same as real seconds. Derivation to convert to real seconds:
# scale_v = scale_l / scale_t,
# where l is length and t is time.
# T_real = T_sim / scale_t = T_sim / sqrt(scale)
# Since we want one simulation second:
# scaled_second = 1.0 / sqrt(scale)
TIME_SCALE = np.sqrt(LENGTH_SCALE)

# -- SIMULATION UNITS --
GM_SIM = GM_SI * LENGTH_SCALE
C_SIM = C_SI * LENGTH_SCALE ** 0.5
R_MS_SIM = 3 * R_S_NORM  # https://en.wikipedia.org/wiki/Innermost_stable_circular_orbit

# -- RENDERING --
ACCRETION_ABSORPTION_COEFF = 1.0  # absorption coefficient
BRIGHTNESS_MULTIPLIER = 50.0

IMAGE_HEIGHT_PX = 720
RESOLUTION = (IMAGE_HEIGHT_PX * 16 // 9, IMAGE_HEIGHT_PX)