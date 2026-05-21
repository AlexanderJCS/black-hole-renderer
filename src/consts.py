import numpy as np

from src import config


# -- SI UNITS --
G_SI = 6.6743e-11
C_SI = 299792458.0
M_SI = config.get("physics.black_hole.solar_masses") * 1.989e30  # solar masses. 6.5e9 solar masses = M87 mass
GM_SI = G_SI * M_SI
R_S_SI = 2 * GM_SI / C_SI ** 2

R_S_NORM = 1.0


# -- SCALES --
LENGTH_SCALE = R_S_NORM / R_S_SI
TIME_SCALE = np.sqrt(LENGTH_SCALE)
MASS_SCALE = G_SI * LENGTH_SCALE ** 2


# -- SIMULATION UNITS --
G_SIM = G_SI * (LENGTH_SCALE ** 3 / TIME_SCALE ** 2) / MASS_SCALE
M_SIM = M_SI * MASS_SCALE
GM_SIM = G_SIM * M_SIM
C_SIM = C_SI * LENGTH_SCALE ** 0.5

R_ISCO_SIM = 3 * R_S_NORM  # https://en.wikipedia.org/wiki/Innermost_stable_circular_orbit

# - EDDINGTON ACCRETION RATE -

M_P_SIM = 1.6726e-27 * MASS_SCALE # proton mass kg -> sim weight
SIGMA_T_SIM = 6.652e-29 * LENGTH_SCALE ** 2  # Thomson cross-section, m^2 -> sim length^2

# Eddington accretion rate
M_DOT_EDD_SI = (4 * np.pi * G_SI * M_SI * 1.6726e-27) / (6.652e-29 * C_SI)
M_DOT_EDD_SIM = M_DOT_EDD_SI * (MASS_SCALE / TIME_SCALE)  # kg/s -> sim_mass/sim_time

ACCRETION_RATE_SIM = config.get("physics.accretion.rate") * M_DOT_EDD_SIM  # use a small fraction otherwise my accretion disk is millions of degrees

# - STEFAN-BOLTZMANN CONSTANT -
SIGMA_SB_SI = 5.6704e-8  # W m⁻² K⁻⁴ = kg s⁻³ K⁻⁴
SIGMA_SB_SIM = SIGMA_SB_SI * MASS_SCALE / TIME_SCALE**3  # everything in sim units but Kelvin

# -- RENDERING --
ACCRETION_TAPER_START = config.get("physics.accretion.taper.start")
ACCRETION_TAPER_END = config.get("physics.accretion.taper.end")

ACCRETION_ABSORPTION_COEFF = config.get("physics.accretion.absorption")
BRIGHTNESS_MULTIPLIER = 2 ** config.get("render.camera.exposure_value")

CUBEMAP_RENDERING = config.get("render.camera.cubemap")

if config.get("save.formats.png") and CUBEMAP_RENDERING:
    print(f"WARNING: PNG format not supported with cubemap output. PNG will not be saved.")

IMAGE_HEIGHT_PX = config.get("render.quality.resolution.height")

# In cubemap rendering, the width/height should be the same
IMAGE_WIDTH_PX = config.get("render.quality.resolution.width") if not CUBEMAP_RENDERING else IMAGE_HEIGHT_PX
RESOLUTION = (IMAGE_WIDTH_PX, IMAGE_HEIGHT_PX)

SEAM_ANGLE_RAD = np.radians(config.get("render.quality.seam_angle_deg"))
