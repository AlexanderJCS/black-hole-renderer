import itertools

import numpy as np
import taichi as ti
import taichi.math as tm

from src import utils
from src import config

noise_img_xz = config.get("render.accretion.noise.img_size")
noise_img_y = 256
noise_range = config.get("render.accretion.noise.range")

angular_scale = config.get("render.accretion.noise.angular_scale")
assert isinstance(angular_scale, int), "Angular scale must be an int to avoid seams"

angular_period = angular_scale

radial_scale = config.get("render.accretion.noise.radial_scale")

octave_scales = config.get("render.accretion.noise.octaves.scales")
octave_weights = config.get("render.accretion.noise.octaves.weights")
noise_scale = config.get("render.accretion.noise.octaves.noise_scale")

assert len(octave_scales) == len(octave_weights), "Octave scale and weights must have equal length"

noise_image = ti.field(dtype=ti.f32, shape=(noise_img_xz, noise_img_y, noise_img_xz))

possible_vectors_cpu = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if any(v)], dtype=np.float32)
possible_vectors_cpu = possible_vectors_cpu / np.linalg.norm(possible_vectors_cpu, axis=1, keepdims=True)

possible_vectors_gpu = ti.Vector.field(3, dtype=ti.f32, shape=possible_vectors_cpu.shape[0])
possible_vectors_gpu.from_numpy(possible_vectors_cpu)

POSSIBLE_VECTORS_LEN = len(possible_vectors_cpu)


def show_noise_texture():
    # import matplotlib.pyplot as plt
    # plt.imshow(noise_image.to_numpy(), cmap="gray")
    # plt.axis("off")
    # plt.show()
    pass


@ti.func
def pcg_hash(x: ti.types.uint32) -> ti.types.uint32:
    """
    The PCG hash, as recommended by Nathan Reed in "Hash Functions for GPU Rendering" (2021)
    https://www.reedbeta.com/blog/hash-functions-for-gpu-rendering/

    Used for Perlin noise generation.

    :param x: Unsigned integer input to the hash function
    :return: The hashed value.
    """
    
    state = x * ti.uint32(747796405) + ti.uint32(2891336453)
    word = ((state >> ((state >> ti.uint32(28)) + ti.uint32(4))) ^ state) * ti.uint32(277803737)
    return (word >> ti.uint32(22)) ^ word


@ti.func
def pair2(x, y):
    return (x + y) * (x + y + 1) // 2 + y

@ti.func
def pair3(x, y, z):
    return pair2(pair2(x, y), z)


@ti.func
def get_gradient_vector(x: int, y: int, z: int) -> ti.types.vector(3, ti.f32):
    """
    Get the gradient vector for the grid point at (x, y, z) using the PCG hash function.

    :param x: The x-coordinate of the grid point.
    :param y: The y-coordinate of the grid point.
    :param z: The z-coordinate of the grid point.
    :return: The gradient vector for the grid point.
    """
    # First combine the coordinates into a single integer.
    # Since coords can be negative, we first need to map negative integers into nonnegative integers using a bijection:
    # f(n) = 2n if n >= 0 else -2n - 1
    
    x_mapped = 2 * x if x >= 0 else -2 * x - 1
    y_mapped = 2 * y if y >= 0 else -2 * y - 1
    z_mapped = 2 * z if z >= 0 else -2 * z - 1
    
    paired = pair3(x_mapped, y_mapped, z_mapped)
    hashed = pcg_hash(ti.uint32(paired))
    
    idx = ti.cast(hashed % ti.uint32(POSSIBLE_VECTORS_LEN), ti.i32)
    return possible_vectors_gpu[idx]


@ti.func
def fade(t: ti.f32) -> ti.f32:
    """
    The fade function used for interpolation in Perlin noise.

    :param t: The input value to the fade function, typically in the range [0, 1].
    :return: The output of the fade function.
    """
    return 6.0 * t ** 5.0 - 15.0 * t ** 4.0 + 10.0 * t ** 3.0


@ti.func
def compute_perlin_noise(x: ti.f32, y: ti.f32, z: ti.f32, z_period: ti.i32) -> ti.f32:
    """
    3D Perlin noise at (x, y, z) with tiling in z-direction.
    """

    x0 = int(tm.floor(x))
    x1 = x0 + 1
    y0 = int(tm.floor(y))
    y1 = y0 + 1
    z0 = int(tm.floor(z))
    z1 = z0 + 1

    dx0 = x - x0
    dx1 = x - x1
    dy0 = y - y0
    dy1 = y - y1
    dz0 = z - z0
    dz1 = z - z1

    z0_wrapped = z0 % int(z_period)
    z1_wrapped = z1 % int(z_period)

    # corner gradients (8 corners of cube)
    g000 = get_gradient_vector(x0, y0, z0_wrapped)
    g100 = get_gradient_vector(x1, y0, z0_wrapped)
    g010 = get_gradient_vector(x0, y1, z0_wrapped)
    g110 = get_gradient_vector(x1, y1, z0_wrapped)

    g001 = get_gradient_vector(x0, y0, z1_wrapped)
    g101 = get_gradient_vector(x1, y0, z1_wrapped)
    g011 = get_gradient_vector(x0, y1, z1_wrapped)
    g111 = get_gradient_vector(x1, y1, z1_wrapped)

    # dot products
    d000 = tm.dot(g000, tm.vec3(dx0, dy0, dz0))
    d100 = tm.dot(g100, tm.vec3(dx1, dy0, dz0))
    d010 = tm.dot(g010, tm.vec3(dx0, dy1, dz0))
    d110 = tm.dot(g110, tm.vec3(dx1, dy1, dz0))

    d001 = tm.dot(g001, tm.vec3(dx0, dy0, dz1))
    d101 = tm.dot(g101, tm.vec3(dx1, dy0, dz1))
    d011 = tm.dot(g011, tm.vec3(dx0, dy1, dz1))
    d111 = tm.dot(g111, tm.vec3(dx1, dy1, dz1))

    u = fade(x - x0)
    v = fade(y - y0)
    w = fade(z - z0)

    # interpolate along x
    x00 = (1 - u) * d000 + u * d100
    x10 = (1 - u) * d010 + u * d110
    x01 = (1 - u) * d001 + u * d101
    x11 = (1 - u) * d011 + u * d111

    # interpolate along y
    y0v = (1 - v) * x00 + v * x10
    y1v = (1 - v) * x01 + v * x11

    # interpolate along z
    return (1 - w) * y0v + w * y1v


@ti.func
def sample_noise_texture(radius, y, theta):
    # convert radius, theta into x, y, z
    # theta = z / noise_image.shape[0] * PERLIN_NOISE_RANGE[1]
    # therefore theta * noise_image.shape[0] / PERLIN_NOISE_RANGE[1] = z
    x = radius * noise_image.shape[2] / noise_range[0]
    y = (y + 0.5) * noise_image.shape[1] / 1  # y noise range is from [-0.5, 0.5] (mapped to (0, 1)
    z = theta * noise_image.shape[0] / noise_range[1]
    
    return utils.trilinear(x, y, z, noise_image, 1, 1, 0)


@ti.kernel
def init_noise_texture():
    for x, y, z in ti.ndrange(*noise_image.shape):
        theta = z / noise_image.shape[2] * noise_range[1]
        world_y = y / noise_image.shape[1] - 0.5  # [-0.5, 0.5]
        radius = x / noise_image.shape[0] * noise_range[0]

        noise = 0.0
        weight_sum = 0.0
        for i in ti.static(range(len(octave_weights))):
            weight = octave_weights[i]
            weight_sum += weight
            scale = octave_scales[i]
            
            noise += weight * compute_perlin_noise(
                radius * radial_scale * scale,
                world_y * 1.0 * scale,
                theta * angular_scale * scale,
                angular_period * scale
            )

        noise /= weight_sum
        noise *= noise_scale
        
        noise = 0.5 * noise + 0.5
        
        noise_image[x, y, z] = noise
