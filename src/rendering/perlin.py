import itertools

import numpy as np
import taichi as ti
import taichi.math as tm

from src import utils
from src import config

noise_img_size = config.get("render.accretion.noise.img_size")
noise_range = config.get("render.accretion.noise.range")

angular_scale = config.get("render.accretion.noise.angular_scale")
assert isinstance(angular_scale, int), "Angular scale must be an int to avoid seams"

angular_period = angular_scale

radial_scale = config.get("render.accretion.noise.radial_scale")

octave_scales = config.get("render.accretion.noise.octaves.scales")
octave_weights = config.get("render.accretion.noise.octaves.weights")
noise_scale = config.get("render.accretion.noise.octaves.noise_scale")

assert len(octave_scales) == len(octave_weights), "Octave scale and weights must have equal length"

noise_img_size_radial = noise_img_size // 4  # e.g. 512
noise_img_size_theta = noise_img_size // 2   # e.g. 1024
noise_img_size_y = 64

noise_image = ti.field(dtype=ti.f32, shape=(noise_img_size_radial, noise_img_size_theta, noise_img_size_y))

possible_vectors_cpu = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if any(v)], dtype=np.float32)
possible_vectors_cpu = possible_vectors_cpu / np.linalg.norm(possible_vectors_cpu, axis=1, keepdims=True)

possible_vectors_gpu = ti.Vector.field(3, dtype=ti.f32, shape=possible_vectors_cpu.shape[0])
possible_vectors_gpu.from_numpy(possible_vectors_cpu)

POSSIBLE_VECTORS_LEN = len(possible_vectors_cpu)


def show_noise_texture():
    import matplotlib.pyplot as plt
    plt.imshow(noise_image.to_numpy(), cmap="gray")
    plt.axis("off")
    plt.show()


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
    :return: The gradient vector for the grid point.
    """
    # First combine the coordinates into a single integer. For a 2D plane made of positive integers, we can use the Cantor pairing function:
    #  pi(x, y) = (x + y)(x + y + 1)/2 + y
    # Since x or y can be negative, we first need to map negative integers into nonnegative integers using a bijection:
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
def compute_perlin_noise(x: ti.f32, y: ti.f32, z: ti.f32, y_period: ti.i32) -> ti.f32:
    """
    Calculate the Perlin noise value at the point (x, y, z).
    :param x: The x-coordinate (radial)
    :param y: The y-coordinate (theta)
    :param z: The z-coordinate (world y)
    :param y_period: The period of the noise in the y-direction (theta).
    :return: Perlin noise value at (x, y, z)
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
    
    y0_wrapped = y0 % int(y_period)
    y1_wrapped = y1 % int(y_period)
    
    c000_grad = get_gradient_vector(x0, y0_wrapped, z0)
    c100_grad = get_gradient_vector(x1, y0_wrapped, z0)
    c010_grad = get_gradient_vector(x0, y1_wrapped, z0)
    c110_grad = get_gradient_vector(x1, y1_wrapped, z0)
    c001_grad = get_gradient_vector(x0, y0_wrapped, z1)
    c101_grad = get_gradient_vector(x1, y0_wrapped, z1)
    c011_grad = get_gradient_vector(x0, y1_wrapped, z1)
    c111_grad = get_gradient_vector(x1, y1_wrapped, z1)
    
    c000_dot = tm.dot(c000_grad, tm.vec3(dx0, dy0, dz0))
    c100_dot = tm.dot(c100_grad, tm.vec3(dx1, dy0, dz0))
    c010_dot = tm.dot(c010_grad, tm.vec3(dx0, dy1, dz0))
    c110_dot = tm.dot(c110_grad, tm.vec3(dx1, dy1, dz0))
    
    c001_dot = tm.dot(c001_grad, tm.vec3(dx0, dy0, dz1))
    c101_dot = tm.dot(c101_grad, tm.vec3(dx1, dy0, dz1))
    c011_dot = tm.dot(c011_grad, tm.vec3(dx0, dy1, dz1))
    c111_dot = tm.dot(c111_grad, tm.vec3(dx1, dy1, dz1))
    
    u = fade(dx0)
    v = fade(dy0)
    w = fade(dz0)
    
    lerp_00 = (1 - u) * c000_dot + u * c100_dot
    lerp_10 = (1 - u) * c010_dot + u * c110_dot
    lerp_01 = (1 - u) * c001_dot + u * c101_dot
    lerp_11 = (1 - u) * c011_dot + u * c111_dot
    
    lerp_0 = (1 - v) * lerp_00 + v * lerp_10
    lerp_1 = (1 - v) * lerp_01 + v * lerp_11
    
    return (1 - w) * lerp_0 + w * lerp_1


@ti.func
def sample_noise_texture(radius, theta, y_world):
    # x axis = radial, y axis = theta, z axis = y_world
    # Map theta from [0, 2pi] or noise_range[1] to y
    # Map y_world to z. Wait, what is the vertical noise range?
    # We will assume y_world maps to z linearly by some scale or noise_range[2].
    # But noise_range only has 2 elements? Let's check.
    # We can just use noise_range[0] for x, noise_range[1] for y.
    # z can use noise_range[0] or we can just use a fixed scale.
    # Let's see what init_noise_texture does.
    
    x = radius * noise_image.shape[0] / noise_range[0]
    y = theta * noise_image.shape[1] / noise_range[1]
    
    # Let's say z maps symmetrically. Assuming noise_range[0] implies a spatial scale,
    # we can just map z = (y_world / noise_range[0] + 0.5) * noise_image.shape[2]
    # Wait, the user said "x = radial, y = theta, z = y_world".
    # Since perlin noise goes from -range ... +range, let's map it smoothly.
    
    z = (y_world + noise_range[0] / 2.0) * noise_image.shape[2] / noise_range[0]
    
    # Wrap y (theta) -> index 1
    return utils.trilinear(x, y, z, noise_image, 0, 1, 0)


@ti.kernel
def init_noise_texture():
    for x, y, z in ti.ndrange(*noise_image.shape):
        radius = x / noise_image.shape[0] * noise_range[0]
        theta = y / noise_image.shape[1] * noise_range[1]
        y_world = z / noise_image.shape[2] * 1 - 0.5
        
        noise = 0.0
        weight_sum = 0.0
        for i in ti.static(range(len(octave_weights))):
            weight = octave_weights[i]
            weight_sum += weight
            scale = octave_scales[i]
            
            # y_period needs to match the scale. The theta scale is angular_scale * scale.
            # so the period should be angular_period * scale to wrap around theta.
            noise += weight * compute_perlin_noise(
                radius * radial_scale * scale,
                theta * angular_scale * scale,
                y_world * 100 * scale,
                angular_period * scale
            )

        noise /= weight_sum
        noise *= noise_scale
        
        noise = 0.5 * noise + 0.5
        
        noise_image[x, y, z] = noise
