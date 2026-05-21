import numpy as np
import taichi as ti
import taichi.math as tm

from src import consts

camera_basis_u = ti.Vector.field(3, dtype=ti.f32, shape=())  # camera right
camera_basis_v = ti.Vector.field(3, dtype=ti.f32, shape=())  # camera up
camera_basis_w = ti.Vector.field(3, dtype=ti.f32, shape=())  # camera forward
camera_pos = ti.Vector.field(3, dtype=ti.f32, shape=())

camera_fov = ti.field(dtype=ti.f32, shape=())


def set_camera_quat(translation, rotation, fov) -> None:
    """
    Set the camera translation, rotation, and FOV, where the rotation is a quaternion.
    :param translation: The camera translation. (vec3)
    :param rotation: The camera rotation. (vec4 quaternion)
    :param fov: The camera vertical FOV, in radians. (scalar)
    """
    camera_pos[None] = translation
    camera_fov[None] = fov
    
    u, v, w = quaternion_to_basis(rotation)
    camera_basis_u[None] = u
    camera_basis_v[None] = v
    camera_basis_w[None] = w


def set_camera_basis(translation, camera_forward, camera_up, fov) -> None:
    """
    Set the camera translation, rotation, and FOV, where the rotation is defined by a forward and up vector.
    :param translation: The camera's translation. (vec3)
    :param camera_forward: The camera's forward vector. (vec3)
    :param camera_up: The camera's up vector. (vec3)
    :param fov: The camera vertical FOV, in radians. (scalar)
    """
    
    camera_pos[None] = translation
    camera_fov[None] = fov
    
    w = -camera_forward / np.linalg.norm(camera_forward)
    v = camera_up / np.linalg.norm(camera_up)
    
    u = np.cross(v, w)
    u /= np.linalg.norm(u)
    
    # re-orthagonalize
    v = np.cross(w, u)
    
    camera_basis_u[None] = u
    camera_basis_v[None] = v
    camera_basis_w[None] = w


def quaternion_to_basis(quat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # normalize
    quat = quat / np.linalg.norm(quat)
    
    u = np.array([
        1 - 2 * (quat[1] ** 2 + quat[2] ** 2),
        2 * (quat[0] * quat[1] + quat[2] * quat[3]),
        2 * (quat[0] * quat[2] - quat[1] * quat[3])
    ])
    
    v = np.array([
        2 * (quat[0] * quat[1] - quat[2] * quat[3]),
        1 - 2 * (quat[0] ** 2 + quat[2] ** 2),
        2 * (quat[1] * quat[2] + quat[0] * quat[3])
    ])
    
    w = np.array([
        2 * (quat[0] * quat[2] + quat[1] * quat[3]),
        2 * (quat[1] * quat[2] - quat[0] * quat[3]),
        1 - 2 * (quat[0] ** 2 + quat[1] ** 2)
    ])
    
    return u, v, w


@ti.func
def random_gaussian_vec2() -> tm.vec2:
    # Borrowed from chapter 1 of https://nvpro-samples.github.io/vk_mini_path_tracer/extras.html
    u1 = max(1e-38, ti.random())
    u2 = ti.random()
    r = tm.sqrt(-2.0 * tm.log(u1))
    theta = 2 * tm.pi * u2
    return r * tm.vec2(tm.cos(theta), tm.sin(theta))


@ti.func
def start_ray(x: int, y: int, antialiasing=1) -> tm.vec3:
    u = camera_basis_u[None]
    v = camera_basis_v[None]
    w = camera_basis_w[None]
    
    aspect = consts.RESOLUTION[0] / consts.RESOLUTION[1]
    half_height = ti.tan(camera_fov[None] / 2.0)
    half_width = half_height * aspect

    jitter = tm.vec2(0.0, 0.0)
    if antialiasing:
        jitter = random_gaussian_vec2() * 0.375

    pixel_u = (x + 0.5 + jitter.x) / consts.RESOLUTION[0]
    pixel_v = (y + 0.5 + jitter.y) / consts.RESOLUTION[1]

    horizontal = 2 * half_width * u
    vertical = 2 * half_height * v
    lower_left = camera_pos[None] - half_width * u - half_height * v - w

    return (lower_left + pixel_u * horizontal + pixel_v * vertical - camera_pos[None]).normalized()
