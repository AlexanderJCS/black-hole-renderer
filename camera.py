import taichi as ti
import taichi.math as tm

import consts


camera_pos = ti.Vector.field(3, dtype=ti.f32, shape=())  # mutable scalar vec3
look_at = ti.Vector.field(3, dtype=ti.f32, shape=())
fov = ti.field(dtype=ti.f32, shape=())


@ti.kernel
def init_camera():
    # Camera positions
    
    # Space Telescope
    camera_pos[None] = tm.vec3(80.0, 12.5, 0.0)
    look_at[None] = tm.vec3(0.0, 0.0, 0.0)
    fov[None] = tm.radians(17.5)
    
    # Space telescope, top-down
    # camera_pos[None] = tm.vec3(0.0, 80, 0.0)
    # look_at[None] = tm.vec3(0.0, 0.0, 0.0)
    # fov[None] = tm.radians(25.0)
    
    # Perfectly from side, up-close, wide angle
    # camera_pos[None] = tm.vec3(30.0, 0.0, 0.0)
    # look_at[None] = tm.vec3(0.0, 0.0, 0.0)
    # fov[None] = tm.radians(90.0)
    
    # Up close
    # camera_pos[None] = tm.vec3(5.0, 0.75, 0.0)
    # look_at[None] = camera_pos[None] + tm.vec3(-0.5, -0.3, 1)
    # fov[None] = tm.radians(45.0)


@ti.func
def get_camera_basis():
    w = (camera_pos[None] - look_at[None]).normalized()
    up = tm.vec3(0.0, 1.0, 0.0)
    if abs(w.dot(up)) > 0.999:
        up = tm.vec3(0.0, 0.0, 1.0)
    u = up.cross(w).normalized()
    v = w.cross(u)
    return u, v, w


@ti.func
def random_gaussian() -> tm.vec2:
    # Borrowed from chapter 1 of https://nvpro-samples.github.io/vk_mini_path_tracer/extras.html
    u1 = max(1e-38, ti.random())
    u2 = ti.random()
    r = tm.sqrt(-2.0 * tm.log(u1))
    theta = 2 * tm.pi * u2
    return r * tm.vec2(tm.cos(theta), tm.sin(theta))


@ti.func
def start_ray(x: int, y: int) -> tm.vec3:
    u, v, w = get_camera_basis()
    aspect = consts.RESOLUTION[0] / consts.RESOLUTION[1]
    half_height = ti.tan(fov[None] / 2.0)
    half_width = half_height * aspect

    jitter = random_gaussian() * 0.375

    pixel_u = (x + 0.5 + jitter.x) / consts.RESOLUTION[0]
    pixel_v = (y + 0.5 + jitter.y) / consts.RESOLUTION[1]

    horizontal = 2 * half_width * u
    vertical = 2 * half_height * v
    lower_left = camera_pos[None] - half_width * u - half_height * v - w

    return (lower_left + pixel_u * horizontal + pixel_v * vertical - camera_pos[None]).normalized()
