import taichi as ti
import taichi.math as tm

from src import consts


@ti.func
def black_hole_ode(u, v):
    du_dphi = v
    dv_dphi = 1.5 * consts.R_S_NORM * u ** 2 - u
    return du_dphi, dv_dphi


@ti.func
def coordinate_orbital_period(r: ti.f32, r_s: ti.f32) -> ti.f32:
    k = r / r_s
    # T = (2 * sqrt(2) * pi * r_s / c) * k^1.5
    return (2.828427 * tm.pi * r_s / consts.C_SIM) * tm.pow(k, 1.5)


@ti.func
def orbital_velocity(r):
    # Relativistic orbital velocity formula for a Schwarzschild black hole
    # v = sqrt(G * M / r) / sqrt(1 - 2 * G * M / (r * c^2))
    # But since r is in units of R_S = 2GM/c^2, we can simplify.
    # Let r = x * R_S, and since R_S = 2GM/c^2
    # Then we get v = c (sqrt(1 / 2(r - 1)))

    x = r / consts.R_S_NORM

    return consts.C_SIM * tm.sqrt(1 / (2 * (x - 1))) if x > 1 else 0.0  # no stable orbits inside R_S, so return 0


@ti.func
def orbital_velocity_direction(pos: ti.types.vector(3, dtype=ti.f32)):
    e_r = tm.normalize(pos)
    up = tm.vec3(0.0, 1.0, 0.0)
    e_t = tm.normalize(tm.cross(up, e_r))  # azimuthal (prograde) direction
    return e_t


@ti.func
def redshift_factor(coords_3d: tm.vec3, u_next: ti.types.f32, observer_dir: tm.vec3):
    velocity = orbital_velocity(1.0 / u_next)
    vel_dir = orbital_velocity_direction(coords_3d)
    beta = tm.clamp(velocity / consts.C_SIM, 0.0, 0.99999)
    doppler_cos_theta = vel_dir.dot(observer_dir)  # for doppler shift
    gamma = 1.0 / tm.sqrt(1.0 - beta ** 2)
    
    g_doppler = 1 / (gamma * (1.0 - beta * doppler_cos_theta))
    g_grav = tm.sqrt(1.0 - consts.R_S_NORM * u_next)  # gravitational redshift factor
    
    return g_doppler * g_grav
