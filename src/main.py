import datetime
from pathlib import Path

import numpy as np

import taichi as ti
import taichi.math as tm

from PIL import Image
from pygltflib import GLTF2
from tqdm import tqdm

from src.gltf.camera_anim import CameraAnimation
from src import config

# ISSUE: If you use the Metal backend, sometimes the program will freeze the system after running for a while (few mins)
#  Additionally, CUDA may crash and say there was an illegal memory access while creating the staging image in
#  canvas.set_image().
#  It's best to use the Vulkan backend.
ti.init(arch=ti.vulkan)

import consts
from src.rendering import sky, camera_gpu, perlin
from src.physics import blackbody, relativity, accretion

linear_image = ti.Vector.field(3, dtype=ti.f32, shape=consts.RESOLUTION)
srgb_image = ti.Vector.field(3, dtype=ti.f32, shape=consts.RESOLUTION)

flow_period = config.get("render.accretion.flow_period")

flow_period_gpu = ti.field(ti.f32, shape=())
flow_period_gpu[None] = flow_period


@ti.func
def integrate_rk4(u, v, dphi):
    k1_u, k1_v = relativity.black_hole_ode(u, v)
    k2_u, k2_v = relativity.black_hole_ode(u + 0.5 * dphi * k1_u, v + 0.5 * dphi * k1_v)
    k3_u, k3_v = relativity.black_hole_ode(u + 0.5 * dphi * k2_u, v + 0.5 * dphi * k2_v)
    k4_u, k4_v = relativity.black_hole_ode(u + dphi * k3_u, v + dphi * k3_v)
    
    u_next = u + (dphi / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
    v_next = v + (dphi / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    
    return u_next, v_next


SimulationResult = ti.types.struct(
    u=ti.f32,
    v=ti.f32,
    phi=ti.f32,
    light=ti.types.vector(3, dtype=ti.f32),
    final_transmittance=ti.f32,
    hit_photon_sphere=ti.i32,
    e_r=ti.types.vector(3, dtype=ti.f32),
    e_t=ti.types.vector(3, dtype=ti.f32)
)


@ti.func
def rand_unit_vec():
    z = ti.random() * 2 - 1  # random z in [-1, 1]
    t = ti.random() * 2 * tm.pi  # random angle in [0, 2pi]
    r = tm.sqrt(1 - z * z)  # radius at z
    x = r * tm.cos(t)
    y = r * tm.sin(t)
    return tm.vec3(x, y, z)


@ti.func
def accretion_noise_at(theta_radians, t, r):
    period_at_radius = relativity.coordinate_orbital_period(r, consts.R_S_NORM) / consts.TIME_SCALE
    rotation_radians = (t / period_at_radius) * 2 * tm.pi
    
    theta_moving = theta_radians + rotation_radians
    theta_norm = (theta_moving / (2 * tm.pi)) % 1.0  # normalize to [0, 1) for tiling the noise
    
    return perlin.sample_noise_texture(r, theta_norm)


@ti.func
def simulate_photon(u_0, v_0, max_dphi, ds_target, range_limit, max_steps, e_r, e_t, t) -> SimulationResult:
    u, v = u_0, v_0
    phi = 0.0
    inv_photon_sphere = 1.0 / (1.5 * consts.R_S_NORM)
    inv_range_limit = 1.0 / (range_limit * consts.R_S_NORM)
    hit_photon_sphere = 0
    transmittance = 1.0
    light = tm.vec3(0.0, 0.0, 0.0)

    # initial position
    prev_coords_3d = (1.0 / u) * (e_r * tm.cos(phi) + e_t * tm.sin(phi))

    for i in range(max_steps):
        # choose angle step so arc length ~ ds_target: dphi = ds_target / r = ds_target * u
        dphi_local = ds_target * u
        
        # clamp for stability
        dphi_local = tm.clamp(dphi_local, 1e-5, max_dphi)

        # integrate by adaptive angle
        u_next, v_next = integrate_rk4(u, v, dphi_local)

        phi_next = phi + dphi_local
        coords_3d = (1.0 / u_next) * (e_r * tm.cos(phi_next) + e_t * tm.sin(phi_next))

        delta_3d = coords_3d - prev_coords_3d
        ds = tm.length(delta_3d)

        # sample density with smoothed edges (see next fix)
        height = 0.25
        sigma_a = accretion.accretion_density(coords_3d, height)
        if sigma_a > 0.0:
            r = tm.length(coords_3d.xz)
            theta_radians = tm.atan2(coords_3d.z, coords_3d.x) + tm.pi  # [0, 2pi)
            
            flow_period_val = flow_period_gpu[None]
            
            noise_phase_1 = accretion_noise_at(theta_radians, t % flow_period_val, r)
            noise_phase_2 = accretion_noise_at(theta_radians, (t + flow_period_val / 2) % flow_period_val, r)
            phase_blend = 0.5 * (1 + tm.cos((t % flow_period_val) / flow_period_val * 2 * tm.pi))  # [0, 1]
            
            sigma_a *= tm.mix(noise_phase_1, noise_phase_2, phase_blend)  # modulate density with noise
            
            sigma_s = sigma_a  # assume that scattering coefficient is the same as absorption for simplicity
            sigma_t = sigma_a + sigma_s
            
            # Redshift / doppler shift calculation
            velocity = relativity.orbital_velocity(1.0 / u_next)
            vel_dir = relativity.orbital_velocity_direction(coords_3d)
            beta = tm.clamp(velocity / consts.C_SIM, 0.0, 0.99999)
            observer_dir = tm.normalize(-delta_3d)  # due to curved spacetime this is *not* camera_pos - coords_3d
            doppler_cos_theta = vel_dir.dot(observer_dir)  # for doppler shift
            gamma = 1.0 / tm.sqrt(1.0 - beta ** 2)
            g_doppler = 1 / (gamma * (1.0 - beta * doppler_cos_theta))
            g_grav = tm.sqrt(1.0 - consts.R_S_NORM * u_next)  # gravitational redshift factor
            g = g_doppler * g_grav
            
            # Temperature calculation
            radius_2d = tm.sqrt(coords_3d.x ** 2 + coords_3d.z ** 2)
            temp_emitted = accretion.disk_temperature(radius_2d)
            temp_observed = temp_emitted * g  # Include redshift in temperature for color and brightness calculation
            
            # Color and brightness calculation
            rgb = blackbody.temp_to_color(temp_observed)
            brightness = blackbody.temp_to_intensity(temp_observed)
            
            # Apply a vertical falloff to simulate the disk's finite thickness using a Gaussian function
            sigma = height / 3.0
            y_falloff = tm.exp(-0.5 * (abs(coords_3d.y) / sigma) ** 2)
            
            s = -tm.log(1.0 - ti.random()) / sigma_t
            
            if s >= ds:
                # no interaction inside this step
                light += transmittance * ds * rgb * brightness * y_falloff
                transmittance *= tm.exp(-sigma_t * ds)
            else:
                # interaction occurs at distance s along the step
                frac = s / ds
                interact_pos = prev_coords_3d + delta_3d * frac
                light += transmittance * s * rgb * brightness * y_falloff
                transmittance *= tm.exp(-sigma_t * s)
                
                # decide absorption vs scattering
                # decide absorption vs scattering
                if ti.random() < sigma_a / sigma_t:
                    # scattering event
                    new_dir = rand_unit_vec()
                    
                    # Scattering probability
                    scattering_cos_theta = tm.dot(new_dir, observer_dir)
                    thomson_weight = 0.75 * (1 + scattering_cos_theta ** 2)  # Thomson scattering phase function
                    transmittance *= thomson_weight
                    
                    # 1. Recalculate the orbital plane basis vectors
                    r_norm = tm.length(interact_pos)
                    normal = tm.cross(interact_pos, new_dir).normalized()
                    e_r = interact_pos / r_norm
                    e_t = tm.cross(normal, e_r).normalized()
                    
                    # 2. Update integration parameters for the new trajectory
                    u_next = 1.0 / r_norm
                    phi_next = 0.0
                    
                    # Add a tiny epsilon to avoid division by zero if direction is purely radial
                    dir_dot_et = tm.dot(new_dir, e_t)
                    if abs(dir_dot_et) < 1e-7:
                        dir_dot_et = 1e-7 if dir_dot_et >= 0 else -1e-7
                    
                    v_next = -tm.dot(new_dir, e_r) / (r_norm * dir_dot_et)
                    
                    # 3. Override coords_3d so that prev_coords_3d becomes interact_pos at the end of the loop
                    coords_3d = interact_pos
                
                else:
                    # absorption event, photon terminates
                    transmittance = 0.0
                
        prev_coords_3d = coords_3d
        u, v, phi = u_next, v_next, phi_next

        if transmittance < 1e-3:
            break
        if u > inv_photon_sphere:
            hit_photon_sphere = 1
            break

        moving_away = tm.dot(delta_3d, coords_3d) > 0.0
        if u < inv_range_limit and moving_away:
            break

    return SimulationResult(u, v, phi, light, transmittance, hit_photon_sphere, e_r, e_t)


@ti.func
def tonemap_aces(color):
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    return tm.clamp((color * (a * color + b)) / (color * (c * color + d) + e), 0.0, 1.0)


@ti.kernel
def render(frame_idx: ti.i32, t: ti.f32):
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        ray_origin = camera_gpu.camera_pos[None]
        ray_dir = camera_gpu.start_ray(x, y)
        
        normal = tm.normalize(tm.cross(ray_origin, ray_dir))
        
        e_r = tm.normalize(ray_origin)
        e_t = tm.normalize(tm.cross(normal, e_r))
        
        u_0 = 1.0 / tm.length(ray_origin)
        v_0 = -tm.dot(ray_dir, e_r) / (tm.length(ray_origin) * tm.dot(ray_dir, e_t))
        
        result = simulate_photon(u_0, v_0, 0.01, 0.05, 65, 10000, e_r, e_t, t)
        
        u_final = result.u
        v_final = result.v
        phi_final = result.phi
        
        cos_phi_final = tm.cos(phi_final)
        sin_phi_final = tm.sin(phi_final)
        
        # final_pos_3d = (1.0 / u_final) * (result.e_r * cos_phi_final + result.e_t * sin_phi_final)
        
        v_term = (-v_final / u_final ** 2) * (result.e_r * cos_phi_final + result.e_t * sin_phi_final)
        u_term = (1.0 / u_final) * (-result.e_r * sin_phi_final + result.e_t * cos_phi_final)
        final_dir_3d = tm.normalize(v_term + u_term)
        
        skybox_color = sky.sky_color(final_dir_3d) if result.hit_photon_sphere == 0 else tm.vec3(0.0, 0.0, 0.0)
        
        final_color = result.light * consts.BRIGHTNESS_MULTIPLIER + skybox_color * result.final_transmittance

        if not (tm.isnan(final_color.x) or tm.isnan(final_color.y) or tm.isnan(final_color.z)):
            if frame_idx == 0:
                linear_image[x, y] = final_color
            else:
                prev_color = linear_image[x, y]
                new_color = (prev_color * frame_idx + final_color) / (frame_idx + 1)
                linear_image[x, y] = new_color


@ti.kernel
def tonemap():
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        color = linear_image[x, y]
        srgb_image[x, y] = tonemap_aces(color)


def main():
    camera_data = GLTF2().load_binary(config.get("render.camera.gltf_path"))
    anim = CameraAnimation(camera_data)

    window = ti.ui.Window("Black Hole Ray Tracing", consts.RESOLUTION)
    canvas = window.get_canvas()

    output_dir = Path("output")
    output_dir = output_dir / f"render_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    output_dir.mkdir(exist_ok=True)

    perlin.init_noise_texture()
    
    if config.get("debug.show_noise_texture"):
        import matplotlib.pyplot as plt
        plt.imshow(perlin.noise_image.to_numpy(), cmap="gray")
        plt.axis("off")
        plt.show()
    
    t0 = anim.t_initial
    tf = anim.t_final
    fps = config.get("render.quality.fps")
    shutter_angle = config.get("render.camera.shutter_angle_deg")
    accretion_time_scale = config.get("render.accretion.time_scale")
    
    shutter_open_time = shutter_angle / 360 / fps
    
    for t in tqdm(np.arange(t0, tf, 1 / fps)):
        for frame_idx in range(config.get("render.quality.samples")):  # samples per frame
            sample_time = t + shutter_open_time * np.random.random()
            accretion_time = sample_time * accretion_time_scale
            
            translation, rotation, scale = anim.camera_at_time(sample_time)
            camera_gpu.set_camera(translation, rotation, anim.camera_fov)
            
            render(frame_idx, accretion_time)
            tonemap()

            canvas.set_image(srgb_image)
            window.show()
            
            if not window.running:
                break

        if not window.running:
            break

        image_cpu = np.rot90(srgb_image.to_numpy(), k=1)

        # save image
        img = Image.fromarray((image_cpu * 255).astype(np.uint8))
        img.save(output_dir / f"frame_{t:05f}.png")


if __name__ == "__main__":
    main()
