import datetime
from pathlib import Path

import numpy as np

import taichi as ti
import taichi.math as tm

from pygltflib import GLTF2
from tqdm import tqdm

from src.gltf.camera_anim import CameraAnimation
from src import config, utils
from src.post import tonemap, save

# ISSUE: If you use the Metal backend, sometimes the program will freeze the system after running for a while (few mins)
#  Additionally, CUDA may crash and say there was an illegal memory access while creating the staging image in
#  canvas.set_image().
#  It's best to use the Vulkan backend.
ti.init(arch=ti.vulkan)

from src import consts
from src.rendering import camera_gpu, perlin
from src.physics import blackbody, relativity, accretion

linear_image = ti.Vector.field(4, dtype=ti.f32, shape=consts.RESOLUTION)
spheremap_uv_img = ti.Vector.field(2, dtype=ti.f32, shape=consts.RESOLUTION)
srgb_image = ti.Vector.field(4, dtype=ti.f32, shape=consts.RESOLUTION)

flow_period = config.get("render.accretion.flow_period")

# Integration params
integration_max_dphi = config.get("render.quality.integration.max_dphi")
integration_ds_target = config.get("render.quality.integration.ds_target")
integration_curvature_step_scale = config.get("render.quality.integration.curvature_step_scale")
integration_range_limit = config.get("render.quality.integration.range_limit")
integration_max_steps = config.get("render.quality.integration.max_steps")

flow_period_gpu = ti.field(ti.f32, shape=())
flow_period_gpu[None] = flow_period

SimulationResult = ti.types.struct(
    u=ti.f32,
    v=ti.f32,
    phi=ti.f32,
    light=ti.types.vector(3, dtype=ti.f32),
    final_transmittance=ti.f32,
    exit_reason=ti.i32,
    scattered=ti.i32,
    e_r=ti.types.vector(3, dtype=ti.f32),
    e_t=ti.types.vector(3, dtype=ti.f32)
)


@ti.func
def integrate_rk4(u, v, dphi):
    k1_u, k1_v = relativity.black_hole_ode(u, v)
    k2_u, k2_v = relativity.black_hole_ode(u + 0.5 * dphi * k1_u, v + 0.5 * dphi * k1_v)
    k3_u, k3_v = relativity.black_hole_ode(u + 0.5 * dphi * k2_u, v + 0.5 * dphi * k2_v)
    k4_u, k4_v = relativity.black_hole_ode(u + dphi * k3_u, v + dphi * k3_v)
    
    u_next = u + (dphi / 6.0) * (k1_u + 2.0 * k2_u + 2.0 * k3_u + k4_u)
    v_next = v + (dphi / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    
    return u_next, v_next


@ti.func
def accretion_noise_at(theta_radians, t, r, y_world):
    period_at_radius = relativity.coordinate_orbital_period(r, consts.R_S_NORM) / consts.TIME_SCALE
    rotation_radians = (t / period_at_radius) * 2 * tm.pi
    
    theta_moving = theta_radians + rotation_radians
    theta_norm = (theta_moving / (2 * tm.pi)) % 1.0  # normalize to [0, 1) for tiling the noise
    
    return perlin.sample_noise_texture(r, theta_norm, y_world)


@ti.func
def sample_medium(coords_3d, u_next, observer_dir, t):
    height = 0.25

    r = tm.length(coords_3d.xz)
    taper = accretion.accretion_taper(r)
    sigma_a = accretion.accretion_density(coords_3d, r, height, taper)
    
    sigma_s = 0.0
    sigma_t = 0.0
    rgb = tm.vec3(0.0)
    emission = 0.0
    
    if sigma_a > 0.0:
        # Falloff to remove harsh edges at the y-boundary and the ISCO
        sigma = height / 3.0

        # Remove harsh boundary at ISCO by adding a taper between [R_ISCO, R_ISCO + 1].
        #  This has the side effect of making the ISCO look larger than it actually is, but I think it's a fair tradeoff
        #  especially since the accretion disk is prioritizing artistic effects over physical accuracy anyway.
        isco_multiplier = tm.smoothstep(consts.R_ISCO_SIM, consts.R_ISCO_SIM + 1.0, r)
        isco_multiplier = max(isco_multiplier, 1e-6)  # avoid divide by 0

        # Taper off y-value at the accretion taper
        taper_multiplier = taper

        # Gaussian falloff as you get farther away from y=0
        y_falloff = tm.exp(-0.5 * (abs(coords_3d.y) / (sigma * isco_multiplier * taper_multiplier)) ** 2)

        sigma_a *= y_falloff

        theta = tm.atan2(coords_3d.z, coords_3d.x) + tm.pi
        
        flow_period_val = flow_period_gpu[None]
        
        n1 = accretion_noise_at(theta, t % flow_period_val, r, coords_3d.y)
        n2 = accretion_noise_at(theta, (t + flow_period_val / 2) % flow_period_val, r, coords_3d.y)
        blend = 0.5 * (1 + tm.cos((t % flow_period_val) / flow_period_val * 2 * tm.pi))

        noise = tm.mix(n1, n2, blend)
        # Noise can still sometimes be negative or zero, which causes artifacts. I'm putting it through a softplus
        #  function to smoothly clamp it.

        if noise < 5:  # If noise > 5, then y=x is sufficiently close to y=log(1.5 + exp(x)) and we can skip this
            noise = tm.log(1.5 + tm.exp(noise))

        sigma_a *= noise
        
        sigma_s = sigma_a
        sigma_t = sigma_a + sigma_s
        
        g = relativity.redshift_factor(coords_3d, u_next, observer_dir)
        
        radius_2d = tm.sqrt(coords_3d.x ** 2 + coords_3d.z ** 2)
        temp = accretion.disk_temperature(radius_2d) * g
        
        rgb = blackbody.temp_to_color(temp)
        brightness = blackbody.temp_to_intensity(temp)
        
        emission = brightness * y_falloff
    
    return sigma_a, sigma_s, sigma_t, rgb, emission


@ti.func
def handle_interaction(interact_pos, sigma_s, sigma_t, e_r, e_t):
    e_r_new = e_r
    e_t_new = e_t
    u_new = 0.0
    v_new = 0.0
    scatter = False
    
    # decide event
    if ti.random() < sigma_s / sigma_t:
        scatter = True
        new_dir = utils.rand_unit_vec()
        
        r_norm = tm.length(interact_pos)
        normal = tm.cross(interact_pos, new_dir).normalized()
        
        e_r_new = interact_pos / r_norm
        e_t_new = tm.cross(normal, e_r_new).normalized()
        
        dir_dot_et = tm.dot(new_dir, e_t_new)
        if abs(dir_dot_et) < 1e-7:
            dir_dot_et = 1e-7 if dir_dot_et >= 0 else -1e-7
        
        u_new = 1.0 / r_norm
        v_new = -tm.dot(new_dir, e_r_new) / (r_norm * dir_dot_et)
        
    return scatter, e_r_new, e_t_new, u_new, v_new


@ti.func
def simulate_photon(u_0, v_0, max_dphi, ds_target, curvature_step_scale, range_limit, max_steps, e_r, e_t, t, accretion_disk=1) -> SimulationResult:
    u, v = u_0, v_0
    phi = 0.0
    inv_photon_sphere = 1.0 / (1.5 * consts.R_S_NORM)
    inv_range_limit = 1.0 / (range_limit * consts.R_S_NORM)
    exit_reason = 0  # 0 = max iterations, 1 = hit photon sphere, 2 = escaped range limit, 3 = transmittance too low
    transmittance = 1.0
    scattered = 0
    light = tm.vec3(0.0, 0.0, 0.0)

    # initial position
    prev_coords_3d = (1.0 / u) * (e_r * tm.cos(phi) + e_t * tm.sin(phi))

    for i in range(max_steps):
        # choose angle step so arc length ~ ds_target: dphi = ds_target / r = ds_target * u
        dphi_local = ds_target * u
        
        # I tried using both dv_dphi and v as indicators of what provides a better-looking result, and I found that
        #  using v only provides fewer artifacts for the same FPS. So that's what I'm using.
        #  I can extend this in the future to only add this when my coords are near y=0, since otherwise the simulation
        #  doesn't need this extra accuracy bump. More tuning is needed.
        # _, dv_phi = relativity.black_hole_ode(u, v)
        dphi_local /= 1.0 + curvature_step_scale * abs(v)
        
        # clamp for stability
        dphi_local = tm.clamp(dphi_local, 1e-5, max_dphi)

        # integrate by adaptive angle
        u_next, v_next = integrate_rk4(u, v, dphi_local)

        phi_next = phi + dphi_local
        coords_3d = (1.0 / u_next) * (e_r * tm.cos(phi_next) + e_t * tm.sin(phi_next))

        delta_3d = coords_3d - prev_coords_3d
        ds = tm.length(delta_3d)
        observer_dir = tm.normalize(-delta_3d)  # due to curved spacetime this is *not* camera_pos - coords_3d

        # Set sigma_t to 1.0 to prevent false divide by 0 warnings
        sigma_a, sigma_s, sigma_t, rgb, emission = 0.0, 0.0, 1.0, tm.vec3(0.0), tm.vec3(0.0)
        
        if accretion_disk:
            sigma_a, sigma_s, sigma_t, rgb, emission = sample_medium(coords_3d, u_next, observer_dir, t)
        
        if sigma_t > 1e-8 and accretion_disk:
            s = -tm.log(1.0 - ti.random()) / sigma_t
            
            if s >= ds:
                # no interaction inside this step
                # analytic ∫ T * emission dx over ds (avoids small-step approximation)
                w = (1.0 - tm.exp(-sigma_t * ds)) / sigma_t
                light += transmittance * w * rgb * emission
                transmittance *= tm.exp(-sigma_t * ds)
            else:
                # interaction occurs at distance s along the step
                # analytic ∫ T * emission dx over ds (avoids small-step approximation)
                frac = s / ds
                interact_pos = prev_coords_3d + delta_3d * frac
                
                w = (1.0 - tm.exp(-sigma_t * s)) / sigma_t
                light += transmittance * w * rgb * emission
                transmittance *= tm.exp(-sigma_t * s)
                
                scattered, e_r, e_t, u_next, v_next = handle_interaction(interact_pos, sigma_s, sigma_t, e_r, e_t)
                
                if not scattered:  # absorbed
                    transmittance = 0.0
                else:  # scattered
                    scattered = 1
                    phi_next = 0.0
                    coords_3d = interact_pos
                
        prev_coords_3d, prev_v, prev_phi = coords_3d, v, phi
        u, v, phi = u_next, v_next, phi_next

        if transmittance < 1e-3:
            exit_reason = 3
            break
        if u > inv_photon_sphere:
            exit_reason = 1
            transmittance = 0.0  # transparency doesn't matter after hitting photon sphere since light doesn't escape
            break

        moving_away = tm.dot(delta_3d, coords_3d) > 0.0
        if u < inv_range_limit and moving_away:
            exit_reason = 2
            break

    return SimulationResult(u, v, phi, light, transmittance, exit_reason, scattered, e_r, e_t)


@ti.func
def accumulate(img, x, y, sample_idx, value):
    if sample_idx == 0:
        img[x, y] = value
    else:
        prev_val = img[x, y]
        new_val = (prev_val * sample_idx + value) / (sample_idx + 1)
        img[x, y] = new_val


@ti.func
def result_ray_dir(result: SimulationResult) -> tm.vec3:
    u_final = result.u
    v_final = result.v
    phi_final = result.phi
    
    # final_pos_3d = (1.0 / u_final) * (result.e_r * cos_phi_final + result.e_t * sin_phi_final)
    
    cos_phi_final = tm.cos(phi_final)
    sin_phi_final = tm.sin(phi_final)
    
    v_term = (-v_final / u_final ** 2) * (result.e_r * cos_phi_final + result.e_t * sin_phi_final)
    u_term = (1.0 / u_final) * (-result.e_r * sin_phi_final + result.e_t * cos_phi_final)
    return tm.normalize(v_term + u_term)


@ti.kernel
def compute_spheremap_uv_img():
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        ray_origin = camera_gpu.camera_pos[None]
        ray_dir = camera_gpu.start_ray(x, y, antialiasing=0)
        
        normal = tm.normalize(tm.cross(ray_origin, ray_dir))
        
        ray_origin_len = tm.length(ray_origin)
        ray_origin_unit = ray_origin / ray_origin_len
        
        e_r = ray_origin_unit
        e_t = tm.normalize(tm.cross(normal, e_r))
        
        dir_dot_et = tm.dot(ray_dir, e_t)
        if abs(dir_dot_et) < 1e-10:
            dir_dot_et = 1e-10 if dir_dot_et >= 0 else -1e-10
            
        u_0 = 1.0 / ray_origin_len
        v_0 = -tm.dot(ray_dir, e_r) / (ray_origin_len * dir_dot_et)
        
        result = simulate_photon(
            u_0,
            v_0,
            integration_max_dphi,
            integration_ds_target,
            integration_curvature_step_scale,
            integration_range_limit,
            integration_max_steps,
            e_r,
            e_t,
            0.0,
            accretion_disk=0
        )
        
        ray_dir = result_ray_dir(result)
        
        # UV texture coordinates for equirectangular spheremap
        spheremap_uv = tm.vec2(
            tm.atan2(ray_dir.y, ray_dir.x) / (2 * tm.pi) + 0.5,
            tm.asin(ray_dir.z) / tm.pi + 0.5
        )
        
        spheremap_uv_img[x, y] = spheremap_uv


@ti.kernel
def render(sample_idx: ti.i32, t: ti.f32):
    for x, y in ti.ndrange(consts.RESOLUTION[0], consts.RESOLUTION[1]):
        ray_origin = camera_gpu.camera_pos[None]
        ray_dir = camera_gpu.start_ray(x, y)
        
        normal = tm.normalize(tm.cross(ray_origin, ray_dir))
        
        ray_origin_len = tm.length(ray_origin)
        ray_origin_unit = ray_origin / ray_origin_len
        
        e_r = ray_origin_unit
        e_t = tm.normalize(tm.cross(normal, e_r))
        
        dir_dot_et = tm.dot(ray_dir, e_t)
        if abs(dir_dot_et) < 1e-10:
            dir_dot_et = 1e-10 if dir_dot_et >= 0 else -1e-10
            
        u_0 = 1.0 / ray_origin_len
        v_0 = -tm.dot(ray_dir, e_r) / (ray_origin_len * dir_dot_et)
        
        result = simulate_photon(
            u_0,
            v_0,
            integration_max_dphi,
            integration_ds_target,
            integration_curvature_step_scale,
            integration_range_limit,
            integration_max_steps,
            e_r,
            e_t,
            t,
            accretion_disk=1
        )
        
        final_dir_3d = result_ray_dir(result)
        final_color = tm.vec4(
            result.light * consts.BRIGHTNESS_MULTIPLIER,

            # Hack: if the light scattered in the medium, the alpha = 1.0. This is because scattered rays can sample
            #  the skybox in any direction. Since we're using a space skybox, where it averages out to essentially black
            #  we can just set alpha to 1.0 to make sure we capture the light from the skybox.
            #  This is not physically accurate.
            1.0 - result.final_transmittance if not result.scattered else 1.0
        )

        any_nans = any(tm.isnan(final_color)) or any(tm.isnan(final_dir_3d))

        if not any_nans:
            accumulate(linear_image, x, y, sample_idx, final_color)


def main():
    camera_data = GLTF2().load_binary(config.get("render.camera.gltf_path"))
    anim = CameraAnimation(camera_data)
    perlin.init_noise_texture()
    
    if config.get("debug.show_noise_texture"):
        perlin.show_noise_texture()
    
    window = ti.ui.Window("Black Hole Ray Tracing", consts.RESOLUTION)
    canvas = window.get_canvas()

    output_dir = Path("output")
    output_dir = output_dir / f"render_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    
    t0 = anim.t_initial
    tf = anim.t_final
    fps = config.get("render.quality.fps")
    shutter_angle = config.get("render.camera.shutter_angle_deg")
    accretion_time_scale = config.get("render.accretion.time_scale")
    
    shutter_open_time = shutter_angle / 360 / fps
    
    frame_times = np.arange(t0, tf, 1 / fps) if abs(tf - t0) > 1e-6 else np.array([0])

    frame = 0
    for t in tqdm(frame_times):
        frame += 1

        for sample_idx in range(config.get("render.quality.samples")):  # samples per frame
            sample_time = t + shutter_open_time * np.random.random()
            accretion_time = sample_time * accretion_time_scale
            
            translation, rotation, scale = anim.camera_at_time(sample_time)
            camera_gpu.set_camera(translation, rotation, anim.camera_fov)
            
            render(sample_idx, accretion_time)
            tonemap.tonemap(linear_image, srgb_image)

            canvas.set_image(srgb_image)  # alpha is ignored
            window.show()
            
            if not window.running:
                break

        if not window.running:
            break
        
        # Save
        if config.get("save.formats.png"):
            save.write_png(output_dir, frame, srgb_image)
        
        if config.get("save.formats.openexr"):
            compute_spheremap_uv_img()  # Only compute ray dir img if we will need it. PNG does not use it.
            
            save.write_openexr(output_dir, frame, linear_image, spheremap_uv_img)

if __name__ == "__main__":
    main()
