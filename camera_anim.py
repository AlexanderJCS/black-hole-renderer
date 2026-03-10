from pygltflib import GLTF2
import numpy as np


class Camera:
    def __init__(self, gltf: GLTF2):
        self.gltf = gltf
        
        self.camera_node_idx = None
        self.camera_node = None
        
        self.t_initial = None
        self.t_final = None
        self.camera_fov = None
        self.aspect_ratio = None
        
        self.channels = []
        
        self.initial_translation = None
        self.initial_rotation = None  # quaternion
        self.initial_scale = None
        
        self.init_camera_anim()
    
    def camera_at_time(self, t):
        translation = np.array(self.initial_translation or [0.0, 0.0, 0.0], dtype=np.float32)
        rotation = np.array(self.initial_rotation or [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        scale = np.array(self.initial_scale or [1.0, 1.0, 1.0], dtype=np.float32)
        
        for anim, ch in self.channels:
            sampler = anim.samplers[ch.sampler]
            times = read_accessor(self.gltf, sampler.input).flatten()
            values = read_accessor(self.gltf, sampler.output)
            interp_mode = getattr(sampler, "interpolation", "LINEAR")
            
            val = sample_keyframes(times, values, t, path=ch.target.path, interpolation=interp_mode)
            
            if ch.target.path == "translation":
                translation = val
            elif ch.target.path == "rotation":
                rotation = val / np.linalg.norm(val)
            elif ch.target.path == "scale":
                scale = val
        
        return translation, rotation, scale
    
    def init_camera_anim(self):
        for anim in self.gltf.animations:
            for sampler in anim.samplers:
                times = read_accessor(self.gltf, sampler.input).flatten()
                
                self.t_initial = min(self.t_initial, times[0]) if self.t_initial else times[0]
                self.t_final = max(self.t_final, times[-1]) if self.t_final else times[-1]
        
        for node_idx, node in enumerate(self.gltf.nodes):
            if node.camera is None:
                continue
                
            self.camera_node = node
            self.camera_node_idx = node_idx
            
            cam = self.gltf.cameras[node.camera]
            if cam.type == "perspective":
                self.camera_fov = cam.perspective.yfov
                print(self.camera_fov)
                self.aspect_ratio = cam.perspective.aspectRatio
            else:
                raise RuntimeError("Only perspective cameras supported")
            
            break
        
        if self.camera_node_idx is None:
            raise ValueError("No camera node in gLTF object")
        
        self.initial_translation = self.camera_node.translation
        self.initial_rotation = self.camera_node.rotation  # quaternion
        self.initial_scale = self.camera_node.scale
        
        for anim in self.gltf.animations:
            for ch in anim.channels:
                if ch.target.node == self.camera_node_idx:
                    self.channels.append((anim, ch))


def slerp(q0, q1, a):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + a * (q1 - q0)
        return out / np.linalg.norm(out)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_theta_0 = np.sin(theta_0)
    theta = theta_0 * a
    s0 = np.sin(theta_0 - theta) / sin_theta_0
    s1 = np.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1

def sample_keyframes(times, values, t, path=None, interpolation="LINEAR"):
    # times: 1D array (N,), values: (N, M)
    if t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]
    # find interval
    i = np.searchsorted(times, t) - 1
    i = np.clip(i, 0, len(times) - 2)
    t0, t1 = times[i], times[i+1]
    a = (t - t0) / (t1 - t0) if t1 != t0 else 0.0

    if interpolation == "STEP":
        return values[i]
    if path == "rotation":
        return slerp(values[i], values[i+1], a)
    # linear for translation/scale or other generic vectors
    return values[i] * (1.0 - a) + values[i+1] * a


def read_accessor(gltf, accessor_index):
    accessor = gltf.accessors[accessor_index]
    buffer_view = gltf.bufferViews[accessor.bufferView]

    blob = gltf.binary_blob()

    byte_offset = (buffer_view.byteOffset or 0) + (accessor.byteOffset or 0)

    component_dtype = {
        5126: np.float32,  # FLOAT
        5123: np.uint16,
        5125: np.uint32,
        5121: np.uint8,
        5122: np.int16,
        5120: np.int8,
    }[accessor.componentType]

    num_components = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
        "MAT4": 16,
    }[accessor.type]

    count = accessor.count * num_components

    arr = np.frombuffer(
        blob,
        dtype=component_dtype,
        count=count,
        offset=byte_offset
    )

    return arr.reshape(accessor.count, num_components)
