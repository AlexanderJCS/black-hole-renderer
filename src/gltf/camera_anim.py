from pygltflib import GLTF2
import numpy as np

from src.gltf import gltf_utils
from src import config


class CameraAnimation:
    def __init__(self, gltf: GLTF2):
        self.gltf = gltf
        
        self.camera_node_idx = None
        self.camera_node = None
        
        self.t_initial = 0
        self.t_final = 0
        self.camera_fov = None
        self.aspect_ratio = None
        
        self.channels = []
        
        self.initial_translation = None
        self.initial_rotation = None  # quaternion
        self.initial_scale = None
        
        self._init_camera_anim()
    
    def camera_at_time(self, t):
        translation = np.array(self.initial_translation or [0.0, 0.0, 0.0], dtype=np.float32)
        rotation = np.array(self.initial_rotation or [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        scale = np.array(self.initial_scale or [1.0, 1.0, 1.0], dtype=np.float32)
        
        for anim, ch in self.channels:
            sampler = anim.samplers[ch.sampler]
            times = gltf_utils.read_accessor(self.gltf, sampler.input).flatten()
            values = gltf_utils.read_accessor(self.gltf, sampler.output)
            interp_mode = getattr(sampler, "interpolation", "LINEAR")
            
            val = gltf_utils.sample_keyframes(times, values, t, path=ch.target.path, interpolation=interp_mode)
            
            if ch.target.path == "translation":
                translation = val
            elif ch.target.path == "rotation":
                rotation = val / np.linalg.norm(val)
            elif ch.target.path == "scale":
                scale = val
        
        return translation, rotation, scale
    
    def _init_times(self):
        for anim in self.gltf.animations:
            for sampler in anim.samplers:
                times = gltf_utils.read_accessor(self.gltf, sampler.input).flatten()
                
                self.t_initial = min(self.t_initial, times[0]) if self.t_initial else times[0]
                self.t_final = max(self.t_final, times[-1]) if self.t_final else times[-1]
    
    def _init_camera_node(self):
        camera_name = config.get("render.camera.camera_name")
        
        for node_idx, node in enumerate(self.gltf.nodes):
            if node.camera is None:
                continue
            
            if node.name != camera_name:
                continue
            
            self.camera_node = node
            self.camera_node_idx = node_idx
            
            cam = self.gltf.cameras[node.camera]
            if cam.type == "perspective":
                self.camera_fov = cam.perspective.yfov
                self.aspect_ratio = cam.perspective.aspectRatio
            else:
                raise RuntimeError("Only perspective cameras are supported")
            
            break
        
        if self.camera_node_idx is None:
            raise ValueError("No camera node in gLTF object")
    
    def _init_animations(self):
        for anim in self.gltf.animations:
            for ch in anim.channels:
                if ch.target.node != self.camera_node_idx:
                    continue
                    
                self.channels.append((anim, ch))
    
    def _init_inital_params(self):
        self.initial_translation = self.camera_node.translation
        self.initial_rotation = self.camera_node.rotation  # quaternion
        self.initial_scale = self.camera_node.scale
    
    def _init_camera_anim(self):
        self._init_times()
        self._init_camera_node()
        self._init_animations()
        self._init_inital_params()
