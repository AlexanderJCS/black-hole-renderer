from pygltflib import GLTF2
import numpy as np


def interpolate(times, values, t):
    if t <= times[0]:
        return values[0]
    if t >= times[-1]:
        return values[-1]

    for i in range(len(times)-1):
        if times[i] <= t <= times[i+1]:
            a = (t - times[i])/(times[i+1] - times[i])
            return values[i]*(1-a) + values[i+1]*a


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


if __name__ == "__main__":
    gltf = GLTF2().load_binary("resources/camera_rotate.glb")
    
    camera_node_idx = None
    camera_node = None
    
    t_initial = None
    t_final = None
    
    for anim in gltf.animations:
        for sampler in anim.samplers:
            times = read_accessor(gltf, sampler.input).flatten()
            
            t_initial = min(t_initial, times[0])
            t_final = max(t_final, times[-1])
    
    if t_initial or t_final is None:
        raise ValueError("No initial and final time in gLTF object")
    
    for node_idx, node in enumerate(gltf.nodes):
        if node.camera is not None:
            camera_node = node
            camera_node_idx = node_idx
            break
    
    if camera_node_idx is None:
        raise ValueError("No camera node in gLTF object")
    
    translation = camera_node.translation
    rotation = camera_node.rotation  # quaternion
    scale = camera_node.scale
    
    channels = []
    for anim in gltf.animations:
        for ch in anim.channels:
            if ch.target.node == camera_node_idx:
                channels.append((anim, ch))
    
    
    for anim, ch in channels:
        sampler = anim.samplers[ch.sampler]
        
        times = read_accessor(gltf, sampler.input)
        values = read_accessor(gltf, sampler.output)
        
        value = interpolate(times[:, 0], values, t)
        
        if ch.target.path == "translation":
            translation = value
        elif ch.target.path == "rotation":
            rotation = value
        elif ch.target.path == "scale":
            scale = value
    