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

        # child_node_idx -> parent_node_idx
        self.parent_map = {}

        # node_idx -> [(anim, channel), ...]  for ALL nodes (not just camera)
        self.node_channels = {}

        self._init_camera_anim()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def camera_at_time(self, t):
        local_matrix = self._animated_local_matrix(
            self.camera_node_idx,
            self.initial_translation,
            self.initial_rotation,
            self.initial_scale,
            self.channels,
            t,
        )

        world_matrix = self._accumulate_parent_transforms(
            self.camera_node_idx,
            local_matrix,
            t,
        )

        translation, rotation, scale = self._decompose_matrix(world_matrix)
        return translation, rotation, scale

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_times(self):
        for anim in self.gltf.animations:
            for sampler in anim.samplers:
                times = gltf_utils.read_accessor(
                    self.gltf, sampler.input
                ).flatten()

                self.t_initial = (
                    min(self.t_initial, times[0])
                    if self.t_initial else times[0]
                )
                self.t_final = (
                    max(self.t_final, times[-1])
                    if self.t_final else times[-1]
                )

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
        """
        Collect animation channels for every node, not just the camera.
        Camera channels are stored in both self.channels (legacy) and
        self.node_channels so the rest of the code keeps working.
        """
        for anim in self.gltf.animations:
            for ch in anim.channels:
                node_idx = ch.target.node
                if node_idx is None:
                    continue

                self.node_channels.setdefault(node_idx, []).append((anim, ch))

                # Keep the original flat list for the camera node
                if node_idx == self.camera_node_idx:
                    self.channels.append((anim, ch))

    def _init_initial_params(self):
        self.initial_translation = self.camera_node.translation
        self.initial_rotation = self.camera_node.rotation
        self.initial_scale = self.camera_node.scale

    def _init_parent_map(self):
        for parent_idx, node in enumerate(self.gltf.nodes):
            if not node.children:
                continue
            for child_idx in node.children:
                self.parent_map[child_idx] = parent_idx

    # ------------------------------------------------------------------
    # Transform helpers
    # ------------------------------------------------------------------

    def _animated_local_matrix(
        self,
        node_idx,
        base_translation,
        base_rotation,
        base_scale,
        channels,
        t,
    ):
        """
        Start from a node's static TRS, then overlay any animated channels
        for that node at time *t*, and return the resulting 4x4 matrix.
        """
        translation = np.array(
            base_translation or [0.0, 0.0, 0.0], dtype=np.float32
        )
        rotation = np.array(
            base_rotation or [0.0, 0.0, 0.0, 1.0], dtype=np.float32
        )
        scale = np.array(
            base_scale or [1.0, 1.0, 1.0], dtype=np.float32
        )

        for anim, ch in channels:
            sampler = anim.samplers[ch.sampler]

            times = gltf_utils.read_accessor(
                self.gltf, sampler.input
            ).flatten()

            values = gltf_utils.read_accessor(self.gltf, sampler.output)

            interp_mode = getattr(sampler, "interpolation", "LINEAR")

            val = gltf_utils.sample_keyframes(
                times, values, t,
                path=ch.target.path,
                interpolation=interp_mode,
            )

            if ch.target.path == "translation":
                translation = val
            elif ch.target.path == "rotation":
                rotation = val / np.linalg.norm(val)
            elif ch.target.path == "scale":
                scale = val

        return self._trs_matrix(translation, rotation, scale)

    def _accumulate_parent_transforms(self, node_idx, local_matrix, t):
        """
        Walk up the scene hierarchy, sampling each parent's animated
        transform at time *t* rather than using its static bind pose.
        """
        world = local_matrix
        current = node_idx

        while current in self.parent_map:
            parent_idx = self.parent_map[current]
            parent_node = self.gltf.nodes[parent_idx]

            parent_channels = self.node_channels.get(parent_idx, [])

            parent_matrix = self._animated_local_matrix(
                parent_idx,
                parent_node.translation,
                parent_node.rotation,
                parent_node.scale,
                parent_channels,
                t,
            )

            world = parent_matrix @ world
            current = parent_idx

        return world

    # ------------------------------------------------------------------
    # Math utilities (unchanged)
    # ------------------------------------------------------------------

    def _trs_matrix(self, translation, rotation, scale):
        x, y, z, w = rotation

        xx, yy, zz = x*x, y*y, z*z
        xy, xz, yz = x*y, x*z, y*z
        wx, wy, wz = w*x, w*y, w*z

        rot = np.array([
            [1 - 2*(yy+zz),     2*(xy-wz),     2*(xz+wy), 0],
            [    2*(xy+wz), 1 - 2*(xx+zz),     2*(yz-wx), 0],
            [    2*(xz-wy),     2*(yz+wx), 1 - 2*(xx+yy), 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        scl = np.diag([scale[0], scale[1], scale[2], 1.0]).astype(np.float32)

        trans = np.eye(4, dtype=np.float32)
        trans[:3, 3] = translation

        return trans @ rot @ scl

    def _decompose_matrix(self, m):
        translation = m[:3, 3].copy()

        scale = np.array([
            np.linalg.norm(m[:3, 0]),
            np.linalg.norm(m[:3, 1]),
            np.linalg.norm(m[:3, 2]),
        ], dtype=np.float32)

        rot_mat = np.zeros((3, 3), dtype=np.float32)
        rot_mat[:, 0] = m[:3, 0] / scale[0]
        rot_mat[:, 1] = m[:3, 1] / scale[1]
        rot_mat[:, 2] = m[:3, 2] / scale[2]

        rotation = self._matrix_to_quaternion(rot_mat)
        return translation, rotation, scale

    def _matrix_to_quaternion(self, m):
        trace = np.trace(m)

        if trace > 0:
            s = np.sqrt(trace + 1.0) * 2
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s

        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s

        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s

        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s

        q = np.array([x, y, z, w], dtype=np.float32)
        return q / np.linalg.norm(q)

    def _init_camera_anim(self):
        self._init_times()
        self._init_camera_node()
        self._init_animations()
        self._init_initial_params()
        self._init_parent_map()