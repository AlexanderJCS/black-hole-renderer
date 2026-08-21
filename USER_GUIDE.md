# User Guide

Full user guide to-come.

## A Note on Camera Animations

Cameras may be animated by importing camera settings from a .glb file. Only some .glb files are supported. To make sure your .glb file is supported, export with these Blender settings:

![Blender settings](images/blender_settings.png)

It is recommended to bake camera position and rotation, since:
(a) Blender does not export some types of animations like camera shake using noise modifiers
(b) Transformations may be incorrect if there are several nested objects