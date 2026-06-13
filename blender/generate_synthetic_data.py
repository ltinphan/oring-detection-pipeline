#!/usr/bin/env python3
"""
Blender Python Script: Synthetic O-Ring Dataset Generator
==========================================================
Generates photorealistic images of overlapping O-Rings with automatic
instance segmentation masks for YOLO training.

Usage:
    blender --background --python generate_synthetic_data.py
    # Or inside Blender Scripting tab: Run Script

Outputs per scene:
    - RGB image (PNG)
    - Instance mask (PNG) where each O-Ring has a unique grayscale ID
    - Metadata JSON with ring parameters

Author: Auto-generated for O-Ring Detection Pipeline
"""

import bpy
import math
import random
import json
import os
import sys
from mathutils import Vector, Euler
from datetime import datetime

# =============================================================================
# CONFIGURATION
# =============================================================================

# Output paths (relative to script, or absolute)
# When running headless with `blender --python`, use absolute paths
OUTPUT_DIR = "/output/oring-detection-pipeline/data/raw"
NUM_SCENES = 500              # Total synthetic scenes to generate
RINGS_PER_SCENE_MIN = 3       # Min rings per scene
RINGS_PER_SCENE_MAX = 30      # Max rings per scene (allows groups)

# O-Ring dimensions (adjust to your actual rings, in meters)
RING_MAJOR_RADIUS = 0.05      # Outer radius of torus
RING_MINOR_RADIUS = 0.003     # Tube radius (thickness)
RING_RADIUS_VAR = 0.02        # +/- variation in major radius

# Scene bounds (where rings fall)
SCENE_SIZE = 0.4              # 40cm x 40cm area

# Camera
CAMERA_HEIGHT_MIN = 0.5       # 50cm above
CAMERA_HEIGHT_MAX = 1.2       # 1.2m above
RESOLUTION_X = 1280
RESOLUTION_Y = 960

# Rendering
SAMPLES = 64                  # Cycles samples (lower = faster)
USE_GPU = True                # Set False if no CUDA/optix

# Domain randomization
BACKGROUND_COLORS = [
    (0.85, 0.85, 0.85),   # Light gray
    (0.6, 0.6, 0.6),      # Medium gray
    (0.35, 0.35, 0.35),   # Dark gray
    (0.15, 0.15, 0.15),   # Near black
    (0.7, 0.65, 0.55),    # Beige/tan
    (0.5, 0.4, 0.35),     # Brown
]

# =============================================================================
# BLENDER UTILITIES
# =============================================================================

def clear_scene():
    """Remove all mesh objects, lights, and cameras."""
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.object.select_by_type(type='MESH')
    bpy.ops.object.select_by_type(type='LIGHT')
    bpy.ops.object.select_by_type(type='CAMERA')
    bpy.ops.object.delete()
    # Clean up data blocks
    for mesh in bpy.data.meshes:
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for mat in bpy.data.materials:
        if mat.users == 0:
            bpy.data.materials.remove(mat)


def create_torus(name, major_radius, minor_radius, location, rotation_euler):
    """Create a torus (O-Ring) mesh."""
    bpy.ops.mesh.primitive_torus_add(
        major_segments=48,
        minor_segments=24,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=location,
        rotation=rotation_euler
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name + "_mesh"
    return obj


def create_material(name, color, roughness, specular, subsurface=0.0):
    """Create a simple Principled BSDF material for rubber/metal."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Specular'].default_value = specular
    if subsurface > 0:
        bsdf.inputs['Subsurface Weight'].default_value = subsurface
    return mat


def setup_camera(location, rotation):
    """Create and position camera."""
    bpy.ops.object.camera_add(location=location, rotation=rotation)
    cam = bpy.context.active_object
    cam.name = "Camera"
    cam.data.type = 'PERSP'
    cam.data.lens = 35  # mm
    bpy.context.scene.camera = cam
    return cam


def setup_lighting(variant_seed):
    """Setup randomized lighting: key + fill + ambient."""
    random.seed(variant_seed)
    
    # Remove existing lights
    for obj in bpy.data.objects:
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)
    
    # Key light - directional / area, randomized position & intensity
    key_energy = random.uniform(50, 300)
    key_color = (
        random.uniform(0.9, 1.1),
        random.uniform(0.9, 1.1),
        random.uniform(0.8, 1.1)
    )
    key_loc = (
        random.uniform(-2, 2),
        random.uniform(-2, 2),
        random.uniform(1.5, 4.0)
    )
    bpy.ops.object.light_add(type='AREA', location=key_loc)
    key = bpy.context.active_object
    key.name = "KeyLight"
    key.data.energy = key_energy
    key.data.size = random.uniform(0.5, 3.0)
    key.data.color = key_color
    key.rotation_euler = Euler((
        random.uniform(-0.5, 0.5),
        random.uniform(-0.5, 0.5),
        random.uniform(0, 6.28)
    ), 'XYZ')
    
    # Fill light - softer, lower energy
    fill_energy = key_energy * random.uniform(0.1, 0.4)
    fill_loc = (
        random.uniform(-2, 2),
        random.uniform(-2, 2),
        random.uniform(1.0, 3.0)
    )
    bpy.ops.object.light_add(type='AREA', location=fill_loc)
    fill = bpy.context.active_object
    fill.name = "FillLight"
    fill.data.energy = fill_energy
    fill.data.size = random.uniform(1.0, 4.0)
    fill.data.color = (1.0, 1.0, 1.0)
    
    # Optional rim / back light
    if random.random() > 0.3:
        rim_loc = (
            random.uniform(-1, 1),
            random.uniform(-3, -1),
            random.uniform(0.5, 2.0)
        )
        bpy.ops.object.light_add(type='POINT', location=rim_loc)
        rim = bpy.context.active_object
        rim.name = "RimLight"
        rim.data.energy = random.uniform(20, 100)
    
    # World / ambient light
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    amb_strength = random.uniform(0.05, 0.3)
    bg.inputs['Color'].default_value = (amb_strength, amb_strength, amb_strength, 1.0)
    bg.inputs['Strength'].default_value = random.uniform(0.2, 1.0)


def setup_render_settings():
    """Configure Cycles render engine."""
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = SAMPLES
    scene.render.resolution_x = RESOLUTION_X
    scene.render.resolution_y = RESOLUTION_Y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    
    # Use GPU if available
    if USE_GPU:
        prefs = bpy.context.preferences
        cprefs = prefs.addons['cycles'].preferences
        cprefs.get_devices()
        for device in cprefs.devices:
            if device.type in ('CUDA', 'OPTIX'):
                device.use = True
        cprefs.compute_device_type = 'CUDA'
        scene.cycles.device = 'GPU'


def random_ring_params(scene_seed, idx):
    """Generate random O-Ring parameters for a single ring."""
    random.seed(scene_seed + idx * 1000)
    
    major_r = RING_MAJOR_RADIUS + random.uniform(-RING_RADIUS_VAR, RING_RADIUS_VAR)
    minor_r = RING_MINOR_RADIUS * random.uniform(0.8, 1.2)
    
    # Position: scatter within scene bounds
    x = random.uniform(-SCENE_SIZE/2, SCENE_SIZE/2)
    y = random.uniform(-SCENE_SIZE/2, SCENE_SIZE/2)
    z = random.uniform(0.0, 0.02)  # Slight height variation for overlap
    
    # Rotation: random orientation (some flat, some tilted)
    rx = random.uniform(-0.3, 0.3)  # Mostly flat
    ry = random.uniform(-0.3, 0.3)
    rz = random.uniform(0, 6.28)
    
    # Color: black rubber variations
    base_dark = random.uniform(0.02, 0.12)
    color = (base_dark, base_dark, base_dark)
    roughness = random.uniform(0.6, 0.95)   # Rubber is matte
    specular = random.uniform(0.05, 0.25)
    
    return {
        'major_radius': major_r,
        'minor_radius': minor_r,
        'location': (x, y, z),
        'rotation': (rx, ry, rz),
        'color': color,
        'roughness': roughness,
        'specular': specular,
    }


def render_mask_image(rings, output_path, scene_idx):
    """
    Render a grayscale instance mask where each ring has a unique ID.
    Uses emission shader for perfect segmentation (no shadows/lighting).
    """
    scene = bpy.context.scene
    
    # Temporarily store original materials
    orig_materials = {}
    
    for i, ring in enumerate(rings):
        obj = ring['object']
        # Unique grayscale ID (1-255), leaving 0 for background
        gray_val = ((i + 1) % 255) / 255.0
        mask_mat = bpy.data.materials.new(name=f"MaskMat_{scene_idx}_{i}")
        mask_mat.use_nodes = True
        # Clear default nodes
        for node in mask_mat.node_tree.nodes:
            mask_mat.node_tree.nodes.remove(node)
        emission = mask_mat.node_tree.nodes.new(type='ShaderNodeEmission')
        emission.inputs['Color'].default_value = (gray_val, gray_val, gray_val, 1.0)
        emission.inputs['Strength'].default_value = 1.0
        output = mask_mat.node_tree.nodes.new(type='ShaderNodeOutputMaterial')
        mask_mat.node_tree.links.new(emission.outputs['Emission'], output.inputs['Surface'])
        
        orig_materials[obj] = obj.data.materials[0] if len(obj.data.materials) > 0 else None
        obj.data.materials.clear()
        obj.data.materials.append(mask_mat)
    
    # Disable world lighting, set pure black background
    world = bpy.data.worlds.get("World")
    if world:
        world.node_tree.nodes["Background"].inputs['Color'].default_value = (0, 0, 0, 1)
        world.node_tree.nodes["Background"].inputs['Strength'].default_value = 1.0
    
    # Temporarily disable all lights
    light_objects = [obj for obj in bpy.data.objects if obj.type == 'LIGHT']
    for light in light_objects:
        light.hide_render = True
    
    # Render mask
    scene.render.filepath = output_path.replace('.png', '_mask.png')
    bpy.ops.render.render(write_still=True)
    
    # Restore lights
    for light in light_objects:
        light.hide_render = False
    
    # Restore original materials
    for obj, mat in orig_materials.items():
        obj.data.materials.clear()
        if mat:
            obj.data.materials.append(mat)
        else:
            # Assign default material
            obj.data.materials.append(bpy.data.materials.new(name="Default"))


def generate_scene(scene_idx, output_dir):
    """Generate one complete scene with RGB image + instance mask + metadata."""
    scene_seed = scene_idx + 42
    random.seed(scene_seed)
    
    # 1. Clear
    clear_scene()
    
    # 2. Background plane
    bpy.ops.mesh.primitive_plane_add(size=SCENE_SIZE * 1.5, location=(0, 0, -0.01))
    bg_plane = bpy.context.active_object
    bg_plane.name = "Background"
    bg_color = random.choice(BACKGROUND_COLORS)
    bg_mat = create_material("BgMat", bg_color, roughness=0.9, specular=0.1)
    bg_plane.data.materials.append(bg_mat)
    
    # 3. Randomize number of rings
    num_rings = random.randint(RINGS_PER_SCENE_MIN, RINGS_PER_SCENE_MAX)
    rings = []
    
    for i in range(num_rings):
        params = random_ring_params(scene_seed, i)
        ring_obj = create_torus(
            name=f"Ring_{i}",
            major_radius=params['major_radius'],
            minor_radius=params['minor_radius'],
            location=params['location'],
            rotation_euler=Euler(params['rotation'], 'XYZ')
        )
        mat = create_material(
            f"RingMat_{i}",
            params['color'],
            params['roughness'],
            params['specular']
        )
        ring_obj.data.materials.append(mat)
        
        # Add slight random scale variation
        ring_obj.scale = (
            random.uniform(0.9, 1.1),
            random.uniform(0.9, 1.1),
            random.uniform(0.9, 1.1)
        )
        
        rings.append({'object': ring_obj, 'params': params})
    
    # 4. Camera setup
    cam_height = random.uniform(CAMERA_HEIGHT_MIN, CAMERA_HEIGHT_MAX)
    cam_loc = (0, 0, cam_height)
    # Slight tilt for realism
    cam_rot = Euler((
        random.uniform(-0.05, 0.05),
        random.uniform(-0.05, 0.05),
        random.uniform(-0.1, 0.1)
    ), 'XYZ')
    setup_camera(cam_loc, cam_rot)
    
    # 5. Lighting
    setup_lighting(scene_seed)
    
    # 6. Render RGB
    base_name = f"scene_{scene_idx:05d}"
    rgb_path = os.path.join(output_dir, f"{base_name}.png")
    bpy.context.scene.render.filepath = rgb_path
    bpy.ops.render.render(write_still=True)
    
    # 7. Render instance mask
    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
    render_mask_image(rings, mask_path, scene_idx)
    
    # 8. Save metadata
    metadata = {
        'scene_idx': scene_idx,
        'seed': scene_seed,
        'num_rings': num_rings,
        'camera_height': cam_height,
        'resolution': [RESOLUTION_X, RESOLUTION_Y],
        'rings': [
            {
                'idx': i,
                'location': list(r['params']['location']),
                'rotation': list(r['params']['rotation']),
                'major_radius': r['params']['major_radius'],
                'minor_radius': r['params']['minor_radius'],
                'color': list(r['params']['color']),
            }
            for i, r in enumerate(rings)
        ]
    }
    meta_path = os.path.join(output_dir, f"{base_name}.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    return base_name


def main():
    """Main entry point."""
    print("=" * 70)
    print("  Synthetic O-Ring Dataset Generator")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Scenes: {NUM_SCENES}")
    print("=" * 70)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Setup rendering
    setup_render_settings()
    
    # Generate scenes
    start_time = datetime.now()
    for i in range(NUM_SCENES):
        print(f"\n[Scene {i+1}/{NUM_SCENES}] Generating...")
        try:
            name = generate_scene(i, OUTPUT_DIR)
            print(f"  -> {name}.png + _mask.png + .json")
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    elapsed = datetime.now() - start_time
    print(f"\n{'=' * 70}")
    print(f"  Done! Generated {NUM_SCENES} scenes in {elapsed}")
    print(f"  Files saved to: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
