#!/usr/bin/env python3
"""
Blender Python Script: Synthetic O-Ring Dataset Generator
==========================================================
Generates photorealistic images of overlapping O-Rings with automatic
instance segmentation masks for YOLO training.

Features:
    - Blender 4.x compatible
    - Rigid-body physics simulation for realistic placement
    - Single-render Object Index pass for instance masks
    - Procedural textures, HDRI lighting, depth of field
    - Local RNG for reproducibility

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

# Physics simulation
PHYSICS_FRAME_START = 1
PHYSICS_FRAME_END = 120       # Enough frames for rings to settle
PHYSICS_SETTLE_FRAME = 100    # Frame to capture after settling

# =============================================================================
# BLENDER UTILITIES
# =============================================================================

def get_blender_version():
    """Return Blender version as a tuple (major, minor, patch)."""
    return bpy.app.version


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
        major_segments=64,
        minor_segments=32,
        major_radius=major_radius,
        minor_radius=minor_radius,
        location=location,
        rotation=rotation_euler
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name + "_mesh"
    return obj


def set_principled_specular(bsdf, value):
    """Set specular value, handling Blender 4.x rename."""
    ver = get_blender_version()
    if ver[0] >= 4:
        # Blender 4.0+: Specular IOR Level (0-1)
        bsdf.inputs['Specular IOR Level'].default_value = value
    else:
        bsdf.inputs['Specular'].default_value = value


def create_material(name, color, roughness, specular, subsurface=0.0, rng=None):
    """Create a Principled BSDF material for rubber with bump and subsurface."""
    if rng is None:
        rng = random.Random(0)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    bsdf = nodes["Principled BSDF"]

    # Base properties
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Roughness'].default_value = roughness
    set_principled_specular(bsdf, specular)

    # Subsurface scattering (rubber translucency)
    if subsurface > 0:
        ver = get_blender_version()
        if ver[0] >= 4:
            bsdf.inputs['Subsurface Weight'].default_value = subsurface
            if 'Subsurface Radius' in bsdf.inputs:
                bsdf.inputs['Subsurface Radius'].default_value = (0.05, 0.05, 0.05)
            if 'Subsurface Scale' in bsdf.inputs:
                bsdf.inputs['Subsurface Scale'].default_value = rng.uniform(0.3, 0.8)
        else:
            bsdf.inputs['Subsurface'].default_value = subsurface
            if 'Subsurface Radius' in bsdf.inputs:
                bsdf.inputs['Subsurface Radius'].default_value = (0.05, 0.05, 0.05)

    # Noise bump map for rubber surface imperfections
    noise = nodes.new(type='ShaderNodeTexNoise')
    noise.inputs['Scale'].default_value = rng.uniform(80.0, 250.0)
    noise.inputs['Detail'].default_value = rng.uniform(8.0, 15.0)
    noise.inputs['Roughness'].default_value = rng.uniform(0.4, 0.7)
    noise.location = (-400, -200)

    bump = nodes.new(type='ShaderNodeBump')
    bump.inputs['Strength'].default_value = rng.uniform(0.02, 0.08)
    bump.location = (-150, -200)

    links.new(noise.outputs['Fac'], bump.inputs['Height'])
    links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    return mat


def setup_camera(location, rotation, lens_mm=35, dof=True):
    """Create and position camera with optional depth of field."""
    bpy.ops.object.camera_add(location=location, rotation=rotation)
    cam = bpy.context.active_object
    cam.name = "Camera"
    cam.data.type = 'PERSP'
    cam.data.lens = lens_mm
    bpy.context.scene.camera = cam

    if dof:
        cam.data.dof.use_dof = True
        cam.data.dof.focus_distance = location[2]  # Focus on ground plane
        cam.data.dof.aperture_fstop = random.uniform(2.8, 8.0)

    return cam


def setup_lighting(variant_seed):
    """Setup randomized lighting: key + fill + ambient + HDRI."""
    rng = random.Random(variant_seed)

    # Remove existing lights
    for obj in bpy.data.objects:
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)

    # Key light - directional / area, randomized position & intensity
    key_energy = rng.uniform(50, 300)
    key_color = (
        rng.uniform(0.9, 1.1),
        rng.uniform(0.9, 1.1),
        rng.uniform(0.8, 1.1)
    )
    key_loc = (
        rng.uniform(-2, 2),
        rng.uniform(-2, 2),
        rng.uniform(1.5, 4.0)
    )
    bpy.ops.object.light_add(type='AREA', location=key_loc)
    key = bpy.context.active_object
    key.name = "KeyLight"
    key.data.energy = key_energy
    key.data.size = rng.uniform(0.5, 3.0)
    key.data.color = key_color
    key.rotation_euler = Euler((
        rng.uniform(-0.5, 0.5),
        rng.uniform(-0.5, 0.5),
        rng.uniform(0, 6.28)
    ), 'XYZ')

    # Fill light - softer, lower energy
    fill_energy = key_energy * rng.uniform(0.1, 0.4)
    fill_loc = (
        rng.uniform(-2, 2),
        rng.uniform(-2, 2),
        rng.uniform(1.0, 3.0)
    )
    bpy.ops.object.light_add(type='AREA', location=fill_loc)
    fill = bpy.context.active_object
    fill.name = "FillLight"
    fill.data.energy = fill_energy
    fill.data.size = rng.uniform(1.0, 4.0)
    fill.data.color = (1.0, 1.0, 1.0)

    # Optional rim / back light
    if rng.random() > 0.3:
        rim_loc = (
            rng.uniform(-1, 1),
            rng.uniform(-3, -1),
            rng.uniform(0.5, 2.0)
        )
        bpy.ops.object.light_add(type='POINT', location=rim_loc)
        rim = bpy.context.active_object
        rim.name = "RimLight"
        rim.data.energy = rng.uniform(20, 100)

    # World / ambient + HDRI approximation via background shader
    world = bpy.data.worlds.get("World") or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    nodes = tree.nodes
    links = tree.links

    # Remove default background node if present, rebuild
    for node in list(nodes):
        if node.type == 'BACKGROUND':
            nodes.remove(node)
    for node in list(nodes):
        if node.type == 'OUTPUT_WORLD':
            nodes.remove(node)

    env_tex = nodes.new(type='ShaderNodeTexEnvironment')
    env_tex.location = (-400, 0)
    # Use generated gradient as poor-man's HDRI if no external file available
    # For real HDRI, replace with: bpy.ops.image.open(filepath="...")
    # Here we simulate with a color ramp + noise for subtle reflections
    bg = nodes.new(type='ShaderNodeBackground')
    bg.location = (0, 0)
    bg.inputs['Color'].default_value = (
        rng.uniform(0.05, 0.2),
        rng.uniform(0.05, 0.2),
        rng.uniform(0.1, 0.25),
        1.0
    )
    bg.inputs['Strength'].default_value = rng.uniform(0.3, 1.2)

    out = nodes.new(type='ShaderNodeOutputWorld')
    out.location = (200, 0)
    links.new(bg.outputs['Background'], out.inputs['Surface'])

    # Add subtle env light variation via additional background node mix
    # (kept simple for standalone script without external assets)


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

    # Performance: keep BVH in memory between renders
    scene.render.use_persistent_data = True

    # Use GPU if available
    if USE_GPU:
        prefs = bpy.context.preferences
        cprefs = prefs.addons['cycles'].preferences
        # Set compute device type BEFORE getting devices
        cprefs.compute_device_type = 'CUDA'
        cprefs.get_devices()
        for device in cprefs.devices:
            if device.type in ('CUDA', 'OPTIX'):
                device.use = True
        scene.cycles.device = 'GPU'


def random_rubber_color(rng):
    """Generate realistic rubber colors: dark brown, purple-black, charcoal."""
    choice = rng.random()
    if choice < 0.4:
        # Dark brown / chocolate
        r = rng.uniform(0.04, 0.10)
        g = rng.uniform(0.02, 0.06)
        b = rng.uniform(0.01, 0.04)
    elif choice < 0.7:
        # Charcoal / cool black
        base = rng.uniform(0.02, 0.10)
        r = base
        g = base * rng.uniform(0.9, 1.0)
        b = base * rng.uniform(1.0, 1.2)
    else:
        # Deep purple / plum tint
        r = rng.uniform(0.05, 0.12)
        g = rng.uniform(0.02, 0.06)
        b = rng.uniform(0.06, 0.14)
    return (r, g, b)


def random_ring_params(scene_seed, idx):
    """Generate random O-Ring parameters for a single ring."""
    rng = random.Random(scene_seed + idx * 1000)

    major_r = RING_MAJOR_RADIUS + rng.uniform(-RING_RADIUS_VAR, RING_RADIUS_VAR)
    minor_r = RING_MINOR_RADIUS * rng.uniform(0.8, 1.2)

    # Position: scatter within scene bounds (will be overridden by physics)
    x = rng.uniform(-SCENE_SIZE / 2, SCENE_SIZE / 2)
    y = rng.uniform(-SCENE_SIZE / 2, SCENE_SIZE / 2)
    z = rng.uniform(0.3, 1.5)  # Drop from height for physics

    # Rotation: random orientation (some flat, some tilted)
    rx = rng.uniform(-0.3, 0.3)
    ry = rng.uniform(-0.3, 0.3)
    rz = rng.uniform(0, 6.28)

    color = random_rubber_color(rng)
    roughness = rng.uniform(0.6, 0.95)
    specular = rng.uniform(0.05, 0.25)
    subsurface = rng.uniform(0.0, 0.15)

    return {
        'major_radius': major_r,
        'minor_radius': minor_r,
        'location': (x, y, z),
        'rotation': (rx, ry, rz),
        'color': color,
        'roughness': roughness,
        'specular': specular,
        'subsurface': subsurface,
    }


def setup_physics(bg_plane, ring_objects, rng):
    """Setup rigid body physics simulation for rings."""
    scene = bpy.context.scene

    # Ensure rigid body world
    if not scene.rigidbody_world:
        bpy.ops.rigidbody.world_add()
    rbw = scene.rigidbody_world
    rbw.collection = bpy.data.collections.new(name="RigidBodyObjects")
    if "RigidBodyObjects" not in bpy.data.collections:
        bpy.data.collections.new(name="RigidBodyObjects")
    rbw.collection = bpy.data.collections["RigidBodyObjects"]

    rbw.time_scale = 1.0
    rbw.steps_per_second = 60
    rbw.solver_iterations = 10
    scene.frame_start = PHYSICS_FRAME_START
    scene.frame_end = PHYSICS_FRAME_END

    # Background plane as PASSIVE rigid body
    bpy.context.view_layer.objects.active = bg_plane
    bpy.ops.rigidbody.object_add(type='PASSIVE')
    bg_plane.rigid_body.collision_shape = 'BOX'
    bg_plane.rigid_body.friction = 0.8
    bg_plane.rigid_body.restitution = 0.1

    # Each ring as ACTIVE rigid body
    for obj in ring_objects:
        bpy.context.view_layer.objects.active = obj
        bpy.ops.rigidbody.object_add(type='ACTIVE')
        obj.rigid_body.collision_shape = 'CONVEX_HULL'
        obj.rigid_body.friction = 0.7
        obj.rigid_body.restitution = 0.2
        obj.rigid_body.mass = rng.uniform(0.01, 0.05)
        # Margin to reduce clipping
        obj.rigid_body.collision_margin = 0.0005

    # Bake to keyframes (simulate then bake)
    bpy.ops.nla.bake(
        frame_start=PHYSICS_FRAME_START,
        frame_end=PHYSICS_FRAME_END,
        step=1,
        only_selected=False,
        visual_keying=True,
        clear_constraints=True,
        clear_parents=False,
        bake_types={'OBJECT'}
    )

    # After baking, remove rigid body to avoid interfering with next scene
    for obj in ring_objects:
        if obj.rigid_body:
            bpy.context.view_layer.objects.active = obj
            bpy.ops.rigidbody.object_remove()
    if bg_plane.rigid_body:
        bpy.context.view_layer.objects.active = bg_plane
        bpy.ops.rigidbody.object_remove()

    # Move to settled frame
    scene.frame_set(PHYSICS_SETTLE_FRAME)


def create_background_material(name, rng, variant='random'):
    """Create a procedural textured background material (metal grating / rubber mat)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    tree = mat.node_tree
    nodes = tree.nodes
    links = tree.links
    bsdf = nodes["Principled BSDF"]

    if variant == 'metal_grating':
        # Dark metallic surface with stripe pattern
        base_color = (rng.uniform(0.15, 0.25),) * 3
        bsdf.inputs['Base Color'].default_value = (*base_color, 1.0)
        bsdf.inputs['Metallic'].default_value = rng.uniform(0.6, 0.95)
        bsdf.inputs['Roughness'].default_value = rng.uniform(0.3, 0.6)
        set_principled_specular(bsdf, rng.uniform(0.5, 1.0))

        # Wave texture for grating lines
        wave = nodes.new(type='ShaderNodeTexWave')
        wave.wave_type = 'BANDS'
        wave.inputs['Scale'].default_value = rng.uniform(8.0, 25.0)
        wave.inputs['Distortion'].default_value = rng.uniform(0.0, 0.2)
        wave.location = (-600, 0)

        color_ramp = nodes.new(type='ShaderNodeValToRGB')
        color_ramp.location = (-350, 0)
        color_ramp.color_ramp.elements[0].position = 0.45
        color_ramp.color_ramp.elements[1].position = 0.55

        bump = nodes.new(type='ShaderNodeBump')
        bump.inputs['Strength'].default_value = rng.uniform(0.05, 0.15)
        bump.location = (-150, -200)

        links.new(wave.outputs['Color'], color_ramp.inputs['Fac'])
        links.new(color_ramp.outputs['Color'], bsdf.inputs['Base Color'])
        links.new(color_ramp.outputs['Color'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    elif variant == 'rubber_mat':
        # Rubber mat with noise
        base_color = (
            rng.uniform(0.25, 0.35),
            rng.uniform(0.25, 0.35),
            rng.uniform(0.25, 0.35)
        )
        bsdf.inputs['Base Color'].default_value = (*base_color, 1.0)
        bsdf.inputs['Roughness'].default_value = rng.uniform(0.7, 0.95)
        set_principled_specular(bsdf, rng.uniform(0.05, 0.2))

        noise = nodes.new(type='ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = rng.uniform(30.0, 80.0)
        noise.inputs['Detail'].default_value = rng.uniform(6.0, 12.0)
        noise.location = (-600, 0)

        bump = nodes.new(type='ShaderNodeBump')
        bump.inputs['Strength'].default_value = rng.uniform(0.03, 0.1)
        bump.location = (-150, -200)

        links.new(noise.outputs['Fac'], bump.inputs['Height'])
        links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])

    else:
        # Simple flat color fallback
        base_color = (
            rng.uniform(0.15, 0.85),
            rng.uniform(0.15, 0.85),
            rng.uniform(0.15, 0.85)
        )
        bsdf.inputs['Base Color'].default_value = (*base_color, 1.0)
        bsdf.inputs['Roughness'].default_value = rng.uniform(0.6, 0.95)
        set_principled_specular(bsdf, rng.uniform(0.05, 0.2))

    return mat


def add_displacement_modifier(obj, rng):
    """Add a subtle displacement modifier to break perfect torus symmetry."""
    # Add a displace modifier with a noise texture
    mod = obj.modifiers.new(name="Displace", type='DISPLACE')
    tex = bpy.data.textures.new(name=f"DispTex_{obj.name}", type='DISTORTED_NOISE')
    tex.noise_scale = rng.uniform(0.3, 0.8)
    tex.distortion = rng.uniform(0.1, 0.5)
    mod.texture = tex
    mod.strength = rng.uniform(0.0002, 0.0008)
    mod.mid_level = 0.0


def setup_object_index_pass():
    """Enable Object Index pass and configure compositor to output it as mask."""
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    nodes = tree.nodes
    links = tree.links

    # Clear default nodes
    for node in list(nodes):
        nodes.remove(node)

    # Render Layers node
    rl = nodes.new(type='CompositorNodeRLayers')
    rl.location = (0, 0)

    # Enable Object Index pass on the current view layer
    view_layer = bpy.context.view_layer
    view_layer.use_pass_object_index = True

    # Separate RGBA from IndexOB (grayscale stored in all channels)
    sep = nodes.new(type='CompositorNodeSepRGBA')
    sep.location = (300, 0)

    # Composite output
    comp = nodes.new(type='CompositorNodeComposite')
    comp.location = (600, 0)

    # Viewer (optional)
    viewer = nodes.new(type='CompositorNodeViewer')
    viewer.location = (600, -200)

    links.new(rl.outputs['IndexOB'], sep.inputs['Image'])
    links.new(sep.outputs['R'], comp.inputs['Image'])
    links.new(sep.outputs['R'], viewer.inputs['Image'])

    # Save as BW 8-bit for mask
    scene.render.image_settings.color_mode = 'BW'


def generate_scene(scene_idx, output_dir):
    """Generate one complete scene with RGB image + instance mask + metadata."""
    scene_seed = scene_idx + 42
    rng = random.Random(scene_seed)

    # 1. Clear
    clear_scene()

    # Ensure compositor is reset
    scene = bpy.context.scene
    scene.use_nodes = False

    # 2. Background plane
    bpy.ops.mesh.primitive_plane_add(size=SCENE_SIZE * 1.5, location=(0, 0, -0.01))
    bg_plane = bpy.context.active_object
    bg_plane.name = "Background"
    bg_plane.pass_index = 0  # Background gets index 0

    bg_variant = rng.choice(['metal_grating', 'rubber_mat', 'random'])
    bg_mat = create_background_material("BgMat", rng, variant=bg_variant)
    bg_plane.data.materials.append(bg_mat)

    # 3. Randomize number of rings
    num_rings = rng.randint(RINGS_PER_SCENE_MIN, RINGS_PER_SCENE_MAX)
    rings = []
    ring_objects = []

    for i in range(num_rings):
        params = random_ring_params(scene_seed, i)
        ring_obj = create_torus(
            name=f"Ring_{i}",
            major_radius=params['major_radius'],
            minor_radius=params['minor_radius'],
            location=params['location'],
            rotation_euler=Euler(params['rotation'], 'XYZ')
        )
        # Assign unique pass_index for mask rendering (1-based)
        ring_obj.pass_index = (i % 255) + 1

        mat = create_material(
            f"RingMat_{i}",
            params['color'],
            params['roughness'],
            params['specular'],
            subsurface=params['subsurface'],
            rng=rng
        )
        ring_obj.data.materials.append(mat)

        # Add subtle displacement modifier
        add_displacement_modifier(ring_obj, rng)

        # Add slight random scale variation
        ring_obj.scale = (
            rng.uniform(0.9, 1.1),
            rng.uniform(0.9, 1.1),
            rng.uniform(0.9, 1.1)
        )

        rings.append({'object': ring_obj, 'params': params})
        ring_objects.append(ring_obj)

    # 4. Physics simulation
    setup_physics(bg_plane, ring_objects, rng)

    # 5. Camera setup with offset and lens variation
    cam_height = rng.uniform(CAMERA_HEIGHT_MIN, CAMERA_HEIGHT_MAX)
    cam_x = rng.uniform(-0.05, 0.05)
    cam_y = rng.uniform(-0.05, 0.05)
    cam_loc = (cam_x, cam_y, cam_height)
    lens_mm = rng.uniform(16, 85)
    cam_rot = Euler((
        rng.uniform(-0.05, 0.05),
        rng.uniform(-0.05, 0.05),
        rng.uniform(-0.1, 0.1)
    ), 'XYZ')
    setup_camera(cam_loc, cam_rot, lens_mm=lens_mm, dof=True)

    # 6. Lighting
    setup_lighting(scene_seed)

    # 7. Render RGB
    base_name = f"scene_{scene_idx:05d}"
    rgb_path = os.path.join(output_dir, f"{base_name}.png")
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.filepath = rgb_path
    bpy.ops.render.render(write_still=True)

    # 8. Render Object Index mask via compositor (single render, reuse persistent data)
    # Temporarily hide background plane so it doesn't show in mask
    bg_plane.hide_render = True

    # Setup compositor for IndexOB output
    setup_object_index_pass()

    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
    scene.render.filepath = mask_path
    bpy.ops.render.render(write_still=True)

    # Restore background plane visibility
    bg_plane.hide_render = False
    scene.use_nodes = False

    # 9. Save metadata
    # Get final settled positions from keyframes
    settled_rings = []
    for i, r in enumerate(rings):
        obj = r['object']
        settled_rings.append({
            'idx': i,
            'location': list(obj.location),
            'rotation': list(obj.rotation_euler),
            'scale': list(obj.scale),
            'major_radius': r['params']['major_radius'],
            'minor_radius': r['params']['minor_radius'],
            'color': list(r['params']['color']),
            'pass_index': obj.pass_index,
        })

    metadata = {
        'scene_idx': scene_idx,
        'seed': scene_seed,
        'num_rings': num_rings,
        'camera': {
            'location': list(bpy.data.objects["Camera"].location),
            'lens_mm': lens_mm,
            'height': cam_height,
        },
        'resolution': [RESOLUTION_X, RESOLUTION_Y],
        'background_variant': bg_variant,
        'rings': settled_rings,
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
