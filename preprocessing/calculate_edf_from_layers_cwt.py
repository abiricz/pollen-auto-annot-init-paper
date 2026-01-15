# Copyright 2025 András Biricz. Licensed under the Apache License, Version 2.0.

# Restrict CPU usage to specific threads
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"


import numpy as np
import cv2
import openslide
import tiffslide
import tifffile
import dtcwt
from tqdm import tqdm
import dtcwt
from concurrent.futures import ProcessPoolExecutor
import ctypes
import glob
import argparse

# Load libtiff and suppress warnings
libtiff = ctypes.CDLL('libtiff.so.6')  # Adjust the library path if necessary
libtiff.TIFFSetWarningHandler.argtypes = [ctypes.c_void_p]
libtiff.TIFFSetWarningHandler(None)


def perform_cwt_stack(stack):
    """Perform Dual-Tree Complex Wavelet Transform on each layer of the stack."""
    transform = dtcwt.Transform2d()
    cwt_stack = [transform.forward(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)) for img in stack]
    return cwt_stack


def calculate_sharpness_cwt(cwt_stack):
    """Calculate sharpness maps based on CWT coefficients."""
    sharpness_maps = []
    for coeff in cwt_stack:
        # Use the shape of the first highpass band as the reference
        reference_shape = coeff.highpasses[0].shape[:2]
        sharpness_map = np.zeros(reference_shape, dtype=np.float32)
        
        # Accumulate energy from all highpass bands (resized to reference shape)
        for highpass_band in coeff.highpasses:
            # Convert complex data to magnitude
            magnitude_band = np.abs(highpass_band)
            
            # Resize to match reference shape
            resized_band = cv2.resize(magnitude_band, reference_shape[::-1])
            
            # Sum energy across channels
            sharpness_map += np.sum(resized_band**2, axis=-1)
        
        # Compute the final sharpness map as the square root of accumulated energy
        sharpness_map = np.sqrt(sharpness_map)
        sharpness_maps.append(sharpness_map)
    
    return sharpness_maps


def select_in_focus_pixels(stack, sharpness_maps):
    """Select in-focus pixels based on sharpness maps."""
    # Resize sharpness maps to match the dimensions of the original stack
    resized_sharpness_maps = [
        cv2.resize(sharpness_map, (stack[0].shape[1], stack[0].shape[0]))
        for sharpness_map in sharpness_maps
    ]
    resized_sharpness_maps = np.stack(resized_sharpness_maps, axis=0)  # Combine into 3D array
    
    # Determine the best focus layer for each pixel
    best_focus_indices = np.argmax(resized_sharpness_maps, axis=0)  # Find the layer with max sharpness

    # Create the fused image by selecting RGB values of in-focus pixels
    h, w, _ = stack[0].shape
    fused_image = np.zeros((h, w, 3), dtype=np.float32)
    for i, img in enumerate(stack):
        mask = (best_focus_indices == i)
        fused_image[mask] = img[mask]
    return fused_image


def load_image_stack(slide_objects, start_x, start_y, region_size):
    """
    Load a stack of image regions from a list of OpenSlide objects.

    Args:
        slide_objects (list): List of OpenSlide objects for the focal layers.
        start_x (int): X-coordinate of the top-left corner of the region to load.
        start_y (int): Y-coordinate of the top-left corner of the region to load.
        region_size (tuple): Size of the region to load (width, height).

    Returns:
        list: List of loaded image regions as NumPy arrays (RGB format).
    """
    images_stack = []

    for slide in slide_objects:
        # Read the region
        img_region = slide.read_region((start_x, start_y), 0, region_size)
        img_array = np.array(img_region)[..., :3]  # Convert RGBA to RGB
        images_stack.append(img_array)

    return images_stack


def complex_wavelet_fusion(slide_objects, start_x, start_y, region_size, debug_dir=None, tile_idx=None):
    """Perform complex wavelet-based fusion on a stack of images."""
    images_stack = load_image_stack(slide_objects, start_x, start_y, region_size)

    # Step 1: Perform CWT
    cwt_stack = perform_cwt_stack(images_stack)

    # Step 2: Calculate sharpness maps
    sharpness_maps = calculate_sharpness_cwt(cwt_stack)

    # Step 3: Select in-focus pixels
    fused_image = select_in_focus_pixels(images_stack, sharpness_maps)

    # Normalize intensities for display
    fused_image = cv2.normalize(fused_image, None, 0, 1, cv2.NORM_MINMAX)

    # Save debug JPEG if a directory is provided
    if debug_dir and tile_idx is not None:
        debug_path = os.path.join(debug_dir, f"tile_{tile_idx[0]}_{tile_idx[1]}.jpg")
        cv2.imwrite(debug_path, (fused_image * 255).astype(np.uint8))
        print(f"[DEBUG] Saved debug image to {debug_path}")
    
    return fused_image


def process_tile_to_memory(args):
    """Process a single tile and place it into the full WSI array."""
    species_files, data_parent, x, y, tile_size, overlap, fused_wsi_shape, debug_dir, tiffslide_use, tile_idx = args
    tile_width = min(tile_size, fused_wsi_shape[1] - x)
    tile_height = min(tile_size, fused_wsi_shape[0] - y)
    tile_region_size = (tile_width, tile_height)

    if not tiffslide_use:
        slide_objects = [
            openslide.OpenSlide(os.path.join(data_parent, file_name)) for file_name in species_files
        ]
    else:
        slide_objects = [
            tiffslide.TiffSlide(os.path.join(data_parent, file_name)) for file_name in species_files
        ]
    
    try:
        # Detect uniform tiles and skip processing
        images_stack = load_image_stack(slide_objects, x, y, tile_region_size)
        variance = np.mean([np.var(img) for img in images_stack])
        # print('variance:', variance) # debug, to check what values are there for the tiles
        if variance < 100: # proper value should be set as threshold
            return tile_idx, images_stack[0]

        # Perform fusion
        fused_tile = complex_wavelet_fusion(
            slide_objects, x, y, tile_region_size, debug_dir, tile_idx
        )
        return tile_idx, (fused_tile * 255).astype(np.uint8)
    finally:
        for slide in slide_objects:
            slide.close()


def process_wsi_with_cwt(species_files, data_parent, output_path, tile_size=512, overlap=64, max_workers=4, debug_dir=None, tiffslide_use=False):
    """Process a WSI with focal layers using CWT-based fusion."""
    # Get dimensions from the first slide
    first_slide_path = os.path.join(data_parent, species_files[0])
    
    if not tiffslide_use:
        with openslide.OpenSlide(first_slide_path) as first_slide:
            w, h = first_slide.dimensions
    else:
        with tiffslide.TiffSlide(first_slide_path) as first_slide:
            w, h = first_slide.dimensions

    # Initialize the fused WSI canvas shape (shared memory is not used here for simplicity)
    fused_wsi_shape = (h, w, 3)

    # Generate arguments for each tile
    args_list = [
        (species_files, data_parent, x, y, tile_size, overlap, fused_wsi_shape, debug_dir, tiffslide_use, (x, y))
        for y in range(0, h, tile_size - overlap)
        for x in range(0, w, tile_size - overlap)
    ]

    # Initialize an empty array to hold the final image
    fused_wsi = np.zeros(fused_wsi_shape, dtype=np.uint8)

    # Process tiles with multiprocessing
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for tile_idx, fused_tile in tqdm(executor.map(process_tile_to_memory, args_list), total=len(args_list), desc="Processing Tiles"):
            x, y = tile_idx
            tile_width = min(tile_size, fused_wsi.shape[1] - x)
            tile_height = min(tile_size, fused_wsi.shape[0] - y)
            fused_wsi[y:y + tile_height, x:x + tile_width, :] = fused_tile

    # Save the final image
    tifffile.imwrite(output_path, fused_wsi, tile=(256, 256), bigtiff=True, compression='jpeg')
    print(f"Fused WSI saved to {output_path}.")
    

if __name__ == "__main__":
    ## ARG handling
    # define arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_parent", type=str, required=True)
    parser.add_argument("--offset", type=int, required=False, default=0)
    parser.add_argument("--stop", type=int, required=False, default=1)
    parser.add_argument("--tiffslide", required=False, action='store_true', help="Use tiffslide instead of openslide.")

    # Parse arguments
    args = parser.parse_args()
    data_parent = args.data_parent
    offset = args.offset
    stop = args.stop
    tiffslide_use = args.tiffslide
    
    # this whole process work now with 3DHistech's naming convention of slides and their layers in .tif format - adjust if needed !
    slides_all = glob.glob(os.path.join(data_parent, "**", "*.tif"), recursive=True)
    species_all = np.unique( [ p.split('_Default')[0] for p in [ os.path.basename(s) for s in slides_all if 'Default' in s] ] )
    print('All species or unique slide names found in parent folder given:', species_all.shape, species_all)

    for current_species in species_all[offset:stop]:
        species_name = current_species
        species_files = sorted([f for f in slides_all if os.path.basename(f).startswith(species_name+'_Default') and 'Extended' not in f])

        print(f"Files for species or current unique slide '{species_name}':\n {species_files}")

        output_path = data_parent + f'{species_name}_edf.tif'
        
        #debug_dir = os.path.join(data_parent, "debug_tiles")
        #os.makedirs(debug_dir, exist_ok=True)
        
        process_wsi_with_cwt(species_files, data_parent, output_path, tile_size=1024, overlap=0, max_workers=24, tiffslide_use=tiffslide_use) # here switch debug dir on of off if needed 