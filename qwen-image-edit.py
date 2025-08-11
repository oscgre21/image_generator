import argparse
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance
import torch
from diffusers import DiffusionPipeline
import numpy as np
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Edit images using Qwen-Image with various blending techniques",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--input",
        type=str,
        required=True,
        help="Path to the input image to edit",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        required=True,
        help="Prompt text describing the desired edit",
    )
    parser.add_argument(
        "-s",
        "--strength",
        type=float,
        default=0.7,
        help="Edit strength (0.0-1.0). Lower values preserve more of the original image",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="Number of inference steps for image generation",
    )
    parser.add_argument(
        "-m",
        "--mode",
        type=str,
        choices=["blend", "overlay", "multiply", "screen"],
        default="blend",
        help="Blending mode for combining images",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        help="Output filename (default: edited-TIMESTAMP.png)",
    )
    parser.add_argument(
        "--preserve-size",
        action="store_true",
        help="Preserve original image dimensions",
    )
    parser.add_argument(
        "--edge-preserve",
        type=float,
        default=0.0,
        help="Edge preservation strength (0.0-1.0)",
    )
    return parser


def load_and_prepare_image(image_path: str) -> Image.Image:
    """Load and prepare image for processing"""
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    image = Image.open(image_path).convert("RGB")
    return image


def get_optimal_dimensions(image: Image.Image, preserve_size: bool = False) -> tuple[int, int]:
    """Calculate optimal dimensions for generation"""
    if preserve_size:
        return image.size
    
    # Standard aspect ratios supported by the model
    aspect_ratios = {
        "1:1": (1328, 1328),
        "16:9": (1664, 928),
        "9:16": (928, 1664),
        "4:3": (1472, 1140),
        "3:4": (1140, 1472),
        "3:2": (1584, 1056),
        "2:3": (1056, 1584),
    }
    
    # Find closest aspect ratio
    orig_width, orig_height = image.size
    orig_ratio = orig_width / orig_height
    
    best_match = "16:9"
    min_diff = float('inf')
    
    for name, (w, h) in aspect_ratios.items():
        ratio = w / h
        diff = abs(ratio - orig_ratio)
        if diff < min_diff:
            min_diff = diff
            best_match = name
    
    return aspect_ratios[best_match]


def extract_edges(image: Image.Image, strength: float) -> Image.Image:
    """Extract edges from image for structure preservation"""
    if strength <= 0:
        return None
    
    # Convert to grayscale for edge detection
    gray = image.convert('L')
    
    # Apply edge detection
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges = edges.filter(ImageFilter.SMOOTH_MORE)
    
    # Enhance edges based on strength
    enhancer = ImageEnhance.Contrast(edges)
    edges = enhancer.enhance(1 + strength * 2)
    
    return edges


def blend_images(original: Image.Image, generated: Image.Image, 
                mode: str, strength: float, edges: Image.Image = None) -> Image.Image:
    """Blend original and generated images using specified mode"""
    # Ensure images are same size
    if original.size != generated.size:
        generated = generated.resize(original.size, Image.Resampling.LANCZOS)
    
    if mode == "blend":
        # Simple alpha blending
        result = Image.blend(original, generated, strength)
    
    elif mode == "overlay":
        # Overlay blending (preserves highlights and shadows)
        orig_array = np.array(original).astype(float) / 255
        gen_array = np.array(generated).astype(float) / 255
        
        # Overlay formula
        mask = orig_array < 0.5
        overlay = np.zeros_like(orig_array)
        overlay[mask] = 2 * orig_array[mask] * gen_array[mask]
        overlay[~mask] = 1 - 2 * (1 - orig_array[~mask]) * (1 - gen_array[~mask])
        
        # Blend with original based on strength
        final = (1 - strength) * orig_array + strength * overlay
        result = Image.fromarray((final * 255).astype(np.uint8))
    
    elif mode == "multiply":
        # Multiply blending (darkens image)
        orig_array = np.array(original).astype(float) / 255
        gen_array = np.array(generated).astype(float) / 255
        
        multiply = orig_array * gen_array
        final = (1 - strength) * orig_array + strength * multiply
        result = Image.fromarray((final * 255).astype(np.uint8))
    
    elif mode == "screen":
        # Screen blending (lightens image)
        orig_array = np.array(original).astype(float) / 255
        gen_array = np.array(generated).astype(float) / 255
        
        screen = 1 - (1 - orig_array) * (1 - gen_array)
        final = (1 - strength) * orig_array + strength * screen
        result = Image.fromarray((final * 255).astype(np.uint8))
    
    # Apply edge preservation if requested
    if edges is not None:
        # Convert edges to RGB
        edges_rgb = edges.convert('RGB')
        # Enhance structure in result
        result = Image.blend(result, original, 0.2)  # Subtle structure preservation
    
    return result


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    
    print(f"Loading input image: {args.input}")
    try:
        original_image = load_and_prepare_image(args.input)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    
    # Get optimal dimensions
    width, height = get_optimal_dimensions(original_image, args.preserve_size)
    print(f"Target dimensions: {width}x{height}")
    
    # Extract edges if requested
    edges = None
    if args.edge_preserve > 0:
        print(f"Extracting edges with strength {args.edge_preserve}")
        edges = extract_edges(original_image, args.edge_preserve)
    
    # Setup device and model
    if torch.backends.mps.is_available():
        print("Using MPS")
        device = "mps"
        torch_dtype = torch.bfloat16
    elif torch.cuda.is_available():
        print("Using CUDA")
        device = "cuda"
        torch_dtype = torch.float16
    else:
        print("Using CPU")
        device = "cpu"
        torch_dtype = torch.float32
    
    print("Loading Qwen-Image model...")
    pipe = DiffusionPipeline.from_pretrained("Qwen/Qwen-Image", torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    
    # Generate new image based on prompt
    print(f"Generating edited image with prompt: '{args.prompt}'")
    print(f"Using {args.steps} inference steps")
    
    generator_device = "cpu" if device == "mps" else device
    positive_suffix = "Ultra HD, 4K, highly detailed, professional quality"
    
    generated_image = pipe(
        prompt=f"{args.prompt}, {positive_suffix}",
        negative_prompt=" ",
        width=width,
        height=height,
        num_inference_steps=args.steps,
        true_cfg_scale=4.0,
        generator=torch.Generator(device=generator_device).manual_seed(195),
    ).images[0]
    
    # Resize generated image to match original if needed
    if args.preserve_size and generated_image.size != original_image.size:
        print(f"Resizing generated image to match original: {original_image.size}")
        generated_image = generated_image.resize(original_image.size, Image.Resampling.LANCZOS)
    
    # Blend images
    print(f"Blending images using '{args.mode}' mode with strength {args.strength}")
    result_image = blend_images(
        original_image, 
        generated_image, 
        args.mode, 
        args.strength,
        edges
    )
    
    # Save result
    if args.output:
        output_filename = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_filename = f"edited-{timestamp}.png"
    
    result_image.save(output_filename)
    print(f"Saved edited image to: {output_filename}")
    
    # Also save the pure generated image for comparison
    comparison_filename = output_filename.replace(".png", "-generated.png")
    generated_image.save(comparison_filename)
    print(f"Saved generated image (before blending) to: {comparison_filename}")


if __name__ == "__main__":
    main()