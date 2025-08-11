import argparse
from datetime import datetime


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate an image with Qwen-Image",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default='''Build a cover about this text: The Magic Hourglass
In the dusty attic of her grandmother's house, Marina discovered a peculiar hourglass. It wasn't like the others: its sand glowed with a golden shimmer and moved upward instead of falling down.
Intrigued, Marina held it in her hands. The moment she flipped it over, the world around her began moving in reverse. The dry leaves from the garden flew back to the trees, clouds retreated across the sky, and her cat Thomas walked backward until he disappeared through the door.
"What's happening?" Marina whispered, frightened.
When the golden sand finished rising, everything stopped. Marina found herself in the same attic, but now it was filled with light and free of dust. A young woman, who looked remarkably like her grandmother, was organizing books on a shelf.
"Ah, you've found the hourglass," said the woman, smiling. "I'm Elena, your grandmother, but fifty years ago."
Marina was speechless. Young Elena explained that the hourglass had been a gift from her own grandfather, an eccentric inventor who believed time shouldn't be a prison.
"But be careful," Elena warned. "You can only use it one more time to return to your time."
Over the next few hours, Marina got to know her young grandmother: her dreams of being a writer, her fears, her hopes. Elena showed her the manuscript of her first novel, which she had never published due to fear of rejection.
"In my time, you never told me about this," Marina said sadly.
Elena smiled wistfully. "Fear makes us keep silent about our most precious dreams."
When it was time to leave, Marina hugged her young grandmother and whispered in her ear: "Don't let fear stop you. Publish your novel."
Back in her own time, Marina found something extraordinary on her grandmother's nightstand: a published novel with Elena Martínez's name, dated fifty years ago, and a note that read: "For Marina, who taught me that time can be our ally when we have the courage to change it."
The hourglass had disappeared, but Marina smiled, knowing that some magical moments are worth more than all eternity. ''',
        help="Prompt text to condition the image generation.",
    )
    parser.add_argument(
        "-s",
        "--steps",
        type=int,
        default=50,
        help="Number of inference steps for normal generation.",
    )
    parser.add_argument(
        "-f",
        "--fast",
        action="store_true",
        help="Use Lightning LoRA for fast generation.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=195,
        help="Random seed for reproducible generation.",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=1,
        help="Number of images to generate.",
    )
    return parser


def download_lora_if_needed(lora_path):
    """Download the Lightning LoRA from Hugging Face if it doesn't exist."""
    import os
    if not os.path.exists(lora_path):
        print(f"Lightning LoRA not found at {lora_path}, downloading from Hugging Face...")
        import urllib.request
        url = "https://huggingface.co/lightx2v/Qwen-Image-Lightning/resolve/main/Qwen-Image-Lightning-8steps-V1.0.safetensors"
        try:
            urllib.request.urlretrieve(url, lora_path)
            print(f"Successfully downloaded Lightning LoRA to {lora_path}")
            return True
        except Exception as e:
            print(f"Failed to download Lightning LoRA: {e}")
            return False
    return True


def merge_lora_from_safetensors(pipe, lora_path):
    """Merge LoRA weights from safetensors file into the pipeline's transformer."""
    import torch
    import safetensors.torch
    
    lora_state_dict = safetensors.torch.load_file(lora_path)
    
    transformer = pipe.transformer
    merged_count = 0
    
    for name, param in transformer.named_parameters():
        # Remove .weight suffix if present to get base parameter name
        base_name = name.replace(".weight", "") if name.endswith(".weight") else name
        
        # Construct LoRA keys directly (no transformer prefix needed)
        lora_down_key = f"{base_name}.lora_down.weight"
        lora_up_key = f"{base_name}.lora_up.weight"
        lora_alpha_key = f"{base_name}.alpha"
        
        if lora_down_key in lora_state_dict and lora_up_key in lora_state_dict:
            lora_down = lora_state_dict[lora_down_key]
            lora_up = lora_state_dict[lora_up_key]
            
            # Get alpha value if it exists, otherwise use rank
            if lora_alpha_key in lora_state_dict:
                lora_alpha = float(lora_state_dict[lora_alpha_key])
            else:
                lora_alpha = lora_down.shape[0]  # Use rank as default
            
            rank = lora_down.shape[0]
            scaling_factor = lora_alpha / rank
            
            # Convert to float32 for computation
            lora_up = lora_up.float()
            lora_down = lora_down.float()
            
            # Apply LoRA: weight = weight + scaling_factor * (up @ down)
            delta_W = scaling_factor * torch.matmul(lora_up, lora_down)
            param.data = (param.data + delta_W.to(param.device)).type_as(param.data)
            merged_count += 1
    
    print(f"Merged {merged_count} LoRA weights into the model")
    return pipe


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    # Defer heavy imports until after parsing so `--help` is fast
    import torch
    from diffusers import DiffusionPipeline
    import os

    model_name = "Qwen/Qwen-Image"

    # Select device and dtype correctly
    if torch.backends.mps.is_available():
        print("Using MPS")
        device = "mps"
        torch_dtype = torch.bfloat16  # more stable on MPS
    elif torch.cuda.is_available():
        print("Using CUDA")
        device = "cuda"
        torch_dtype = torch.bfloat16
    else:
        print("Using CPU")
        device = "cpu"
        torch_dtype = torch.float32

    pipe = DiffusionPipeline.from_pretrained(model_name, torch_dtype=torch_dtype)
    pipe = pipe.to(device)

    # Apply Lightning LoRA if fast mode is enabled
    if args.fast:
        lora_path = "Qwen-Image-Lightning-8steps-V1.0.safetensors"
        if download_lora_if_needed(lora_path):
            print("Loading Lightning LoRA for fast generation...")
            pipe = merge_lora_from_safetensors(pipe, lora_path)
            # Use fixed 8 steps for Lightning mode
            num_steps = 8
            cfg_scale = 1.0
            print(f"Fast mode enabled: {num_steps} steps, CFG scale {cfg_scale}")
        else:
            print(f"Warning: Could not load Lightning LoRA")
            print("Falling back to normal generation...")
            num_steps = args.steps
            cfg_scale = 4.0
    else:
        num_steps = args.steps
        cfg_scale = 4.0

    positive_magic = {
        "en": "Ultra HD, 4K, cinematic composition.",
    }

    prompt = args.prompt
    negative_prompt = " "  # using an empty string if you do not have specific concept to remove

    aspect_ratios = {
        "1:1": (1328, 1328),
        "16:9": (1664, 928),
        "9:16": (928, 1664),
        "4:3": (1472, 1140),
        "3:4": (1140, 1472),
        "3:2": (1584, 1056),
        "2:3": (1056, 1584),
    }

    width, height = aspect_ratios["16:9"]
    generator_device = "cpu" if device == "mps" else device

    # Ensure we generate at least one image
    num_images = max(1, int(args.num_images))

    # Shared timestamp for this generation batch
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    saved_paths = []
    for image_index in range(num_images):
        image = pipe(
            prompt=prompt + positive_magic["en"],
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_inference_steps=num_steps,
            true_cfg_scale=cfg_scale,
            generator=torch.Generator(device=generator_device).manual_seed(args.seed + image_index),
        ).images[0]

        # Save with timestamp to avoid overwriting previous generations
        suffix = f"-{image_index+1}" if num_images > 1 else ""
        output_filename = f"image-{timestamp}{suffix}.png"
        image.save(output_filename)
        saved_paths.append(os.path.abspath(output_filename))

    # Print full path(s) of saved image(s)
    if len(saved_paths) == 1:
        print(f"\nImage saved to: {saved_paths[0]}")
    else:
        print("\nImages saved:")
        for path in saved_paths:
            print(f"- {path}")


if __name__ == "__main__":
    main()