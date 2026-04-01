"""
VLA Hallucination Mitigation - Local Demo Script
MSc Dissertation by Vedhagiri Alagesan | Heriot-Watt University

This script provides a command-line interface to test the GRPO-trained model
on local images with different mitigation modes.

Usage:
    python local_demo.py --image path/to/image.jpg --question "Is there a dog?"
    python local_demo.py --image path/to/image.jpg --mode grounded
    python local_demo.py --interactive
"""

import argparse
import os
import sys
from PIL import Image
import torch

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')


def load_models(lora_path: str = None):
    """Load VLA model and perception module"""
    print("Loading models...")
    
    # Import required modules
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    from ultralytics import YOLO
    
    # Load YOLOv8 for perception
    print("  Loading YOLOv8...")
    yolo = YOLO('yolov8n.pt')
    
    # Load LLaVA model with 4-bit quantization
    print("  Loading LLaVA-1.5-7B...")
    model_id = "llava-hf/llava-1.5-7b-hf"
    
    processor = AutoProcessor.from_pretrained(model_id)

    # BitsAndBytes 4-bit quantization is not supported on Windows.
    # Falling back to float16 with device_map="auto".
    # Requires ~14GB VRAM; use torch_dtype=torch.float32 if on CPU only.
    model = LlavaForConditionalGeneration.from_pretrained(
        model_id,
        device_map="auto",
        torch_dtype=torch.float16
    )
    
    # Load LoRA adapters if available
    if lora_path and os.path.exists(lora_path):
        print(f"  Loading LoRA adapters from {lora_path}...")
        from peft import PeftModel
        try:
            model = PeftModel.from_pretrained(model, lora_path)
            print("  ✅ GRPO-trained LoRA loaded!")
        except KeyError as e:
            # Key mismatch: adapter was saved with 'language_model.layers.X' but
            # current transformers wraps it as 'language_model.model.layers.X'.
            # Fix: remap keys and write a temp adapter dir for PeftModel to load.
            print(f"  ⚠️  LoRA key mismatch ({e}), attempting key remapping...")
            import safetensors.torch, shutil, tempfile

            wfile = os.path.join(lora_path, "adapter_model.safetensors")
            if not os.path.exists(wfile):
                print("  ❌ adapter_model.safetensors not found, skipping LoRA.")
            else:
                state_dict = safetensors.torch.load_file(wfile)
                remapped = {
                    k.replace("language_model.layers.", "language_model.model.layers."): v
                    for k, v in state_dict.items()
                }
                tmpdir = tempfile.mkdtemp()
                try:
                    shutil.copy(os.path.join(lora_path, "adapter_config.json"), tmpdir)
                    safetensors.torch.save_file(
                        remapped, os.path.join(tmpdir, "adapter_model.safetensors")
                    )
                    model = PeftModel.from_pretrained(model, tmpdir)
                    print("  ✅ GRPO-trained LoRA loaded with remapped keys!")
                finally:
                    shutil.rmtree(tmpdir)
    
    print("✅ Models loaded!")
    return model, processor, yolo


def detect_objects(yolo, image: Image.Image) -> dict:
    """Run YOLOv8 object detection"""
    import numpy as np
    results = yolo(np.array(image), verbose=False)[0]
    
    objects = []
    counts = {}
    
    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = results.names[cls_id]
        conf = float(box.conf[0])
        
        if conf > 0.3:
            objects.append(cls_name)
            counts[cls_name] = counts.get(cls_name, 0) + 1
    
    return {
        'objects': objects,
        'counts': counts,
        'unique': list(set(objects))
    }


def get_grounded_prompt(detections: dict) -> str:
    """Format detection results as grounding context"""
    if not detections['unique']:
        return "No objects detected."
    
    counts_str = ", ".join([f"{c} {o}(s)" for o, c in detections['counts'].items()])
    return f"Detected objects: {counts_str}"


def generate_answer(model, processor, image: Image.Image, prompt: str, max_tokens: int = 100) -> str:
    """Generate answer using VLA model"""
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.2,
            pad_token_id=processor.tokenizer.pad_token_id
        )
    
    response = processor.decode(outputs[0], skip_special_tokens=True)
    # Extract assistant response
    if "ASSISTANT:" in response:
        response = response.split("ASSISTANT:")[-1].strip()
    return response


def baseline_answer(model, processor, image: Image.Image, question: str) -> str:
    """Raw VLA answer without mitigation"""
    prompt = f"USER: <image>\n{question}\nASSISTANT:"
    return generate_answer(model, processor, image, prompt, max_tokens=50)


def grounded_answer(model, processor, image: Image.Image, question: str, context: str) -> str:
    """Answer grounded by YOLOv8 detections"""
    prompt = f"""USER: <image>
{context}

Based on the detected objects above, answer this question:
{question}

Only mention objects that were detected. If unsure, say so.
ASSISTANT:"""
    return generate_answer(model, processor, image, prompt, max_tokens=100)


def cot_answer(model, processor, image: Image.Image, question: str):
    """Chain-of-thought reasoning with self-verification"""
    prompt = f"""USER: <image>
{question}

Think step by step:
Step 1: What objects can I clearly identify in this image?
Step 2: What am I uncertain about?
Step 3: Self-verification - Am I confident in my observation?
Step 4: Final answer based only on what I can verify:

ASSISTANT:"""
    reasoning = generate_answer(model, processor, image, prompt, max_tokens=200)
    
    # Extract final answer
    answer_lower = reasoning.lower()[-50:]
    if 'yes' in answer_lower:
        answer = 'yes'
    elif 'no' in answer_lower:
        answer = 'no'
    else:
        answer = reasoning.split('.')[-1].strip()[:50]
    
    return answer, reasoning


def full_pipeline_answer(model, processor, yolo, image: Image.Image, question: str):
    """Full pipeline: Grounding + CoT"""
    # Get YOLOv8 detections
    detections = detect_objects(yolo, image)
    context = get_grounded_prompt(detections)
    
    # Combine grounding with CoT
    grounded_q = f"{context}\n\nBased on the detected objects above, {question}"
    answer, reasoning = cot_answer(model, processor, image, grounded_q)
    
    return answer, reasoning, context


def process_image(model, processor, yolo, image_path: str, question: str, mode: str):
    """Process an image with selected mode"""
    # Load image
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found: {image_path}")
        return
    
    image = Image.open(image_path).convert('RGB')
    
    print(f"\n{'='*60}")
    print(f"Image: {image_path}")
    print(f"Question: {question}")
    print(f"Mode: {mode}")
    print(f"{'='*60}\n")
    
    # Get detections for display
    detections = detect_objects(yolo, image)
    print(f"📷 YOLOv8 Detections: {get_grounded_prompt(detections)}\n")
    
    # Process based on mode
    if mode == "baseline":
        answer = baseline_answer(model, processor, image, question)
        print(f"🤖 Answer: {answer}")
    
    elif mode == "grounded":
        context = get_grounded_prompt(detections)
        answer = grounded_answer(model, processor, image, question, context)
        print(f"🤖 Grounded Answer: {answer}")
    
    elif mode == "cot":
        answer, reasoning = cot_answer(model, processor, image, question)
        print(f"💭 Reasoning:\n{reasoning}\n")
        print(f"🤖 Final Answer: {answer}")
    
    elif mode == "full":
        answer, reasoning, context = full_pipeline_answer(model, processor, yolo, image, question)
        print(f"📍 Grounding: {context}\n")
        print(f"💭 Reasoning:\n{reasoning}\n")
        print(f"🤖 Final Answer: {answer}")
    
    else:
        print(f"❌ Unknown mode: {mode}")
        return


def interactive_mode(model, processor, yolo):
    """Interactive command-line demo"""
    print("\n" + "="*60)
    print("🎯 VLA Hallucination Mitigation - Interactive Demo")
    print("="*60)
    print("\nCommands:")
    print("  load <path>  - Load an image")
    print("  mode <m>     - Set mode: baseline, grounded, cot, full")
    print("  ask <q>      - Ask a question about the current image")
    print("  help         - Show this help")
    print("  quit         - Exit\n")
    
    current_image = None
    current_mode = "full"
    
    while True:
        try:
            user_input = input(f"[{current_mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        
        if not user_input:
            continue
        
        parts = user_input.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else ""
        
        if cmd == "quit" or cmd == "exit":
            print("Goodbye!")
            break
        
        elif cmd == "help":
            print("\nCommands:")
            print("  load <path>  - Load an image")
            print("  mode <m>     - Set mode: baseline, grounded, cot, full")
            print("  ask <q>      - Ask a question about the current image")
            print("  quit         - Exit\n")
        
        elif cmd == "load":
            if not arg:
                print("Usage: load <image_path>")
            elif not os.path.exists(arg):
                print(f"❌ File not found: {arg}")
            else:
                current_image = arg
                img = Image.open(arg)
                print(f"✅ Loaded: {arg} ({img.size[0]}x{img.size[1]})")
                
                # Show detections
                detections = detect_objects(yolo, img.convert('RGB'))
                print(f"📷 Detections: {get_grounded_prompt(detections)}")
        
        elif cmd == "mode":
            if arg in ["baseline", "grounded", "cot", "full"]:
                current_mode = arg
                print(f"✅ Mode set to: {current_mode}")
            else:
                print("Valid modes: baseline, grounded, cot, full")
        
        elif cmd == "ask":
            if not current_image:
                print("❌ No image loaded. Use 'load <path>' first.")
            elif not arg:
                print("Usage: ask <question>")
            else:
                process_image(model, processor, yolo, current_image, arg, current_mode)
        
        else:
            # Treat as question if image is loaded
            if current_image:
                process_image(model, processor, yolo, current_image, user_input, current_mode)
            else:
                print(f"Unknown command: {cmd}. Type 'help' for commands.")


def main():
    parser = argparse.ArgumentParser(
        description="VLA Hallucination Mitigation - Local Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python local_demo.py --image photo.jpg --question "Is there a dog?"
  python local_demo.py --image photo.jpg --question "How many people?" --mode grounded
  python local_demo.py --interactive
  python local_demo.py --interactive --lora grpo_trained_lora
        """
    )
    
    parser.add_argument(
        "--image", "-i",
        type=str,
        help="Path to input image"
    )
    parser.add_argument(
        "--question", "-q",
        type=str,
        default="What objects are in this image?",
        help="Question to ask about the image"
    )
    parser.add_argument(
        "--mode", "-m",
        type=str,
        choices=["baseline", "grounded", "cot", "full"],
        default="full",
        help="Inference mode (default: full)"
    )
    parser.add_argument(
        "--lora", "-l",
        type=str,
        default="grpo_trained_model/grpo_trained_lora",
        help="Path to LoRA adapters (default: grpo_trained_model/grpo_trained_lora)"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    
    args = parser.parse_args()
    
    # Load models
    model, processor, yolo = load_models(args.lora)
    
    if args.interactive:
        interactive_mode(model, processor, yolo)
    elif args.image:
        process_image(model, processor, yolo, args.image, args.question, args.mode)
    else:
        print("Please provide --image or use --interactive mode")
        print("Run 'python local_demo.py --help' for usage")


if __name__ == "__main__":
    main()
