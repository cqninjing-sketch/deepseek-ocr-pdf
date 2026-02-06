#!/usr/bin/env python3
"""
Patch the cached DeepSeek-OCR modeling file to support CPU/MPS (non-CUDA) devices.
Replaces hardcoded .cuda() calls and bfloat16 with device-aware alternatives.
"""

import os
import sys

def patch_file():
    # Search both hub cache and transformers_modules cache
    search_dirs = [
        os.path.expanduser("~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-OCR/snapshots"),
        os.path.expanduser("~/.cache/huggingface/modules/transformers_modules/deepseek-ai/DeepSeek-OCR"),
    ]
    
    model_files = []
    for cache_dir in search_dirs:
        if not os.path.exists(cache_dir):
            continue
        for root, dirs, files in os.walk(cache_dir):
            for fname in files:
                if fname == "modeling_deepseekocr.py":
                    candidate = os.path.join(root, fname)
                    # If it's a symlink, resolve and replace with real file
                    if os.path.islink(candidate):
                        real_content = open(candidate, 'r').read()
                        os.remove(candidate)
                        with open(candidate, 'w') as f:
                            f.write(real_content)
                    model_files.append(candidate)
    
    if not model_files:
        print("❌ modeling_deepseekocr.py not found in any cache.")
        sys.exit(1)
    
    for model_file in model_files:
        print(f"📄 Patching: {model_file}")
        _patch_single_file(model_file)


def _patch_single_file(model_file):
    
    with open(model_file, 'r') as f:
        content = f.read()
    
    # Check if already patched
    if 'image_dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32' in content:
        print("✅ File already patched.")
        return
    
    original = content
    
    # 1. Add model_device and image_dtype after disable_torch_init() in infer method
    content = content.replace(
        "        self.disable_torch_init()\n\n        os.makedirs(output_path",
        '        self.disable_torch_init()\n\n'
        '        # [PATCH] Detect device and dtype dynamically for CPU/MPS compatibility\n'
        '        model_device = next(self.parameters()).device\n'
        '        image_dtype = torch.bfloat16 if model_device.type == "cuda" else torch.float32\n\n'
        '        os.makedirs(output_path'
    )
    
    # 2. Fix masked_scatter_ .cuda() -> .to(images_in_this_batch.device)
    content = content.replace(
        "images_seq_mask[idx].unsqueeze(-1).cuda()",
        "images_seq_mask[idx].unsqueeze(-1).to(images_in_this_batch.device)"
    )
    
    # 3. Fix .to(torch.bfloat16) -> .to(image_dtype)
    content = content.replace(
        ".to(torch.bfloat16)",
        ".to(image_dtype)"
    )
    
    # 4. Fix .cuda() -> .to(model_device) in generate calls and decode calls
    content = content.replace(
        "input_ids.unsqueeze(0).cuda()",
        "input_ids.unsqueeze(0).to(model_device)"
    )
    content = content.replace(
        "images_crop.cuda()",
        "images_crop.to(model_device)"
    )
    content = content.replace(
        "images_ori.cuda()",
        "images_ori.to(model_device)"
    )
    content = content.replace(
        "images_seq_mask.unsqueeze(0).cuda()",
        "images_seq_mask.unsqueeze(0).to(model_device)"
    )
    
    # 5. Fix torch.autocast("cuda", ...) -> contextlib.nullcontext() for non-CUDA
    # Replace the autocast blocks with device-aware versions
    content = content.replace(
        '        if not eval_mode:\n'
        '            streamer = NoEOSTextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)\n'
        '            with torch.autocast("cuda", dtype=torch.bfloat16):\n',
        '        if not eval_mode:\n'
        '            streamer = NoEOSTextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=False)\n'
        '            with (torch.autocast("cuda", dtype=torch.bfloat16) if model_device.type == "cuda" else torch.no_grad()):\n'
    )
    
    content = content.replace(
        '        else:\n'
        '            with torch.autocast("cuda", dtype=torch.bfloat16):\n',
        '        else:\n'
        '            with (torch.autocast("cuda", dtype=torch.bfloat16) if model_device.type == "cuda" else torch.no_grad()):\n'
    )
    
    if content == original:
        print("⚠️  No changes were made. The file may have an unexpected format.")
        sys.exit(1)
    
    # Write patched file
    with open(model_file, 'w') as f:
        f.write(content)
    
    # Verify
    remaining_cuda = content.count('.cuda()')
    print(f"✅ Patch applied successfully!")
    if remaining_cuda > 0:
        print(f"⚠️  {remaining_cuda} remaining .cuda() calls (may be in comments or unused code paths)")
    else:
        print("✅ All .cuda() calls replaced.")


if __name__ == "__main__":
    patch_file()
