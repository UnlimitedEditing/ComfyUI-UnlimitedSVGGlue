"""Graydient glue for Unlimited-SVG: image input by URL / saved name, and SVG text out as a file."""
import gzip
import io
import os
import urllib.request

import numpy as np
import torch
from PIL import Image, ImageOps


class UESVGLoadImage:
    """Outputs the image (alpha flattened onto white) and the preview height for the SVG renderer."""

    @classmethod
    def INPUT_TYPES(cls):
        size = ("INT", {"default": 0, "min": 0, "max": 2048})
        return {"required": {
            "init_image_url": ("STRING", {"default": ""}),
            "init_image_filename": ("STRING", {"default": ""}),
            "width": size,
            "height": size,
            "image1": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("image", "preview_height")
    FUNCTION = "load"
    CATEGORY = "unlimited_svg_glue"

    def load(self, init_image_url, init_image_filename, width, height, image1=""):
        # image1 arrives as a file name in the input folder (or a URL), and is the one a caller chose on purpose
        first = (image1 or "").strip()
        url = (init_image_url or "").strip()
        name = (init_image_filename or "").strip()
        if first:
            url, name = (first, "") if first.startswith(("http://", "https://")) else ("", first)
        if url:
            # Never log or re-raise with the URL: Telegram image URLs carry a bot token.
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    img = Image.open(io.BytesIO(r.read()))
                    img.load()
            except Exception as e:
                raise RuntimeError(f"Could not download the input image ({type(e).__name__}).") from None
        elif name:
            import folder_paths
            path = name if os.path.isfile(name) else os.path.join(folder_paths.get_input_directory(), name)
            if not os.path.isfile(path):
                raise RuntimeError("The named input image was not found on this machine.")
            img = Image.open(path)
        else:
            raise RuntimeError("Unlimited-SVG needs an input image (attach one, or use /image1:NAME).")

        img = ImageOps.exif_transpose(img).convert("RGBA")
        flat = Image.new("RGBA", img.size, (255, 255, 255, 255))
        flat.alpha_composite(img)
        arr = np.asarray(flat.convert("RGB"), dtype=np.float32) / 255.0

        w, h = flat.size
        if height:
            out_h = height
        elif width:
            out_h = round(width * h / w)
        else:
            out_h = min(max(h, 1024), 2048)
        out_h = min(max(out_h, 128), 2048)
        return (torch.from_numpy(arr.copy()).unsqueeze(0), out_h - out_h % 2)


class UESVGLoadModel:
    """Loads Baidu's own checkpoint (sharded experts, no tokenizer inside) for Nynxz/ComfyUI-UnlimitedSVG.

    That pack's stock-CLIPLoader route needs a converted file with the tokenizer embedded. Its loader stacks the
    experts itself, so adding the tokenizer bytes in memory is all the official file needs.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "weights": ("STRING", {"default": "unlimited_svg/model.safetensors"}),
            "tokenizer": ("STRING", {"default": "unlimited_svg/tokenizer.json"}),
        }}

    RETURN_TYPES = ("CLIP",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    CATEGORY = "unlimited_svg_glue"

    def load(self, weights, tokenizer):
        import comfy.sd
        import comfy.utils
        import folder_paths
        root = os.path.join(folder_paths.models_dir, "text_encoders")
        paths = [os.path.join(root, *p.split("/")) for p in (weights, tokenizer)]
        for p in paths:
            if not os.path.isfile(p):
                raise RuntimeError(f"Unlimited-SVG file missing: {os.path.basename(p)}")
        sd = comfy.utils.load_torch_file(paths[0], safe_load=True)
        with open(paths[1], "rb") as f:
            sd["unlimited_svg_tokenizer_json"] = torch.frombuffer(bytearray(gzip.compress(f.read())), dtype=torch.uint8)
        # The pack replaces this function with one that recognises its checkpoint.
        if not getattr(comfy.sd.load_text_encoder_state_dicts, "_unlimited_svg", False):
            raise RuntimeError("ComfyUI-UnlimitedSVG is not loaded, so its checkpoint can't be read.")
        return (comfy.sd.load_text_encoder_state_dicts(
            [sd], embedding_directory=folder_paths.get_folder_paths("embeddings"),
            disable_dynamic=True),)  # 6.3 GB: held on the GPU whole, since every token runs every layer


class UESVGWriteFile:
    """Writes the SVG text to a .svg file and returns its path, for Meshsmuggler's M3DS packer.

    With raw_text (the model's untouched output) connected, a drawing that ran out of tokens gets a trailing
    `<!-- ue:cut-off -->` comment, so an app can say so: the closed SVG alone looks complete.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})},
                "optional": {"raw_text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file_path",)
    FUNCTION = "write"
    CATEGORY = "unlimited_svg_glue"

    def write(self, text, raw_text=None):
        import folder_paths
        if raw_text and "</svg>" not in raw_text:
            text = text.rstrip() + "\n<!-- ue:cut-off -->\n"
        folder = os.path.join(folder_paths.get_temp_directory(), "uesvg")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, "unlimited.svg")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return (path,)


NODE_CLASS_MAPPINGS = {"UESVGLoadImage": UESVGLoadImage, "UESVGLoadModel": UESVGLoadModel,
                       "UESVGWriteFile": UESVGWriteFile}
NODE_DISPLAY_NAME_MAPPINGS = {"UESVGLoadImage": "UE SVG Load Image", "UESVGLoadModel": "UE SVG Load Model",
                              "UESVGWriteFile": "UE SVG Write File"}
