# ComfyUI-UnlimitedSVGGlue

Helper nodes for running [Unlimited-SVG](https://github.com/Nynxz/ComfyUI-UnlimitedSVG) on a hosted ComfyUI:

- `UESVGLoadImage`: image from a URL or an input-folder name, alpha flattened onto white.
- `UESVGLoadModel`: loads Baidu's official `model-00001-of-000001.safetensors` + `tokenizer.json` directly, no conversion.
- `UESVGWriteFile`: writes the SVG text to a .svg file, for [Meshsmuggler](https://github.com/UnlimitedEditing/Meshsmuggler) to return as an M3DS PNG.
