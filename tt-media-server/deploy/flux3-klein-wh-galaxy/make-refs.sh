#!/bin/bash
# Writes the test reference images verify.sh and soak.sh send (synthetic JPEGs: 1 MP, 1600x1600, 2 MP, 4 MP) into
# $STATE/refs, with Pillow from the server image. Any real photos of those sizes work as well.
source "$(dirname "$0")/env.sh"
mkdir -p "$STATE/refs"
docker run --rm -v "$STATE/refs:/refs" --entrypoint /bin/bash $IMG -c 'source $TT_METAL_HOME/python_env/bin/activate && python - <<EOF
from PIL import Image, ImageDraw
for name, (w, h) in {"ref-1mp": (1024, 1024), "ref-1600": (1600, 1600), "ref-2mp": (1920, 1080), "ref-4mp": (2048, 2048)}.items():
    image = Image.linear_gradient("L").resize((w, h)).convert("RGB")
    draw = ImageDraw.Draw(image)
    for i in range(12):
        x, y = (i * 37 % 11) * w // 12, (i * 53 % 7) * h // 8
        draw.ellipse((x, y, x + w // 5, y + h // 5), fill=(40 * i % 255, 90 + 13 * i, 200 - 15 * i))
    draw.rectangle((w // 3, h // 2, w // 3 + w // 4, h // 2 + h // 6), fill=(220, 60, 40))
    image.save(f"/refs/{name}.jpg", quality=92)
EOF'
ls -la "$STATE/refs"
