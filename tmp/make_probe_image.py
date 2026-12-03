"""Generate a known-content test image for the vision end-to-end check."""

from PIL import Image, ImageDraw

W, H = 900, 400
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)

# Large text, readable by a 2B VLM without OCR tricks.
d.text((60, 60), "DELTA-7749", fill="black")
d.text((60, 150), "red circle below", fill="black")

# One unambiguous geometric feature.
d.ellipse((60, 230, 220, 390), outline="red", width=12)

out = "/tmp/ovq/vision_probe.png"
img.save(out)
print("wrote", out, img.size)
