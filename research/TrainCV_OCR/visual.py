"""Export an attributed comparison plate at presentation resolution."""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from runtime import MODES, LUT, overlay, softmax, outline, side_text, cab_overlay


def percent(value):
    if value > 0.999:
        return ">99,9 %"
    if value < 0.001:
        return "<0,1 %"
    return f"{100 * value:.1f} %".replace(".", ",")


def face(size, bold=False):
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for candidate in (
        font_dir / ("segoeuib.ttf" if bold else "segoeui.ttf"),
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def plate(photo, result, mode, target, classes, credit, strength=0.62):
    """Keep the original photo, including its credits, uncropped in both panels."""
    w, h = 1800, 1020
    ink = "#112B3C"
    dim = "#426072"
    teal = "#006D63"
    out = Image.new("RGB", (w, h), "#F2F6F7")
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, w, 150), fill=ink)
    title="224 + 384 + 320" if mode in ('ocr','amb') and result.auto else side_text(result.sizes)
    draw.text((50, 25), "TrainCV 7000    /    Grad-CAM    /    "+title, font=face(27, True), fill="#7CE2CE")
    draw.text((50, 65), classes[target], font=face(46, True), fill="white")
    draw.text(
        (w - 50, 29), MODES[mode], font=face(27, True), fill="#D9F0EF", anchor="ra"
    )
    prob = softmax(result.scores(mode))[target]
    draw.text(
        (w - 50, 70),
        "Оценка модели  " + percent(prob),
        font=face(33, True),
        fill="white",
        anchor="ra",
    )
    grid = result.heat(mode, target)
    pic = ImageOps.contain(photo, (837, 604), Image.Resampling.LANCZOS)
    preview=outline(pic,result.crop or result.box,photo.size)
    if mode=='ocr':preview=cab_overlay(preview,result,photo.size)
    for k, img in enumerate((preview, overlay(photo, grid, strength, pic.size,result.map_crop(mode)))):
        x = 50 + (837 + 26) * k
        draw.text(
            (x, 179), (result.caption(mode), "Grad-CAM  ·  визуальные признаки")[k], font=face(23, True), fill=teal
        )
        draw.rectangle((x, 230, x + 836, 833), fill=ink)
        out.paste(img, (x + (837 - pic.width) // 2, 230 + (604 - pic.height) // 2))
    for i, c in enumerate(LUT):
        draw.line((50 + i, 883, 50 + i, 901), fill=tuple(int(x) for x in c))
    caption = "От слабого к сильному положительному вкладу в оценку выбранной группы"
    if not grid.any():
        caption = "Положительный вклад на последнем слое не обнаружен"
    draw.text((330, 871), caption, font=face(25), fill=dim)
    draw.text((50, 940), credit[:102], font=face(23), fill=dim)
    draw.text((w - 50, 940), f"Карта {grid.shape[0]} × {grid.shape[1]}", font=face(23, True), anchor="ra", fill=teal)
    return out
