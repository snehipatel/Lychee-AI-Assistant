"""Process generated lychee images into transparent assets."""

from pathlib import Path
from PIL import Image

assets_dir = Path(__file__).resolve().parent.parent / "assets"
assets_dir.mkdir(exist_ok=True)

brain_dir = Path(r"C:\Users\Snehi\.gemini\antigravity-ide\brain\0fa2b8d1-e40b-49b2-bceb-ff8a3076df66")
kawaii_files = list(brain_dir.glob("cute_kawaii_lychee_*.jpg"))
chic_files = list(brain_dir.glob("cute_lychee_logo_*.jpg"))


def make_transparent_and_save(src_path: Path, dest_name: str) -> None:
    img = Image.open(src_path).convert("RGBA")
    datas = img.getdata()
    new_data = []

    for item in datas:
        r, g, b, a = item
        # If near white background, make transparent
        if r > 248 and g > 248 and b > 248:
            new_data.append((255, 255, 255, 0))
        elif r > 235 and g > 235 and b > 235:
            avg = (r + g + b) / 3.0
            alpha = int(255 * (248 - avg) / 13.0)
            new_data.append((r, g, b, max(0, min(255, alpha))))
        else:
            new_data.append(item)

    img.putdata(new_data)

    # Save full res (e.g. 512x512)
    out_path = assets_dir / dest_name
    img.save(out_path, "PNG")

    # Save 48x48 icon size
    icon_48 = img.resize((48, 48), Image.Resampling.LANCZOS)
    icon_48_path = assets_dir / dest_name.replace(".png", "_48.png")
    icon_48.save(icon_48_path, "PNG")

    # Save 64x64 icon size
    icon_64 = img.resize((64, 64), Image.Resampling.LANCZOS)
    icon_64_path = assets_dir / dest_name.replace(".png", "_64.png")
    icon_64.save(icon_64_path, "PNG")

    print(f"Processed and saved {out_path}, 48px, and 64px versions.")


if __name__ == "__main__":
    if kawaii_files:
        make_transparent_and_save(kawaii_files[-1], "lychee_cute.png")
        make_transparent_and_save(kawaii_files[-1], "lychee_icon.png")
    if chic_files:
        make_transparent_and_save(chic_files[-1], "lychee_chic.png")
