"""Channel art for Lulu's Little Mischief: profile pictures and banners from Z-Image (several seeds each, the best
one is chosen by eye). Publishes nothing; the files go to ART_OUT."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cast import LOOKS, STYLE  # noqa: E402
from common import draw_retry, log  # noqa: E402

OUT = os.environ.get("ART_OUT", "art_out")
WIDE = ("3D animated movie still, Pixar-style high quality CGI render, soft global illumination, warm cozy colors, "
        "rich detail, wide panoramic frame, ")
PROFILE = (STYLE.replace("vertical frame, ", "square frame, ") + "close-up portrait of " + LOOKS["LULU"] +
           ", big mischievous happy smile, holding a small paintbrush, a tiny dot of pink paint on her nose, her face "
           "centered and filling the middle of the frame, plain soft pastel mint background with a gentle glow, "
           "nothing else in the picture")
BANNER = (WIDE + "a playful YouTube channel banner. In the exact center, big bold rounded colorful 3D cartoon title "
          "letters that read \"Lulu's Little Mischief\". Just left of the title, " + LOOKS["LULU"] + ", peeking in "
          "with a cheeky grin and a paintbrush. Just right of the title, " + LOOKS["BISCUIT"] + ", wagging and "
          "smiling. Everything important sits in one wide horizontal band across the middle. Above and below the band "
          "only a soft pastel sky-blue wall with a few colorful paint splashes, crayons and toy blocks at the far "
          "edges")


WIDE_BANNER = (WIDE + "an ultra-wide YouTube channel banner strip. In the center, big bold rounded colorful 3D cartoon "
               "title letters on one line that read \"Lulu's Little Mischief\". On the left, " + LOOKS["LULU"] + ", "
               "waist-up, waving with a paintbrush and a cheeky grin, her whole head with the bows inside the frame. "
               "On the right, " + LOOKS["BISCUIT"] + ", head and shoulders, smiling, his whole head inside the frame. "
               "Soft pastel sky-blue wall with a few colorful paint splashes behind them")


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("ART_KIND") == "wide":
        for k in range(6):
            for size in ("2048x560", "1920x528", "1792x496"):
                try:
                    draw_retry(WIDE_BANNER, 701 + k, size, tries=2).save(os.path.join(OUT, f"wide_{k}.png"))
                    log(f"wide {k}: {size}")
                    break
                except Exception as e:  # noqa: BLE001
                    log(f"wide {size}: {str(e)[:200]}")
        return
    for k in range(4):
        draw_retry(PROFILE, 901 + k, "1024x1024").save(os.path.join(OUT, f"profile_{k}.png"))
        log(f"profile {k}")
    for k in range(4):
        img = None
        for size in ("2048x1152", "1664x936", "1280x720"):
            try:
                img = draw_retry(BANNER, 501 + k, size, tries=2)
                break
            except Exception as e:  # noqa: BLE001
                log(f"banner {size}: {str(e)[:200]}")
        if img is not None:
            img.save(os.path.join(OUT, f"banner_{k}.png"))
            log(f"banner {k}: {img.size}")


if __name__ == "__main__":
    main()
