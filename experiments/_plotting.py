import os
from pathlib import Path


def prepare_plotting():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = os.environ.get("E1_KOREAN_FONT")
    copied_font = Path("/tmp/gpt-lab-malgun.ttf")
    if not font_path and copied_font.is_file():
        font_path = str(copied_font)
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        korean_families = {"Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"}
        family = next((font.name for font in font_manager.fontManager.ttflist
                       if font.name in korean_families), None)
    if family:
        plt.rcParams["font.family"] = family
    return plt, bool(family)
