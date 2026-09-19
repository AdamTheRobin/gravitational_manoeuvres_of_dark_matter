from PIL import Image, ImageColor, ImageEnhance

colors = {
          'K': '#ffd5ab',
          'G': '#ffe1c7',
          'F': '#eeeadd',
          'A': '#9ab0ff',
          'B': '#7895ff',
          'O': '#5c7cff',
          }


rem_colors = {'NS': '#7dffbe',
          'WD': '#dddddd',
          'BH': '#666666',
          'BD': '#964B00',
          'M': '#ff6813'}

def adjust_saturation_with_pillow(hex_color: str, factor: float) -> str:
    """
    Increase (or decrease) the saturation of a hex colour using Pillow.

    :param hex_color: A string like "#6699CC" or "6699CC"
    :param factor:     Saturation multiplier (e.g. 1.2 to +20%, 0.8 to –20%)
    :return:           New hex colour string, e.g. "#7ABFFF"
    """
    # Ensure leading '#'
    if not hex_color.startswith('#'):
        hex_color = f'#{hex_color}'
    # Parse hex → RGB tuple
    rgb = ImageColor.getrgb(hex_color)

    # Make a 1×1 image of that colour
    img = Image.new('RGB', (1, 1), rgb)
    # Enhance its “color” (saturation)
    enhancer = ImageEnhance.Color(img)
    img_vibrant = enhancer.enhance(factor)

    # Pull back out the single pixel, format as hex
    r, g, b = img_vibrant.getpixel((0, 0))
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


for key in ['G', 'K', 'F']:
    colors[key] = adjust_saturation_with_pillow(colors[key], 8)
for key in ['A', 'B', 'O']:
    colors[key] = adjust_saturation_with_pillow(colors[key], 2)


stellar_colours = rem_colors | colors
stellar_labels = list(colors.keys())