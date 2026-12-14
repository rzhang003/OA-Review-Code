#!/usr/bin/env python3
"""Convert an SVG to a white-background, LZW-compressed RGB TIFF.

Install: python -m pip install cairosvg Pillow
Run:     python svg_to_tif.py figure.svg
         python svg_to_tif.py figure.svg -o figure.tif --dpi 600

Default: 1200 DPI, same basename and directory as the SVG.
SVG pixels are interpreted at 96 pixels/inch; physical units retain their
print size. Fonts used by SVG text must be installed on this computer.
CairoSVG also needs the native Cairo library (see cairosvg.org/documentation).
Large figures at 1200 DPI can require substantial memory; use --dpi 600
if needed. Embedded bitmap images cannot gain detail from higher DPI.
"""

import argparse
from io import BytesIO
from pathlib import Path
import math


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='Input SVG file')
    parser.add_argument('-o', '--output', type=Path, help='Output .tif or .tiff path')
    parser.add_argument('--dpi', type=float, default=1200, help='Resolution (default: 1200)')
    args = parser.parse_args()
    if not math.isfinite(args.dpi) or args.dpi <= 0:
        parser.error('--dpi must be a positive finite number')
    if not args.input.is_file() or args.input.suffix.lower() != '.svg':
        parser.error('Input must be an existing .svg file')
    output = args.output or args.input.with_suffix('.tif')
    if output.suffix.lower() not in ('.tif', '.tiff'):
        parser.error('Output must end in .tif or .tiff')
    if output.exists():
        parser.error(f'Output already exists: {output}. Choose another output path.')

    try:
        import cairosvg
        from PIL import Image
    except (ImportError, OSError) as exc:
        parser.exit(1, f'Dependency unavailable: {exc}\n'
                    'Install: python -m pip install cairosvg Pillow\n'
                    'CairoSVG also requires the native Cairo library.\n')

    # Render at the standard SVG unit conversion, then scale the actual pixels.
    # Setting only DPI would not enlarge SVG dimensions specified in pixels.
    png = cairosvg.svg2png(url=str(args.input.resolve()), dpi=96,
                          scale=args.dpi / 96, background_color='white')
    # Only lift Pillow's pixel limit for the image we just rendered ourselves.
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(BytesIO(png)) as rendered:
            with rendered.convert('RGB') as rgb:
                output.parent.mkdir(parents=True, exist_ok=True)
                rgb.save(output, format='TIFF', compression='tiff_lzw',
                         dpi=(args.dpi, args.dpi))
                print(f'Saved: {output} ({rgb.width} x {rgb.height} pixels, {args.dpi:g} DPI)')
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit


if __name__ == '__main__':
    main()
