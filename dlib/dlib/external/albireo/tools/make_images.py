# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Renders the artwork of Albireo (SVG sources in web/img and resources/art) into the files
# the programs embed: the icons of the programs and of the notification area (ICO), the
# images of the installer and of the windows of the tray (PNG), and the PNG icons of the
# web application.  The outputs are kept in the repository, so that a build needs neither
# a browser nor Python; run this script after a change of the artwork:
#
#   python3 tools/make_images.py [<group>...]
#
# The groups render the outputs of one kind of artwork alone, so that the change of a few
# sources leaves the other files as they are: "programs" (albireo.ico), "tray" (the icons of
# the notification area), "tabs" (the icons of the tabs of the window of the models),
# "images" (the images of the installer and of the windows) and "web" (the PNG icons of the
# web application).  Without a group, every output is rendered.
#
# It needs the Python packages playwright (with its Chromium) and Pillow.

import asyncio
import io
import os
import sys

from PIL import Image
from playwright.async_api import async_playwright

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
WEB = os.path.join(ROOT, 'web', 'img')
ART = os.path.join(ROOT, 'resources', 'art')
OUT = os.path.join(ROOT, 'resources')

GROUPS = ('programs', 'tray', 'tabs', 'images', 'web')
# The frames of the icon of the notification area (windows/tray.cpp): at rest, lit while the service works,
# off while it does not answer, and with the mark of an update ready, at rest and lit.
TRAY_ICONS = ('tray', 'tray-busy', 'tray-off', 'tray-update', 'tray-update-busy')


async def render(page, svg_path, width, height, background='transparent'):
    svg = open(svg_path, encoding='utf-8').read()
    await page.set_viewport_size({'width': width, 'height': height})
    await page.set_content('<html><body style="margin:0;background:%s"><div style="width:%dpx;height:%dpx">%s</div>'
                           '<style>svg{width:%dpx;height:%dpx;display:block}</style></body></html>'
                           % (background, width, height, svg, width, height))
    png = await page.screenshot(omit_background=(background == 'transparent'),
                                clip={'x': 0, 'y': 0, 'width': width, 'height': height})
    return Image.open(io.BytesIO(png)).convert('RGBA')


async def icon(page, svg_path, out_path, sizes):
    images = [await render(page, svg_path, s, s) for s in sizes]
    largest = images[-1]
    largest.save(out_path, format='ICO', sizes=[(s, s) for s in sizes], append_images=images[:-1])


async def main(groups):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(device_scale_factor=1)
        app_sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]
        tray_sizes = [16, 20, 24, 32, 40, 48, 64]
        if 'programs' in groups:
            await icon(page, os.path.join(WEB, 'albireo-icon.svg'), os.path.join(OUT, 'albireo.ico'), app_sizes)
        if 'tray' in groups:
            for name in TRAY_ICONS:
                await icon(page, os.path.join(ART, name + '.svg'), os.path.join(OUT, name + '.ico'), tray_sizes)
        if 'tabs' in groups:
            # The icons of the tabs of the window of the models.
            for name in ('tab-models', 'tab-relay'):
                await icon(page, os.path.join(ART, name + '.svg'), os.path.join(OUT, name + '.ico'), tray_sizes)
        if 'images' in groups:
            # Images of the installer and of the windows, at twice their size at 96 DPI.
            (await render(page, os.path.join(ART, 'setup-side.svg'), 480, 1040)).save(
                os.path.join(OUT, 'setup-side.png'))
            (await render(page, os.path.join(WEB, 'about.svg'), 1440, 440)).save(os.path.join(OUT, 'about.png'))
            (await render(page, os.path.join(WEB, 'albireo-mark.svg'), 128, 128)).save(os.path.join(OUT, 'mark.png'))
        if 'web' in groups:
            for s in (192, 512):
                image = await render(page, os.path.join(WEB, 'albireo-icon.svg'), s, s)
                image.save(os.path.join(WEB, 'albireo-%d.png' % s))
        await browser.close()


def chosen_groups(args):
    unknown = [a for a in args if a not in GROUPS]
    if unknown:
        sys.exit('unknown group: %s (groups: %s)' % (', '.join(unknown), ', '.join(GROUPS)))
    return set(args) if args else set(GROUPS)


if __name__ == '__main__':
    asyncio.run(main(chosen_groups(sys.argv[1:])))
