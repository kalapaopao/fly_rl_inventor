"""Run the existing green candidate detector on a saved RGB PNG."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import json
from pathlib import Path

from front_camera_preview import preview_observation
from green_light_detector import GreenLightDetector, annotate
from png_io import encode_png, read_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frame', type=Path, help='saved camera PNG')
    parser.add_argument('output', type=Path, help='new file for the annotated PNG')
    args = parser.parse_args()
    try:
        rgb = read_png(args.frame)
        result = preview_observation(
            {'rgb': rgb, 'detection_due': True}, GreenLightDetector()
        )
        png = encode_png(annotate(rgb, result))
        with args.output.open('xb') as output:
            output.write(png)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
