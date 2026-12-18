"""Run the existing green candidate detector on a saved RGB PNG."""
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
