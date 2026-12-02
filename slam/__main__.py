import argparse
import json

from .io import run


def main():
    parser = argparse.ArgumentParser(
        description="Track registered, calibrated RGB-D observations."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    track = sub.add_parser("track")
    track.add_argument("--observations", required=True)
    track.add_argument("--output", required=True)
    track.add_argument("--features", type=int, default=1200)
    track.add_argument(
        "--ba-window", type=int, default=3, help="0 disables local adjustment"
    )
    track.add_argument("--no-loop", action="store_true")
    track.add_argument("--keyframe-distance", type=float, default=0.28)
    args = parser.parse_args()
    if (
        args.features < 16
        or args.keyframe_distance <= 0
        or args.ba_window not in (0, 2, 3, 4, 5, 6)
    ):
        parser.error(
            "use at least 16 features, positive keyframe distance, and BA window 0 or 2–6"
        )
    print(
        json.dumps(
            run(
                args.observations,
                args.output,
                features=args.features,
                ba_window=args.ba_window,
                loop=not args.no_loop,
                keyframe_distance=args.keyframe_distance,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
