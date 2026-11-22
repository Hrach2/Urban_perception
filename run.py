"""Usage:
python run.py predict                      all videos in data/videos, visual only
python run.py predict a.mp4 --mode all     chosen videos, chosen inputs
python run.py analyze                      rank labels by signal
"""
import argparse

p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
pred = sub.add_parser("predict")
pred.add_argument("videos", nargs="*")
pred.add_argument("--mode", default="visual", choices=["visual", "visual+audio", "all"])
sub.add_parser("analyze")
args = p.parse_args()

if args.cmd == "predict":
    from urban_perception.predict import predict_videos

    predict_videos(args.videos, mode=args.mode)
else:
    from urban_perception.analyze import run

    run()
