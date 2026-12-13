<img src="ios/SetSolver/Assets.xcassets/AppIcon.appiconset/icon.png" width="96" align="right" alt="App icon">

# SET Solver

Detects the cards of the card game **SET** live through a camera and shows every set currently on the table.
Runs on a Mac (webcam, iPhone as camera, videos, photos) and as a native **iPhone app** at about 30 frames per second.

![Example: nine cards detected, one set highlighted](docs/demo.jpg)

## How it works

1. **Find the cards:** A small YOLO model finds each card and its four corners, even when viewed at an angle.
2. **Read the cards:** Each card is warped flat. A second model then reads colour, shape, shading and number, and also recognises when something is not a card at all.
3. **Find the sets:** Three cards form a set if each property is either the same on all three or different on all three.

The models were trained almost entirely on **synthetic images**: all 81 cards were rebuilt as vector graphics and rendered into random scenes, with random lighting, viewing angles, shadows and blur. Testing is done on real photos.

## Try it

**On a Mac** (Python 3.14):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/live.py --list-cameras     # list cameras
.venv/bin/python scripts/live.py --source 0         # live with camera 0
.venv/bin/python scripts/live.py --source video.mov # or a video / photo / folder
```

Keys: `q` quit, space pause, `a` all sets / one at a time, Tab next set, `s` save image.

**iPhone:** Open `ios/SetSolver.xcodeproj` in Xcode, select your team under *Signing & Capabilities* (a free Apple ID is enough), connect your iPhone and press ▶ Run.
In the app, switch to the wide-angle camera with 1× / 0.5×. Tap the image to show the next set.

## Structure

| Folder | Contents |
| --- | --- |
| `setcards/` | Card model, renderer, scene generator, classifier, live pipeline, set logic |
| `scripts/` | Data generation, training, evaluation, live detection, export for iPhone |
| `models/` | Trained models (detector, classifier) |
| `ios/` | iPhone app (SwiftUI + CoreML) |
| `docs/projektplan.md` | Project plan, progress notes and measurements (in German) |

To update the models for the app: `.venv-coreml/bin/python scripts/export_coreml.py`. This needs a separate environment with Python 3.12, because coremltools is not yet available for 3.14. Then simply rebuild in Xcode.
