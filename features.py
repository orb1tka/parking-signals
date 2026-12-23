"""Fixed image transforms and the temporal split. No labels enter the features."""

import hashlib
import io
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

SOURCES = {
    "CNRPark-Patches-150x150.zip": (
        "https://github.com/fabiocarrara/deep-parking/releases/download/archive/CNRPark-Patches-150x150.zip",
        "2dc9b13892595e599e1f5025ddcce08ef7287babbb978670580c60abd86c5fdb",
    ),
    "mobilenet.onnx": (
        "https://huggingface.co/onnx-community/mobilenetv3_small_100.lamb_in1k/resolve/main/onnx/model.onnx",
        "d36eea8c3298d339c232581dff18beed6651eacd607d0a531b7bdb100f8dc713",
    ),
}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def verified_file(folder: Path, filename: str) -> Path:
    url, expected = SOURCES[filename]
    target = folder / filename
    if not target.is_file():
        print(f"Downloading {filename}", flush=True)
        with urllib.request.urlopen(url, timeout=90) as response:
            data = response.read(60_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected download for {filename}. Check the source.")
        target.write_bytes(data)
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {target}")
    return target


def split_for(camera, hhmm):
    if camera == "A":
        return "train"
    if camera != "B":
        raise ValueError(camera)
    if hhmm < "1100":
        return "calibration"
    if hhmm < "1200":
        return "gap"
    return "test"


def parse_name(path):
    camera, label, file = path.split("/")
    date, hhmm, slot = file.removesuffix(".jpg").split("_")
    free = {"free": 1, "busy": 0}[label]
    return camera, date, hhmm, int(slot), free, split_for(camera, hhmm)


def texture(image):
    """Brightness, contrast, saturation and edges in four quadrants."""
    rgb = np.asarray(image.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255
    gray = rgb.mean(axis=2)
    patches = gray.reshape(2, 32, 2, 32).transpose(0, 2, 1, 3).reshape(4, 32, 32)
    return np.concatenate(
        [
            rgb.mean(axis=(0, 1)),
            rgb.std(axis=(0, 1)),
            [np.ptp(rgb, axis=2).mean()],
            patches.mean(axis=(1, 2)),
            patches.std(axis=(1, 2)),
            np.abs(np.diff(patches, axis=1)).mean(axis=(1, 2)),
            np.abs(np.diff(patches, axis=2)).mean(axis=(1, 2)),
        ]
    )


def preprocess(image):
    square = image.resize((256, 256), Image.Resampling.BICUBIC)
    crop = np.asarray(square.crop((16, 16, 240, 240)), dtype=np.float32)
    return ((crop / 255 - MEAN) / STD).transpose(2, 0, 1)


def extract(cache_dir):
    import onnxruntime as ort

    folder = Path(cache_dir)
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / "features-v1.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as arrays:
            return {k: arrays[k] for k in arrays.files}
    archive, model = [verified_file(folder, file) for file in SOURCES]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    net = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    classic, cnn = [], []
    with ZipFile(archive) as z:
        # A stall can only have one label at a given time, even across folders.
        observations = [
            (parse_name(path)[:4], path) for path in z.namelist() if path.endswith(".jpg")
        ]
        if len(observations) != 12_584 or len({key for key, _ in observations}) != 12_584:
            raise ValueError("Unexpected or duplicate observations")
        names = [path for _, path in sorted(observations)]
        for start in range(0, len(names), 32):
            batch = []
            for name in names[start : start + 32]:
                with Image.open(io.BytesIO(z.read(name))) as src:
                    image = src.convert("RGB")
                classic.append(texture(image))
                batch.append(preprocess(image))
            (logits,) = net.run(["logits"], {"pixel_values": np.stack(batch)})
            cnn.append(logits)
            if start % 1600 == 0:
                print(f"{start:>5} / {len(names)} images", flush=True)
    arrays = dict(names=np.array(names), texture=np.stack(classic), mobilenet=np.vstack(cnn))
    if not all(np.isfinite(arrays[k]).all() for k in ("texture", "mobilenet")):
        raise ValueError("Non-finite features")
    np.savez(cache, **arrays)
    return arrays


if __name__ == "__main__":
    import sys

    data = extract(sys.argv[1] if len(sys.argv) > 1 else "data")
    print({k: v.shape for k, v in data.items()})
