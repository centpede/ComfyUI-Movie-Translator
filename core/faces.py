"""Who can be seen while a voice speaks: find faces, group them, and match the groups to the speakers of the film."""
import numpy as np

from . import config

VERSION = 1
MODELS = ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx")
SMALLEST = .117          # height of a face, as a share of the picture
STEPS = (.5, .54, .58, .62, .66, .7, .74)   # how different two pictures of one face may be. The film decides which one fits.
FEW = 3                  # lines in which a face must be seen before it can belong to a voice
SURE, SECOND = .15, .35  # how much more often than usual a face is seen while its voice speaks


class Finder:
    """OpenCV with two small models. Without them there are pictures of the scenes, but no faces."""

    def __init__(self):
        import cv2
        folder = config.MODELS / "MovieTranslator"
        missing = [name for name in MODELS if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{', '.join(missing)} not found in {folder}")
        self.cv2 = cv2
        # From memory, because OpenCV cannot open paths with special characters on Windows
        find, compare = (np.frombuffer((folder / name).read_bytes(), "uint8") for name in MODELS)
        empty = np.zeros(0, "uint8")
        self.detector = cv2.FaceDetectorYN.create("onnx", find, empty, (320, 320), .75)
        self.recognizer = cv2.FaceRecognizerSF.create("onnx", compare, empty)

    def __call__(self, picture):
        """Faces in an RGB picture as rows of 4 box values, 10 landmarks, 1 score and 128 features."""
        image = self.cv2.cvtColor(picture, self.cv2.COLOR_RGB2BGR)
        h, w = image.shape[:2]
        self.detector.setInputSize((w, h))
        _, found = self.detector.detect(image)
        rows = []
        for face in found if found is not None else []:
            if face[3] < SMALLEST * h:
                continue
            v = self.recognizer.feature(self.recognizer.alignCrop(image, face))[0]
            rows.append(np.concatenate([face[:15], v / max(1e-9, float(np.linalg.norm(v)))]))
        return np.array(rows, "float32").reshape(-1, 143)


def match(seen, speakers, total):
    """seen: {group: set of lines}, speakers: {line: speaker}. Returns ({speaker: group}, how clear the picture is)."""
    from scipy.optimize import linear_sum_assignment
    lines = {}
    for n, s in speakers.items():
        if n in total:
            lines.setdefault(s, set()).add(n)
    names, groups = sorted(s for s in lines if len(lines[s]) >= FEW), sorted(g for g in seen if len(seen[g]) >= FEW)
    if not names or not groups:
        return {}, 0.
    everything = set().union(*lines.values())
    lift = np.array([[len(seen[g] & lines[s]) / len(lines[s]) - len(seen[g] & everything - lines[s]) / max(1, len(everything - lines[s]))
                      for g in groups] for s in names])
    result, clear = {}, 0.
    for i, j in zip(*linear_sum_assignment(-lift)):
        if lift[i, j] >= SURE and len(seen[groups[j]] & lines[names[i]]) >= FEW:
            result[names[i]] = groups[j]
            clear += lift[i, j] * len(lines[names[i]])
    # The recognition sometimes gives one person two numbers. Both may show the same face.
    for i, s in enumerate(names):
        j = int(np.argmax(lift[i]))
        if s not in result and lift[i, j] >= SECOND and len(seen[groups[j]] & lines[s]) >= FEW:
            result[s] = groups[j]
    return result, clear / len(everything)


def assign(features, owners, speakers):
    """features: one row per face, owners: the line of each face. Returns (group of each face, {speaker: group})."""
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(features) < 2:
        return np.zeros(len(features), int), {}
    tree, best = linkage(np.asarray(features, "float64"), "average", metric="cosine"), None
    for step in STEPS:
        labels = fcluster(tree, step, "distance")
        seen = {}
        for g, n in zip(labels, owners):
            seen.setdefault(int(g), set()).add(n)
        found, clear = match(seen, speakers, set(owners))
        if best is None or clear > best[0]:
            best = clear, labels, found
    return best[1], best[2]
