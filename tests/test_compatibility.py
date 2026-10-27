"""Small CPU regressions for the dependency security update; no downloads."""

import ast
import io
import pickle
import socket
import ssl
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from facenet_pytorch import MTCNN
from facenet_pytorch.models.utils.detect_face import extract_face
from torchsampler import ImbalancedDatasetSampler

from dataset import SMICMixIn, get_dataset
from dataset.dataset import CASME2MixIn, SAMMMixIn
from dataset.utils import FixSequenceTIM
from meter import Meter, confusion2fig
from model.fusion import Fusion
from model.resnext import ResNeXtBottleneck
from model.swin_transformer import Swin
from model.timesformer import TimeSFormer
from preprocess import Preprocess
from preprocess.model import MobileNet_GDConv


def small_swin(channels=3, checkpoint=False):
    return Swin(
        cfg={
            "backbone": dict(
                patch_size=(1, 2, 2), in_chans=channels, embed_dim=8,
                depths=[2, 1], num_heads=[1, 2], window_size=(2, 2, 2),
                drop_path_rate=0.0, use_checkpoint=checkpoint,
            ),
            "classifier": {"in_channels": 16},
        },
        num_classes=3,
    )


class CompatibilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        cv2.setNumThreads(1)
        # A new third-party download in a tested path must fail the test.
        cls.network = patch.object(socket.socket, "connect", side_effect=AssertionError("network disabled"))
        cls.network.start()

    @classmethod
    def tearDownClass(cls):
        cls.network.stop()

    def test_smic_features_replay_and_sampler(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ["s2_po_01", "s1_ne_01"]:
                folder = root / "SMIC_CROP" / "HS" / name[:2] / "micro" / name
                folder.mkdir(parents=True)
                for i in range(4):
                    frame = np.zeros((16, 16, 3), dtype=np.uint8)
                    frame[4:8, 4+i:8+i] = 128 + i
                    self.assertTrue(cv2.imwrite(str(folder / f"{i:03d}.bmp"), frame))
            table = SMICMixIn.get_dataset(root, subject=[1, 2])
            self.assertEqual(table["Subject"].to_list(), [1, 2])
            self.assertEqual(table["Label"].to_list(), [0, 1])
            for feature, channels in [("RGB", 3), ("GRAY", 1), ("GRAY_OF", 4), ("ONLY_OF", 3), ("RGB_OF", 6)]:
                data = get_dataset(
                    SMICMixIn, root, "linear", feature, 3, subject=[1, 2],
                    transform=[A.Resize(12, 12), A.ShiftScaleRotate(
                        border_mode=cv2.BORDER_REFLECT, p=1, shift_limit=0,
                        scale_limit=0.1, rotate_limit=10,
                    ), A.HorizontalFlip(p=1)],
                )
                video, label = data[0]
                self.assertEqual(tuple(video.shape), (3, channels, 12, 12))
                self.assertEqual(label, 0)
                self.assertTrue(torch.isfinite(video).all())
                orig = data.path2tensor([table["Paths"].iloc[0][0]] * 2)
                self.assertTrue(torch.equal(orig[0], orig[1]))
                self.assertEqual(len(list(ImbalancedDatasetSampler(data))), 2)
            empty = SMICMixIn.get_dataset(root, subject=[99])
            self.assertEqual(list(empty.columns), ["Subject", "Paths", "Label"])
            self.assertTrue(empty.empty)

    def test_excel_dataset_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            casme = root / "CASME2"
            casme.mkdir()
            pd.DataFrame({"Subject": [1], "Filename": ["sample"], "Estimated Emotion": ["happiness"]}).to_excel(
                casme / "CASME2-coding-20190701.xlsx", index=False,
            )
            self.assertEqual(CASME2MixIn.get_dataset(root, [1])["Label"].to_list(), [2])
            samm = root / "SAMM" / "SAMM_CROP"
            samm.mkdir(parents=True)
            pd.DataFrame({"Subject": [6], "Filename": ["sample"], "Estimated Emotion": ["Happiness"]}).to_excel(
                samm / "SAMM_Micro_FACS_Codes_v2.xlsx", startrow=13, index=False,
            )
            self.assertEqual(SAMMMixIn.get_dataset(root, [6])["Label"].to_list(), [2])

    def test_tim_interpolation(self):
        video = torch.randint(0, 256, (4, 1, 8, 8), dtype=torch.uint8)
        result = FixSequenceTIM(6)(video)
        self.assertEqual(tuple(result.shape), (6, 1, 8, 8))
        self.assertEqual(result.dtype, torch.uint8)

    def test_swin_forward_backward_and_checkpoint(self):
        plain, checkpointed = small_swin(), small_swin(checkpoint=True)
        checkpointed.load_state_dict(plain.state_dict())
        x = torch.randn(1, 2, 3, 8, 8)
        torch.manual_seed(1)  # Match the classifier's dropout mask in both runs.
        out = plain(x)
        torch.manual_seed(1)
        other = checkpointed(x)
        self.assertEqual(tuple(out.shape), (1, 3))
        torch.testing.assert_close(out, other)
        out.sum().backward()
        other.sum().backward()
        for a, b in zip(plain.parameters(), checkpointed.parameters()):
            if a.grad is not None:
                torch.testing.assert_close(a.grad, b.grad)

    def test_timesformer_and_resnext_operations(self):
        net = TimeSFormer(in_chans=3, image_size=(8, 8), num_classes=3,
                         num_frames=2, patch_size=4, embed_dim=16, depth=2,
                         num_heads=2, drop_path_rate=0.0)
        output = net(torch.randn(1, 2, 3, 8, 8))
        self.assertEqual(tuple(output.shape), (1, 3))
        output.sum().backward()
        block = ResNeXtBottleneck(inplanes=64, planes=32, cardinality=1)
        result = block(torch.randn(1, 64, 2, 4, 4))
        self.assertEqual(tuple(result.shape), (1, 64, 2, 4, 4))
        result.sum().backward()

    def test_fusion_and_swin_checkpoint_round_trip(self):
        for net in [small_swin(), Fusion(small_swin(3), small_swin(1), num_classes=3)]:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "weights.pth"
                state = {k: torch.ones_like(v) for k, v in net.state_dict().items() if "backbone" in k}
                torch.save({"state_dict": state, "epoch": 1}, path)
                net.load_checkpoint(path)
                for key, value in state.items():
                    torch.testing.assert_close(net.state_dict()[key], value)
            if isinstance(net, Fusion):
                output = net(torch.randn(1, 2, 4, 8, 8))
                self.assertEqual(tuple(output.shape), (1, 3))
                output.sum().backward()

    def test_reject_pickle_globals_in_repository_loaders(self):
        loaders = [
            small_swin().load_checkpoint,
            Fusion(small_swin(3), small_swin(1), num_classes=3).load_checkpoint,
            lambda path: Preprocess(device=torch.device("cpu"), ckp_dir=path),
        ]
        for load in loaders:
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "unsupported.pth"
                torch.save({"state_dict": {}, "unsupported": Path("example")}, path)
                with self.assertRaises(pickle.UnpicklingError) as failure:
                    load(path)
                self.assertIn("Weights only load failed", str(failure.exception))
        root = Path(__file__).resolve().parents[1]
        count = 0
        for name in ["model/fusion.py", "model/swin_transformer.py", "preprocess/preprocess.py"]:
            for node in ast.walk(ast.parse((root / name).read_text())):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load" and isinstance(node.func.value, ast.Name) and node.func.value.id == "torch":
                    keywords = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}
                    self.assertEqual(keywords["weights_only"], True)
                    self.assertEqual(keywords["map_location"], "cpu")
                    count += 1
        self.assertEqual(count, 3)

    def test_mtcnn_and_pillow_without_downloads(self):
        detector = MTCNN(device=torch.device("cpu"))
        boxes, probabilities = detector.detect(np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertIsNone(boxes)
        face = extract_face(Image.new("RGB", (32, 32)), [4, 4, 28, 28], image_size=16)
        self.assertEqual(tuple(face.shape), (3, 16, 16))

    def test_pillow_codecs_and_torchvision_interop(self):
        from torchvision.transforms import functional as image_transforms

        # Benign image inputs exercise decoding, resizing, and tensor conversion
        # across Pillow's major upgrade without running malformed-file PoCs.
        pixels = np.zeros((16, 32, 3), dtype=np.uint8)
        pixels[..., 0] = np.arange(32, dtype=np.uint8)
        pixels[..., 1] = 128
        image = Image.fromarray(pixels)
        tensor = image_transforms.pil_to_tensor(image)
        np.testing.assert_array_equal(
            np.asarray(image_transforms.to_pil_image(tensor)), pixels,
        )
        for codec in ["PNG", "TIFF", "JPEG"]:
            with self.subTest(codec=codec):
                encoded = io.BytesIO()
                image.save(encoded, format=codec)
                encoded.seek(0)
                with Image.open(encoded) as decoded:
                    decoded.load()
                    self.assertEqual(decoded.size, image.size)
                    self.assertEqual(decoded.mode, "RGB")
                    if codec != "JPEG":
                        np.testing.assert_array_equal(np.asarray(decoded), pixels)
                    decoded.thumbnail((8, 8))
                    self.assertEqual(decoded.size, (8, 4))
                    face = extract_face(decoded, [0, 0, 8, 4], image_size=16)
                    self.assertEqual(tuple(face.shape), (3, 16, 16))
                    self.assertTrue(torch.isfinite(face).all())

    def test_updated_trust_bundle_and_file_lock(self):
        import certifi
        from filelock import FileLock, Timeout

        # Parse the updated CA bundle without making a TLS connection.
        context = ssl.create_default_context(cafile=certifi.where())
        self.assertGreater(context.cert_store_stats()["x509_ca"], 0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "checkpoint.lock"
            owner, contender = FileLock(path), FileLock(path)
            with owner:
                with self.assertRaises(Timeout):
                    contender.acquire(timeout=0)
            with contender.acquire(timeout=0):
                self.assertTrue(contender.is_locked)

    def test_landmark_checkpoint_on_cpu(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "landmark.pth"
            source = torch.nn.DataParallel(MobileNet_GDConv(136))
            torch.save({"state_dict": source.state_dict()}, path)
            processor = Preprocess(device=torch.device("cpu"), ckp_dir=path)
            result = processor.landmark(np.zeros((24, 24, 3), dtype=np.uint8))
            self.assertEqual(result.shape, (68, 2))
            self.assertTrue(np.isfinite(result).all())

    def test_metrics_and_tensorboard_plot(self):
        import matplotlib.pyplot as plt
        meter = Meter()
        meter([0, 1, 2], [0, 1, 2], 3)
        meter.reset()
        self.assertEqual(meter.accs, [1.0])
        self.assertEqual(meter.uars, [1.0])
        self.assertEqual(meter.uf1s, [1.0])
        figure = confusion2fig(meter.best_confusion, meter.best_confusion, ["ne", "po", "sur"])
        with tempfile.TemporaryDirectory() as temp:
            from torch.utils.tensorboard import SummaryWriter
            with SummaryWriter(temp) as writer:
                writer.add_figure("confusion", figure, 0)
            self.assertTrue(list(Path(temp).glob("events.out.tfevents.*")))
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
