# Third-Party Attributions

OV-DEIM is built with inspiration and/or components from the following projects. We gratefully acknowledge their contributions.

## Upstream Projects

| Project | License | Relationship to OV-DEIM |
|---|---|---|
| [YOLO-World](https://github.com/AILab-CVC/YOLO-World) | GPL-3.0 | Used as reference for open-vocabulary detection design and data augmentation strategies |
| [YOLOE](https://github.com/THU-MIG/yoloe) | AGPL-3.0 | Used as reference for open-vocabulary detection architecture |
| [RT-DETR](https://github.com/lyuwenyu/RT-DETR) | Apache-2.0 | Backbone (PResNet), encoder (HybridEncoder), and decoder components are based on RT-DETR. See copyright headers in `model/backbone/presnet.py`, `model/encoder/hybrid_encoder.py`, `model/decoder/`, and `model/criterion/`. |
| [MobileCLIP](https://github.com/apple/ml-mobileclip) | Apple Sample Code License | Text embeddings are extracted using MobileCLIP-B(LT). The MobileCLIP model itself is not included in this repository. |
| [DINOv3](https://github.com/facebookresearch/dinov3) | DINOv3 License (CC BY-NC 4.0) | Vision backbone. The DINOv3 code is included under `dinov3/`. See `dinov3/` directory for the original license. |
| [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2) | Apache-2.0 | Base DETR framework and training pipeline are built upon DEIMv2. |

## Notes

- OV-DEIM does **not** directly redistribute source files copied from YOLO-World or YOLOE. These projects were used as design references during development.
- Some components are adapted from MobileCLIP (Apple Sample Code License) and DEIMv2 (Apache-2.0), both of which are compatible with Apache-2.0.
- Files derived from RT-DETR retain the original copyright notice: `Copyright(c) 2023 lyuwenyu. All Rights Reserved.`
- The DINOv3 subdirectory (`dinov3/`) contains code from the DINOv3 project under its original license terms.
- For the full text of each upstream license, please refer to the respective project repositories linked above.
