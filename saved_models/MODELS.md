# Saved models

Trained on the leak-free group split (Dataset 1), classes: crack, dent, scratch, corrosion, other.
Each `.pt` file is a PyTorch `state_dict`. Rebuild the network with `build_model(name, 5)` from `ml/models.py`, then `model.load_state_dict(torch.load(path))`.
Input size: 160 px for every model except `custom_cnn` (128 px). Per-run settings are in `results/<name>/metrics.json`.

| Model | Test accuracy | Macro F1 | AUC | Params | Train time | File |
|---|---|---|---|---|---|---|
| resnet50 | 92.43% | 0.891 | 0.985 | 24.0M | 12.2 min | resnet50.pt |
| inception_v3 | 92.40% | 0.901 | 0.987 | 22.3M | 10.8 min | inception_v3.pt |
| mobilenetv3 | 92.18% | 0.906 | 0.986 | 4.5M | 9.5 min | mobilenetv3.pt |
| resnet18 | 91.96% | 0.856 | 0.985 | 11.3M | 8.1 min | resnet18.pt |
| vgg19 | 91.82% | 0.890 | 0.982 | 20.2M | 40.7 min | vgg19.pt |
| efficientnet_b0 | 91.57% | 0.904 | 0.984 | 4.3M | 10.2 min | efficientnet_b0.pt |
| vgg16 | 90.77% | 0.847 | 0.984 | 14.8M | 24.9 min | vgg16.pt |
| custom_cnn (original settings, under-fit: train 86.3%) | 81.56% | 0.729 | 0.958 | 1.2M | 11.4 min | custom_cnn.pt |

**Use `custom_cnn_tuned.pt` (85.10%, listed below) as the custom CNN of the final results;** `custom_cnn.pt` is kept as the "before tuning" reference.

## Tuned models (hyper-parameter tuning, report section 6)
Chosen by validation accuracy, then evaluated once on the same test split as the table above. Loaded and re-tested from these exact files: they reproduce the logged test accuracy.

| Model | Setting changed | Val acc | Test accuracy | Macro F1 | AUC | Params | Input | File |
|---|---|---|---|---|---|---|---|---|
| vgg16 (tuned) | backbone learning-rate multiplier 0.05 -> 0.15 | 91.53% | 91.33% (was 90.77%; within noise) | 0.844 | 0.984 | 14.8M | 160 px | vgg16_tuned.pt |
| custom_cnn (tuned) | 30 epochs (was 20), dropout 0.2 (was 0.4) | 86.25% | 85.10% (was 81.56%) | 0.803 | 0.969 | 1.2M | 128 px | custom_cnn_tuned.pt |

Load the same way: `build_model("vgg16", 5)` / `build_model("custom_cnn", 5)`, then `load_state_dict(torch.load(path, weights_only=True))`. The other tuning trials' weights stay only in `%LOCALAPPDATA%\aircraft_defect\checkpoints\tune_*.pt`.

## Hybrid model (transfer learning, frozen backbones)
`hybrid_resnet50_inception_v3_head.pt` - ResNet50 + Inception V3, both with the standard ImageNet weights and **frozen**, pooled features concatenated, one shared head (the file holds only the trained head, 4 MB; the backbones come from ImageNet). Test accuracy **86.61%**, macro F1 0.821, AUC 0.971 (original settings; no tuning change helped). Re-tested end to end: 86.64% on the 4,094 test crops. Report section 6b.
```python
model = build_model("resnet50+inception_v3_frozen", 5, pretrained=True)      # ImageNet backbones downloaded/cached by torchvision
model.load_state_dict(torch.load("saved_models/hybrid_resnet50_inception_v3_head.pt", weights_only=True), strict=False)   # loads the head
```

## Hybrid model, fine-tuned (both backbones trained end to end, transfer learning)
`hybrid_resnet50_inception_v3_finetuned.pt` (177 MB, full weights of both networks + head) - ResNet50 + Inception V3 starting from ImageNet weights, original settings (the two tuning trials did not clear the validation rule). Test accuracy **92.84%**, macro F1 0.903, AUC 0.988 (the two single parts: 92.43% and 92.40%, so about as good, not proven better). Re-tested from the saved file: 92.84% on the 4,094 test crops, exactly as logged. Report section 6b.
```python
model = build_model("resnet50+inception_v3", 5, pretrained=True)    # pretrained=True is REQUIRED: torchvision's Inception V3 only applies its input conversion when built with ImageNet weights
model.load_state_dict(torch.load("saved_models/hybrid_resnet50_inception_v3_finetuned.pt", weights_only=True))
```
The same applies to `inception_v3.pt` and any model containing Inception V3: build with `pretrained=True` (the default of `build_model`), never `pretrained=False`.

## incomplete/
`vgg19_partial_best_of_first_3_epochs.pt` - an old VGG19 run stopped after epoch 3 of 10 (val acc 0.8845). **Superseded by the finished `vgg19.pt` above (10/10 epochs, test results available). Safe to delete; do not report it.**

Originals also remain in `%LOCALAPPDATA%\aircraft_defect\checkpoints`.
