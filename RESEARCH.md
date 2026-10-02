# Sources and implementation decisions

- Dataset publisher: https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2
  CC BY-NC-SA 4.0; noncommercial portfolio/research use. Code license does not
  override dataset licensing. Normal train/validation, labeled public test,
  and unlabeled private test are distinct. Official private evaluation requires
  the publisher's benchmark server. Dataset acquisition requires a form on the
  official site; the publicly accessible community mirror is identified below.
- Mirror: https://huggingface.co/datasets/pjramg/MVTecAD2_FO
  pinned revision 9a6d209dc83082a4ab0761c4792de957f56b053f.
  Metadata retains original splits, category, illumination and public binary
  masks. Downloads are verified for image/mask dimensions and stored with hashes.
- Original PatchCore: https://github.com/amazon-science/patchcore-inspection
  Roth et al., Towards Total Recall in Industrial Anomaly Detection:
  https://arxiv.org/abs/2106.08265. This project implements a documented bounded
  variant in PyTorch, without copying the reference source or relying on FAISS
  GPU wheels on Windows. Full-dimensional exact nearest-neighbor search preserves
  scoring semantics; seeded candidate limits bound fitting memory.
- Backbone: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html
  ImageNet pretrained weights. RGB preprocessing uses ImageNet mean/std. Unlike
  classification transforms, inspection preserves the entire frame by resizing
  without center crop, avoiding cropping edge defects.

Scope: category-specific inspection under a known view, not universal object
recognition, defect-type classification or production certification. Heatmaps
represent distance/reconstruction residuals, not probabilities or causal proof.
