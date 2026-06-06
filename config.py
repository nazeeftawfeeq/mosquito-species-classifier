from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR       = Path("C:/CSE465")
DATASET_DIR    = BASE_DIR / "dataset" / "processed_merged"
MANIFEST_CSV   = DATASET_DIR / "manifest.csv"
DATA_224       = DATASET_DIR / "data_224"
DATA_512       = DATASET_DIR / "data_512"
OSL_DIR        = DATASET_DIR / "osl_test" / "non_mosquito"
PROJECT_DIR    = BASE_DIR / "MosquitoProject"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
RESULTS_DIR    = PROJECT_DIR / "results"
LOG_DIR        = PROJECT_DIR / "logs"

# Auto-create output dirs
for _d in [
    CHECKPOINT_DIR,
    RESULTS_DIR / "metrics",
    RESULTS_DIR / "history",
    RESULTS_DIR / "confusion_matrices",
    RESULTS_DIR / "gradcam",
    RESULTS_DIR / "onnx",
    LOG_DIR,
]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Classes ──────────────────────────────────────────────────────────────────
CLASSES = [
    "aedes_albopictus",
    "aedes_aegypti",
    "aedes_japonicus_koreicus",
    "anopheles",
    "culiseta",
    "culex",
]
NUM_CLASSES  = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}

# ─── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42

# ─── Splits ───────────────────────────────────────────────────────────────────
TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15

# ─── DataLoader ───────────────────────────────────────────────────────────────
NUM_WORKERS = 4      # .py training scripts only
PIN_MEMORY  = True   # .py training scripts only

# ─── Normalisation ────────────────────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# ─── Phase 1: Baselines ───────────────────────────────────────────────────────
CNN_BATCH    = 64;  CNN_LR   = 1e-3; CNN_EPOCHS   = 100
ENB0_BATCH   = 64;  ENB0_LR  = 1e-4; ENB0_EPOCHS  = 30
RN50_BATCH   = 32;  RN50_LR  = 1e-4; RN50_EPOCHS  = 55
VIT_BATCH    = 32;  VIT_LR   = 1e-4; VIT_EPOCHS   = 35; VIT_WEIGHT_DECAY  = 0.05
SWIN_BATCH   = 64;  SWIN_LR  = 1e-4; SWIN_EPOCHS  = 45; SWIN_WEIGHT_DECAY = 0.05
DN121_BATCH  = 32;  DN121_LR = 1e-4; DN121_EPOCHS = 50
ENB2_BATCH   = 32;  ENB2_LR  = 1e-4; ENB2_EPOCHS  = 40
CNXT_BATCH   = 64;  CNXT_LR  = 1e-4; CNXT_EPOCHS  = 50; CNXT_WEIGHT_DECAY = 0.05

# ─── Phase 1 additions: VGG-16, DeiT-Base, BEiT-Base ─────────────────────────
VGG16_BATCH = 32;  VGG16_LR = 1e-4; VGG16_EPOCHS = 40; VGG16_WEIGHT_DECAY = 1e-4
DEIT_BATCH  = 32;  DEIT_LR  = 1e-4; DEIT_EPOCHS  = 35; DEIT_WEIGHT_DECAY  = 0.05
BEIT_BATCH  = 32;  BEIT_LR  = 1e-4; BEIT_EPOCHS  = 35; BEIT_WEIGHT_DECAY  = 0.05

# ─── Phase 2: Novelty 1 – Focal Loss ─────────────────────────────────────────
FOCAL_GAMMA  = 2.0
FOCAL_ALPHA  = None   # computed from training split at runtime
FOCAL_BATCH  = 64
FOCAL_LR     = 1e-4
FOCAL_EPOCHS = 50

# ─── Phase 3: Novelty 2 – Ensemble source sampling weights (hf_w, amid_w) ────
ENS_BALANCED   = (1.0, 1.0)   # Model A – ResNet-50
ENS_HF_HEAVY   = (2.0, 0.5)   # Model B – Swin-Tiny
ENS_AMID_HEAVY = (0.5, 2.0)   # Model C – ConvNeXT-Tiny

# ─── Phase 4: Novelty 3 – Knowledge Distillation ─────────────────────────────
KD_ALPHA         = 0.3   # weight for hard-label loss (FocalLoss)
KD_BETA          = 0.7   # weight for soft-label loss (KLDiv)
KD_TEMPERATURE   = 4
KD_BATCH         = 32
KD_LR            = 1e-4
KD_EPOCHS        = 30

MOBILENET_BATCH        = 64
MOBILENET_LR           = 1e-4
MOBILENET_EPOCHS       = 40
MOBILENET_WEIGHT_DECAY = 1e-4

# ─── Phase 5: Novelty 4 – Open Set Recognition ───────────────────────────────
OSL_MSP_THRESHOLD = 0.75
OSL_WEIBULL_TAIL  = 20

# ─── Checkpoint paths ─────────────────────────────────────────────────────────
CKPT_DN121      = CHECKPOINT_DIR / "densenet121_baseline_best.pth"
CKPT_ENB2       = CHECKPOINT_DIR / "efficientnet_b2_best.pth"
CKPT_CNXT       = CHECKPOINT_DIR / "convnext_tiny_baseline_best.pth"
CKPT_CNN        = CHECKPOINT_DIR / "custom_cnn_best.pth"
CKPT_ENB0       = CHECKPOINT_DIR / "efficientnet_b0_best.pth"
CKPT_RN50_BASE  = CHECKPOINT_DIR / "resnet50_baseline_best.pth"
CKPT_VIT_BASE   = CHECKPOINT_DIR / "vit_base_baseline_best.pth"
CKPT_SWIN_BASE  = CHECKPOINT_DIR / "swin_tiny_baseline_best.pth"
CKPT_VGG16      = CHECKPOINT_DIR / "vgg16_baseline_best.pth"
CKPT_DEIT_BASE  = CHECKPOINT_DIR / "deit_base_baseline_best.pth"
CKPT_BEIT_BASE  = CHECKPOINT_DIR / "beit_base_baseline_best.pth"
CKPT_FOCAL_RN50  = CHECKPOINT_DIR / "focal_resnet50_best.pth"
CKPT_FOCAL_VIT   = CHECKPOINT_DIR / "focal_vit_base_best.pth"
CKPT_FOCAL_SWIN  = CHECKPOINT_DIR / "focal_swin_tiny_best.pth"
CKPT_FOCAL_DN121 = CHECKPOINT_DIR / "focal_densenet121_best.pth"
CKPT_FOCAL_CNXT  = CHECKPOINT_DIR / "focal_convnext_tiny_best.pth"
CKPT_ENS_A        = CHECKPOINT_DIR / "ensemble_resnet50.pth"
CKPT_ENS_B        = CHECKPOINT_DIR / "ensemble_swin_tiny.pth"
CKPT_ENS_C        = CHECKPOINT_DIR / "ensemble_convnext_tiny.pth"
CKPT_ENS_FOCAL_C  = CHECKPOINT_DIR / "ensemble_convnext_focal_c.pth"
CKPT_MOBILENET_BASE = CHECKPOINT_DIR / "mobilenetv3_small_baseline_best.pth"
CKPT_KD_TEACHER     = CHECKPOINT_DIR / "kd_teacher_best.pth"
CKPT_KD_INTER       = CHECKPOINT_DIR / "kd_student_densenet121.pth"
CKPT_KD_FINAL       = CHECKPOINT_DIR / "kd_student_mobilenetv3.pth"
CKPT_KD_QUANT       = CHECKPOINT_DIR / "kd_student_quantised.pth"
CKPT_ONNX           = RESULTS_DIR / "onnx" / "model.onnx"
