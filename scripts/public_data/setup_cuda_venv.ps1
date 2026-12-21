# Reproducible CUDA setup for KAIROS RTX GPU training (isolated venv).
# Run once when broadband bandwidth is available (torch 2.9.1+cu128 wheel is ~2.86 GB).
# Supports NVIDIA Blackwell / RTX 5050 Laptop GPU (Driver 610.74, CUDA UMD 13.3).

$ErrorActionPreference = "Stop"
$VenvDir = Join-Path $PSScriptRoot "..\..\.venv-kairos-train"
$Py = (Get-Command python).Source

if (-not (Test-Path $VenvDir)) {
    & $Py -m venv $VenvDir
}
$VPy = Join-Path $VenvDir "Scripts\python.exe"
& $VPy -m pip install --upgrade pip
& $VPy -m pip install --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128"
& $VPy -m pip install numpy scipy pandas pyarrow openpyxl scikit-learn lightgbm xgboost matplotlib pillow tifffile h5py xarray netCDF4 requests tqdm "datasets==3.6.0" huggingface_hub pyyaml

Write-Host "=== Verify CUDA ==="
& $VPy -c @"
import torch
print('torch:', torch.__version__)
print('cuda_available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('device:', torch.cuda.get_device_name(0))
    print('props:', torch.cuda.get_device_properties(0))
    x = torch.randn(512, 512, device='cuda')
    y = (x @ x).sum().item()
    print('CUDA matmul OK:', round(y, 4))
"@
