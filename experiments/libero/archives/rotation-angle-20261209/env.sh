angle_runtime=/gaozt-test1/sxh/Gain-HiP/runtime
angle_source=/gaozt-test1/sxh/Gain-HiP/runs/libero-rotation10-scale-wAdaH0I3
angle_run="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LIBERO_CONFIG_PATH="$angle_runtime/libero-config-LIBERO"
export PYTHONPATH="$angle_run:/root/workspace/songxuhua:$angle_runtime/LIBERO${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$angle_runtime/graphics/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$angle_runtime/numba-cache" MPLCONFIGDIR="$angle_runtime/matplotlib-cache"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false TMPDIR="$angle_run/tmp"
