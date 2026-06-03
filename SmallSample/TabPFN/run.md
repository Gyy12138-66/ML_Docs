export UV_CACHE_DIR='C:\Users\user\Desktop\ML_Docs\.uv-cache'

uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py \
  --seed-start 0 \
  --seed-count 50 \
  --show-progress-bar \
  --output-prefix tabpfn_seed_0_49

  uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 50 --device cuda --output-prefix tabpfn_seed_0_49_cuda
  uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 10000 --device cuda --output-prefix tabpfn_seed_0_1000_cuda

//baseline
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py `
  --seed-start 0 `
  --seed-count 50 `
  --device cuda `
  --n-estimators 8 `
  --output-prefix baseline_tabpfn_raw_est8_seed0_49
//  log1p 对比
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py `
  --seed-start 0 `
  --seed-count 50 `
  --device cuda `
  --n-estimators 8 `
  --include-log1p `
  --output-prefix baseline_tabpfn_raw_log1p_est8_seed0_49

//n_estimators 参数优化
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 50 --device cuda --n-estimators 4  --output-prefix opt_est4_raw_seed0_49
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 50 --device cuda --n-estimators 8  --output-prefix opt_est8_raw_seed0_49
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 50 --device cuda --n-estimators 16 --output-prefix opt_est16_raw_seed0_49
uv run SmallSample/TabPFN/tabpfn_seed_cv_r2.py --seed-start 0 --seed-count 50 --device cuda --n-estimators 32 --output-prefix opt_est32_raw_seed0_49