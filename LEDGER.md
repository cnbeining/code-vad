# Experiment ledger

Append-only: add rows at the bottom; never edit or delete one. To correct a row,
append a new row that names it in `notes`. Failed experiments get rows too.

- `commit`: the code that produced the numbers.
- `RTF`: single thread. `binary_KB`: model plus native library, in KiB.
- `holdout` results never drive a change.

| row | date | commit | model/change | FA@1%miss | FA@5%miss | ROC-AUC | onset_lag_ms | offset_lag_ms | RTF | binary_KB | notes |
|-----|------|--------|--------------|-----------|-----------|---------|--------------|---------------|-----|-----------|-------|
