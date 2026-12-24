# Preliminary C1/C2 run

A time-boxed run of C1 and C2 (prompt v1, unchanged) on the shared Test split. It deliberately departs from the
validation, freeze, test order, so its numbers must be reported as **preliminary** and must not be used to tune A1.

To run on the BGU cluster, copy both files to `~/traitscope-a1/`, then `sbatch ~/traitscope-a1/a1_fast.sbatch`.
From the deployed code directory: `python ~/traitscope-a1/a1_fast.py report`.
