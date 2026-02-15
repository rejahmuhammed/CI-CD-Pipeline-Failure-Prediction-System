"""
CI/CD Pipeline Failure Prediction — Dataset Generator
Generates 5,000 realistic, well-separated CI/CD pipeline execution records.
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

N = 5000

def generate_dataset(n=N):
    print("=" * 60)
    print("  CI/CD Pipeline Dataset Generator")
    print("=" * 60)
    print(f"\n[INFO] Generating {n} pipeline run records...\n")

    n_fail = int(n * 0.38)
    n_succ = n - n_fail

    # ── SUCCESS group ──────────────────────────────────────────
    def succ(k):
        return dict(
            build_duration_sec      = np.clip(np.random.normal(250, 80, k),  60,  700),
            commit_frequency        = np.clip(np.random.normal(6,   2,  k),  1,   14).astype(float),
            test_pass_rate          = np.clip(np.random.normal(91,  5,  k),  72,  100),
            code_coverage           = np.clip(np.random.normal(78,  7,  k),  55,  100),
            error_count             = np.clip(np.random.normal(0.8, 0.8,k),  0,   3).astype(float),
            warning_count           = np.clip(np.random.normal(8,   5,  k),  0,   25).astype(float),
            build_queue_time_sec    = np.clip(np.random.normal(25,  10, k),  0,   90),
            cpu_usage_pct           = np.clip(np.random.normal(42,  10, k),  10,  72),
            memory_usage_pct        = np.clip(np.random.normal(46,  11, k),  10,  75),
            network_latency_ms      = np.clip(np.random.normal(45,  20, k),  5,   150),
            num_changed_files       = np.clip(np.random.normal(12,  7,  k),  1,   45).astype(float),
            num_contributors        = np.clip(np.random.normal(3,   1.5,k),  1,   8).astype(float),
            dependency_updates      = np.clip(np.random.normal(2,   1.5,k),  0,   7).astype(float),
            retry_count             = np.zeros(k),
            test_execution_time_sec = np.clip(np.random.normal(90,  30, k),  20,  250),
            infra_cost_estimate     = np.clip(np.random.normal(4,   1.5,k),  0.5, 10),
            timeout_occurred        = np.random.choice([0,1], k, p=[0.97, 0.03]),
            flaky_test_count        = np.clip(np.random.normal(0.4, 0.4,k),  0,   2).astype(float),
            artifact_size_mb        = np.clip(np.random.normal(80,  30, k),  10,  250),
            branch_type             = np.random.choice(['main','feature','develop','release'], k,
                                                       p=[0.30, 0.40, 0.18, 0.12]),
            pipeline_stage          = np.random.choice(['build','test','integration','deploy'], k,
                                                       p=[0.32, 0.38, 0.20, 0.10]),
            cloud_provider          = np.random.choice(['AWS','GCP','Azure','On-Prem'], k,
                                                       p=[0.42, 0.28, 0.24, 0.06]),
            trigger_type            = np.random.choice(['push','pull_request','scheduled','manual'], k,
                                                       p=[0.50, 0.35, 0.10, 0.05]),
            day_of_week             = np.random.randint(0, 5, k),
            hour_of_day             = np.random.randint(7, 19, k),
        )

    # ── FAILURE group ──────────────────────────────────────────
    def fail(k):
        return dict(
            build_duration_sec      = np.clip(np.random.normal(1500, 500, k),  600, 3600),
            commit_frequency        = np.clip(np.random.normal(1.5,  1,   k),  0,   4).astype(float),
            test_pass_rate          = np.clip(np.random.normal(48,   12,  k),  0,   72),
            code_coverage           = np.clip(np.random.normal(38,   10,  k),  0,   60),
            error_count             = np.clip(np.random.normal(16,   6,   k),  6,   50).astype(float),
            warning_count           = np.clip(np.random.normal(60,   20,  k),  20,  100).astype(float),
            build_queue_time_sec    = np.clip(np.random.normal(290,  100, k),  80,  600),
            cpu_usage_pct           = np.clip(np.random.normal(85,   8,   k),  65,  100),
            memory_usage_pct        = np.clip(np.random.normal(87,   7,   k),  68,  100),
            network_latency_ms      = np.clip(np.random.normal(950,  300, k),  300, 2000),
            num_changed_files       = np.clip(np.random.normal(95,   40,  k),  35,  200).astype(float),
            num_contributors        = np.clip(np.random.normal(9,    3,   k),  4,   15).astype(float),
            dependency_updates      = np.clip(np.random.normal(15,   3,   k),  8,   20).astype(float),
            retry_count             = np.clip(np.random.normal(2,    0.7, k),  1,   3).astype(float),
            test_execution_time_sec = np.clip(np.random.normal(1200, 350, k),  400, 1800),
            infra_cost_estimate     = np.clip(np.random.normal(65,   18,  k),  25,  100),
            timeout_occurred        = np.random.choice([0,1], k, p=[0.22, 0.78]),
            flaky_test_count        = np.clip(np.random.normal(8,    2.5, k),  3,   15).astype(float),
            artifact_size_mb        = np.clip(np.random.normal(1200, 400, k),  400, 2000),
            branch_type             = np.random.choice(['hotfix','feature','release','develop'], k,
                                                       p=[0.35, 0.35, 0.20, 0.10]),
            pipeline_stage          = np.random.choice(['deploy','integration','test','build'], k,
                                                       p=[0.50, 0.27, 0.15, 0.08]),
            cloud_provider          = np.random.choice(['AWS','GCP','Azure','On-Prem'], k,
                                                       p=[0.28, 0.24, 0.24, 0.24]),
            trigger_type            = np.random.choice(['push','manual','scheduled','pull_request'], k,
                                                       p=[0.45, 0.28, 0.17, 0.10]),
            day_of_week             = np.random.randint(0, 7, k),
            hour_of_day             = np.random.choice(list(range(0,7)) + list(range(19,24)), k),
        )

    base = datetime(2023, 1, 1)

    def make_df(data, label, k):
        d = {**data}
        d['failure']   = np.full(k, label, dtype=int)
        d['timestamp'] = [base + timedelta(hours=random.randint(0, 17520)) for _ in range(k)]
        return pd.DataFrame(d)

    df_s = make_df(succ(n_succ), 0, n_succ)
    df_f = make_df(fail(n_fail), 1, n_fail)

    df = pd.concat([df_s, df_f], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

    # 5 % realistic label noise
    flip_idx = np.random.choice(len(df), int(len(df) * 0.05), replace=False)
    df.loc[flip_idx, 'failure'] = 1 - df.loc[flip_idx, 'failure']

    # Force categorical columns to plain object dtype (required for CatBoost)
    cat_cols = ['branch_type', 'pipeline_stage', 'cloud_provider', 'trigger_type']
    for c in cat_cols:
        df[c] = df[c].astype(object)

    os.makedirs('dataset', exist_ok=True)
    path = 'dataset/cicd_pipeline_data.csv'
    df.to_csv(path, index=False)

    fail_pct = df['failure'].mean() * 100
    print(f"[INFO] Failure rate  : {fail_pct:.1f}%")
    print(f"[INFO] Shape         : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"[SUCCESS] Dataset saved → {path}\n")
    return df


if __name__ == '__main__':
    df = generate_dataset()
    print(df.describe(include='all').T[['count','mean','std','min','max']].to_string())










