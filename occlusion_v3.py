import pandas as pd
import numpy as np
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
import matplotlib.pyplot as plt
import os

from paths import UNIVARIATE_DIR, MULTIVARIABLE_DIR, FIGURES_DIR, ensure_all_folders

# Ensure folders exist at the beginning
ensure_all_folders()


# ---------------------------
# User settings
file_path = "lower_limb_ischemia_2025-3_5ys_b(Sheet1).csv"  # your file
event_col = "occlusion"
time_col = "Time to occlusion (months)"
univariate_threshold = 0.2
predictor_cols = [
    'Female gender',
    'Acute limb ischemia (not related to trauma)',
    'Clinical: Acute ischemia',
    'Clinical: Chronic ischemia',
    'Com: Diabetes Mellitus',
    'Com: Heart failure',
    'Com: Renal failure (requiring dialysis)',
    'Com: Renal failure',
    'Previous: Open',
    'Previous: Endo',
    'Type of treatment: just bypass or interposition graft',
    'Proximal anastomosis: femoral',
    'Proximal anastomosis: popliteal',
    'Distal anastomosis: popliteal',
    'Distal anastomosis: distal',
    'Distal anastomosis: pedal',
    'Type of graft: PTFE',
    'Type of graft: saphenous vein (one segment)'
]

# ---------------------------
# Load data
df = pd.read_csv(file_path)

if event_col not in df.columns or time_col not in df.columns:
    raise ValueError(f"⚠ Column '{event_col}' or '{time_col}' not found in data.")

df[time_col] = df[time_col].replace(0, 0.001)

results = []

for col in predictor_cols:
    if col not in df.columns:
        print(f"⏩ Skipping missing column: {col}")
        continue

    tmp = df[[time_col, event_col, col]].dropna()

    if tmp[col].nunique() <= 1:
        print(f"⏩ Skipping {col} (no variation after NA removal)")
        continue

    if tmp[event_col].sum() == 0:
        print(f"⚠ Skipping {col}: no events in the subset")
        continue

    penalized = False
    if tmp[col].nunique() == 2:
        vals = tmp[col].unique()
        events_group1 = tmp[event_col][tmp[col] == vals[0]].sum()
        events_group2 = tmp[event_col][tmp[col] == vals[1]].sum()
        if events_group1 == 0 or events_group2 == 0:
            print(f"⚠ {col}: no events in one category — using penalized Cox regression")
            penalized = True

    cph = CoxPHFitter(penalizer=0.1) if penalized else CoxPHFitter()

    try:
        cph.fit(tmp, duration_col=time_col, event_col=event_col)
        sum_df = cph.summary
        hr = sum_df.loc[col, "exp(coef)"] if "exp(coef)" in sum_df.columns else np.exp(cph.params_[col])

        if "exp(coef) lower 95%" in sum_df.columns:
            ci_lower = sum_df.loc[col, "exp(coef) lower 95%"]
            ci_upper = sum_df.loc[col, "exp(coef) upper 95%"]
        elif "lower 95%" in sum_df.columns:
            ci_lower = np.exp(sum_df.loc[col, "lower 95%"])
            ci_upper = np.exp(sum_df.loc[col, "upper 95%"])
        elif "lower-bound" in cph.confidence_intervals_.columns:
            ci_lower = np.exp(cph.confidence_intervals_.loc[col, "lower-bound"])
            ci_upper = np.exp(cph.confidence_intervals_.loc[col, "upper-bound"])
        else:
            ci_lower = ci_upper = np.nan

        p_cox = sum_df.loc[col, "p"]
    except Exception as e:
        print(f"⚠ Cox model failed for {col}: {e}")
        hr = ci_lower = ci_upper = p_cox = np.nan

    p_logrank = np.nan
    if tmp[col].nunique() == 2:
        try:
            groups = tmp[col]
            ix = groups == groups.unique()[0]
            lr = logrank_test(
                tmp[time_col][ix], tmp[time_col][~ix],
                event_observed_A=tmp[event_col][ix],
                event_observed_B=tmp[event_col][~ix]
            )
            p_logrank = lr.p_value
        except Exception as e:
            print(f"⚠ Log-rank failed for {col}: {e}")

    results.append({
        "Predictor": col,
        "HR": hr,
        "95% CI lower": ci_lower,
        "95% CI upper": ci_upper,
        "p (Cox)": p_cox,
        "p (Log-rank)": p_logrank,
        "Penalized": penalized
    })

res_df = pd.DataFrame(results)
res_df = res_df.sort_values("p (Cox)", na_position="last")

# Save univariate results
univ_path = os.path.join(UNIVARIATE_DIR, f"{event_col}_univariate_results.csv") # define the path to the folder using the paths.py file
res_df.to_csv(univ_path, index=False)
print(res_df.to_string(index=False))

# Kaplan-Meier curves
sig_preds = res_df[(res_df["p (Log-rank)"].notna()) & (res_df["p (Log-rank)"] < 0.05)]["Predictor"]

if sig_preds.empty:
    print("⚠ No predictors with p < 0.05 in log-rank test. No KM curves will be plotted.")

for pred in sig_preds:
    unique_vals = df[pred].dropna().unique()
    if len(unique_vals) != 2:
        continue

    plt.figure()
    kmf = KaplanMeierFitter()
    for val in sorted(unique_vals):
        mask = df[pred] == val
        kmf.fit(df[time_col][mask], df[event_col][mask], label=f"{pred} = {val}")
        kmf.plot_survival_function(ci_show=True)

    plt.title(f"Kaplan-Meier Curve: {pred}")
    plt.xlabel(f"{time_col}")
    plt.ylabel("Survival probability")
    plt.grid(True)
    plt.tight_layout()
    clean_pred = pred.replace(':', '_').replace(' ', '_').replace('/', '_')
    fig_path = os.path.join(FIGURES_DIR, f"{event_col}_KM_{clean_pred}.png")  # define the path to the folder using the paths.py file
    plt.savefig(fig_path)
    plt.close()


# -------------------------------
# Multivariable Cox (Backward Stepwise)
# -------------------------------
candidate_predictors = res_df[
    (res_df["p (Log-rank)"].notna()) & 
    (res_df["p (Log-rank)"] < univariate_threshold)
]["Predictor"].tolist()

df_mv = df[[time_col, event_col] + candidate_predictors].dropna()
remaining = candidate_predictors.copy()
final_model = None

print("\n🔁 Starting backward stepwise selection...\n")

while True:
    if len(remaining) == 0:
        print("❌ No predictors left.")
        break

    cph = CoxPHFitter()
    try:
        cph.fit(df_mv[[time_col, event_col] + remaining], duration_col=time_col, event_col=event_col)
    except Exception as e:
        print(f"⚠️ Model fitting failed: {e}")
        break

    p_vals = cph.summary["p"]
    worst_p = p_vals.max()
    worst_predictor = p_vals.idxmax()

    print(f"📉 Removing predictor with highest p-value: {worst_predictor} (p = {worst_p:.4f})")

    if worst_p < 0.05:
        print("✅ All predictors have p < 0.05. Stopping.")
        final_model = cph
        break

    remaining.remove(worst_predictor)

# -------------------------------
# Output final model
# -------------------------------

# ==========
# helper function to create risk_groups based on the risk_score
# ==========

def create_risk_groups(scores, max_bins=3, labels=None):
    scores = pd.Series(scores).astype(float)
    
    # Remove NaNs
    scores = scores.dropna()
    
    # Unique score check
    unique_scores = scores.nunique()
    bins_to_try = min(max_bins, unique_scores)
    
    if bins_to_try < 2:
        # All scores are the same
        return pd.Series(["SingleGroup"] * len(scores)), [scores.min(), scores.max()]
    
    # Try qcut, but handle duplicate edges
    while bins_to_try >= 2:
        try:
            labels_used = labels or [f"Group{i+1}" for i in range(bins_to_try)]
            cats, edges = pd.qcut(scores, q=bins_to_try, labels=labels_used, retbins=True, duplicates="drop")
            return cats, edges
        except ValueError:
            bins_to_try -= 1
    
    return pd.Series(["SingleGroup"] * len(scores)), [scores.min(), scores.max()]


if final_model:
    final_model.print_summary()
    mv_path = os.path.join(MULTIVARIABLE_DIR, f"{event_col}_multivariable_results.csv") # define the path to the folder using the paths.py file
    final_model.summary.to_csv(mv_path)

    plt.title("Final Multivariable Cox Model - Log Hazard Ratios")
    plt.tight_layout()
    fig_mv = os.path.join(FIGURES_DIR, f"{event_col}_multivariable_Cox_plot.png") #use the file paths.py to define the folder
    final_model.plot()
    plt.savefig(fig_mv)
    plt.close()

    retained_predictors = final_model.summary.index.tolist()
    txt_path = os.path.join(MULTIVARIABLE_DIR, f"{event_col}_final_predictors.txt")   # define the path to the folder using the paths.py file
    with open(txt_path, "w") as f:
        for pred in retained_predictors:
            f.write(pred + "\n")

    df_mv_final = df_mv[[time_col, event_col] + candidate_predictors]
    # Use only the selected predictors + time and event columns
    predictor_cols = final_model.params_.index.tolist()
    df_assumptions = df_mv_final[[time_col, event_col] + predictor_cols]

    # Now run assumption check
    final_model.check_assumptions(df_assumptions, p_value_threshold=0.05)

    # final_model.check_assumptions(df_mv_final, p_value_threshold=0.05)

    print(f"\n✅ Multivariable results saved to {mv_path}")
print(f"🔍 {len(candidate_predictors)} predictors passed univariate threshold (p < {univariate_threshold})")
print("📈 KM curves saved for significant predictors (p < 0.05 in log-rank).")
print(f"✅ Results saved to {univ_path}")


def create_risk_groups_fixed_thresholds(scores, risk_factor_scores: dict = None, labels=None):
    """
    Create risk groups using fixed, clinically meaningful thresholds
    instead of quantile-based binning.
    """
    scores = pd.Series(scores).astype(float).dropna()
    
    if len(scores) == 0:
        return pd.Series(dtype='category'), []
    
    # Method 1: Use zero as natural threshold + additional meaningful cuts
    min_score = scores.min()
    max_score = scores.max()
    
    # Create meaningful thresholds
    if min_score < 0 and max_score > 0:
        # Natural split at zero, plus additional splits
        if max_score - min_score > 10:  # Wide range
            thresholds = [min_score, -5, 0, 5, max_score]
        else:  # Narrower range
            thresholds = [min_score, 0, max_score]
    else:
        # All positive or all negative scores
        range_size = max_score - min_score
        if range_size > 15:
            # Use tertiles for wide ranges
            thresholds = [min_score, 
                         min_score + range_size/3, 
                         min_score + 2*range_size/3, 
                         max_score]
        elif range_size > 5:
            # Binary split
            thresholds = [min_score, min_score + range_size/2, max_score]
        else:
            # Very narrow range - single group
            return pd.Series(["SingleGroup"] * len(scores), dtype='category'), [min_score, max_score]
    
    # Remove duplicate thresholds and ensure proper ordering
    thresholds = sorted(list(set(thresholds)))
    
    if len(thresholds) <= 2:
        return pd.Series(["SingleGroup"] * len(scores), dtype='category'), thresholds
    
    # Create labels
    n_groups = len(thresholds) - 1
    if labels and len(labels) >= n_groups:
        group_labels = labels[:n_groups]
    elif n_groups == 2:
        group_labels = ["Low", "High"]
    elif n_groups == 3:
        group_labels = ["Low", "Intermediate", "High"]
    elif n_groups == 4:
        group_labels = ["Very Low", "Low", "High", "Very High"]
    else:
        group_labels = [f"Group{i+1}" for i in range(n_groups)]
    
    # Assign groups using pd.cut (fixed thresholds)
    try:
        cats = pd.cut(scores, bins=thresholds, labels=group_labels, include_lowest=True)
        return cats, thresholds
    except ValueError as e:
        print(f"Fixed threshold binning failed: {e}")
        return pd.Series(["SingleGroup"] * len(scores), dtype='category'), [min_score, max_score]


def create_risk_groups_hybrid(scores, min_per_group=5, labels=None):
    """
    Hybrid approach: Try quantiles first, fall back to fixed thresholds if needed.
    Ensures minimum patients per group.
    """
    scores = pd.Series(scores).astype(float).dropna()
    n_patients = len(scores)
    
    if n_patients == 0:
        return pd.Series(dtype='category'), []
    
    # Determine maximum feasible groups based on minimum per group
    max_feasible_groups = max(1, n_patients // min_per_group)
    max_groups = min(3, max_feasible_groups)  # Cap at 3 for interpretability
    
    print(f"Patients: {n_patients}, Max feasible groups: {max_feasible_groups}, Using: {max_groups}")
    
    if max_groups == 1:
        return pd.Series(["SingleGroup"] * len(scores), dtype='category'), [scores.min(), scores.max()]
    
    # Try quantile-based first
    for n_groups in range(max_groups, 1, -1):  # Try from max down to 2
        try:
            group_labels = labels[:n_groups] if labels and len(labels) >= n_groups else (
                ["Low", "High"] if n_groups == 2 else 
                ["Low", "Intermediate", "High"] if n_groups == 3 else
                [f"Group{i+1}" for i in range(n_groups)]
            )
            
            cats, edges = pd.qcut(scores, q=n_groups, labels=group_labels, 
                                retbins=True, duplicates="drop")
            
            # Check if all groups have minimum patients
            group_counts = cats.value_counts()
            if all(count >= min_per_group for count in group_counts):
                print(f"✅ Quantile binning successful with {n_groups} groups")
                print(f"Group sizes: {group_counts.to_dict()}")
                return cats, edges
            else:
                print(f"❌ Quantile binning with {n_groups} groups has small groups: {group_counts.to_dict()}")
                
        except ValueError:
            print(f"❌ Quantile binning failed for {n_groups} groups")
            continue
    
    # Fall back to fixed thresholds
    print("🔄 Falling back to fixed thresholds")
    return create_risk_groups_fixed_thresholds(scores, labels=labels)


def create_risk_groups_clinical(scores, risk_factor_scores: dict, labels=None):
    """
    Create clinically meaningful risk groups based on the actual risk factors.
    This considers the clinical interpretation of the individual risk factors.
    """
    scores = pd.Series(scores).astype(float).dropna()
    
    if len(scores) == 0:
        return pd.Series(dtype='category'), []
    
    min_score = scores.min()
    max_score = scores.max()
    
    # Analyze the risk factors to understand the scoring
    positive_factors = {k: v for k, v in risk_factor_scores.items() if v > 0}
    negative_factors = {k: v for k, v in risk_factor_scores.items() if v < 0}
    
    print(f"Positive risk factors (increase risk): {positive_factors}")
    print(f"Protective factors (decrease risk): {negative_factors}")
    print(f"Score range: {min_score} to {max_score}")
    
    # Create clinically meaningful thresholds
    if len(negative_factors) > 0 and len(positive_factors) > 0:
        # Mixed factors - use zero as natural divider
        if max_score - min_score > 8:  # Substantial range
            # Create 3 groups: protective, neutral, high-risk
            thresholds = [min_score, min(0, min_score + (0 - min_score)/2), 
                         max(0, max_score/2), max_score]
            group_labels = ["Low Risk (Protective)", "Intermediate Risk", "High Risk"]
        else:
            # Binary split at zero
            thresholds = [min_score, 0, max_score]
            group_labels = ["Low Risk (Protective)", "High Risk"]
    else:
        # All factors same direction
        range_size = max_score - min_score
        if range_size > 10:
            # Tertiles
            thresholds = [min_score, 
                         min_score + range_size/3, 
                         min_score + 2*range_size/3, 
                         max_score]
            group_labels = ["Low Risk", "Intermediate Risk", "High Risk"]
        elif range_size > 3:
            # Binary split
            mid_point = min_score + range_size/2
            thresholds = [min_score, mid_point, max_score]
            group_labels = ["Lower Risk", "Higher Risk"]
        else:
            return pd.Series(["SingleGroup"] * len(scores), dtype='category'), [min_score, max_score]
    
    # Remove duplicates and ensure proper ordering
    thresholds = sorted(list(set(thresholds)))
    
    if len(thresholds) <= 2:
        return pd.Series(["SingleGroup"] * len(scores), dtype='category'), thresholds
    
    # Adjust labels if needed
    n_groups = len(thresholds) - 1
    if len(group_labels) != n_groups:
        group_labels = group_labels[:n_groups] if len(group_labels) > n_groups else (
            ["Low", "High"] if n_groups == 2 else 
            ["Low", "Intermediate", "High"] if n_groups == 3 else
            [f"Group{i+1}" for i in range(n_groups)]
        )
    
    try:
        cats = pd.cut(scores, bins=thresholds, labels=group_labels, include_lowest=True)
        return cats, thresholds
    except ValueError as e:
        print(f"Clinical binning failed: {e}")
        return pd.Series(["SingleGroup"] * len(scores), dtype='category'), [min_score, max_score]


# Replace your entire risk scoring section with this:

if final_model is not None:
    print("\n🧮 Generating improved risk score system...")

    # Step 1: Extract predictors and coefficients
    coefs = final_model.params_
    coefs = coefs[coefs != 0]  # remove dropped variables
    predictors = coefs.index.tolist()

    # Step 2: Normalize to integer points
    abs_max_coef = np.abs(coefs).max()
    points = np.round((coefs / abs_max_coef) * 10).astype(int)

    # Step 3: Apply scoring to dataset
    df_score = df_mv_final[[time_col, event_col] + predictors].copy()
    df_score["risk_score"] = 0

    for pred in predictors:
        # Convert categorical predictors to binary if needed
        if df_score[pred].dtype == "object":
            df_score[pred] = pd.get_dummies(df_score[pred], drop_first=True)
        df_score["risk_score"] += df_score[pred] * points[pred]

    # Step 4: Create risk_factor_scores dictionary
    risk_factor_scores = {pred: int(points[pred]) for pred in predictors}

    print(f"Risk factor scores: {risk_factor_scores}")
    print(f"Risk score distribution:")
    print(df_score["risk_score"].describe())
    print(f"Unique risk scores: {df_score['risk_score'].nunique()}")
    print(f"Risk score value counts:\n{df_score['risk_score'].value_counts().sort_index()}")

    # Step 5: Try different risk group creation methods
    print("\n" + "="*50)
    print("TRYING DIFFERENT RISK GROUP METHODS:")
    print("="*50)
    
    # Try clinical method first
    print(f"\n🔍 Trying clinical method:")
    risk_groups, bins = create_risk_groups_clinical(df_score["risk_score"], risk_factor_scores)
    
    if isinstance(risk_groups, pd.Series) and len(risk_groups.cat.categories) > 1:
        print(f"✅ Clinical method successful!")
        method_used = "clinical"
        df_score["risk_group"] = risk_groups
    else:
        print(f"❌ Clinical method only created single group")
        
        # Try hybrid method
        print(f"\n🔍 Trying hybrid method:")
        risk_groups, bins = create_risk_groups_hybrid(df_score["risk_score"])
        
        if isinstance(risk_groups, pd.Series) and len(risk_groups.cat.categories) > 1:
            print(f"✅ Hybrid method successful!")
            method_used = "hybrid"
            df_score["risk_group"] = risk_groups
        else:
            print(f"❌ Hybrid method only created single group")
            
            # Try fixed thresholds method
            print(f"\n🔍 Trying fixed thresholds method:")
            risk_groups, bins = create_risk_groups_fixed_thresholds(df_score["risk_score"])
            
            if isinstance(risk_groups, pd.Series) and len(risk_groups.cat.categories) > 1:
                print(f"✅ Fixed thresholds method successful!")
                method_used = "fixed_thresholds"
                df_score["risk_group"] = risk_groups
            else:
                print(f"❌ All methods failed, using single group")
                method_used = "single_group_fallback"
                df_score["risk_group"] = "SingleGroup"
                bins = [df_score["risk_score"].min(), df_score["risk_score"].max()]

    # Step 6: Build ranges dictionary
    if method_used != "single_group_fallback":
        ranges_dict = {}
        df_score["risk_group"] = df_score["risk_group"].astype("category")
        
        for i, label in enumerate(df_score["risk_group"].cat.categories):
            lower = bins[i]
            upper = bins[i + 1]
            if i == 0:
                ranges_dict[label] = f"[{lower:.2f}, {upper:.2f}]"
            else:
                ranges_dict[label] = f"({lower:.2f}, {upper:.2f}]"
        
        print(f"Groups: {list(df_score['risk_group'].cat.categories)}")
        print(f"Group sizes: {df_score['risk_group'].value_counts().to_dict()}")
    else:
        ranges_dict = {"SingleGroup": f"[{bins[0]:.2f}, {bins[1]:.2f}]"}

    print(f"\n📊 Final risk group ranges: {ranges_dict}")
    print(f"📈 Used method: {method_used}")

    # Step 7: Save results to files
    txt_path = os.path.join(MULTIVARIABLE_DIR, f"{event_col}_risk_factors.txt")
    with open(txt_path, "w") as risk_factors_file:
        risk_factors_file.write("Risk factor scores:\n")
        for factor, score in risk_factor_scores.items():
            risk_factors_file.write(f"{factor}: {score}\n")
        
        risk_factors_file.write(f"\nMethod used: {method_used}\n")
        risk_factors_file.write("\nRisk group ranges:\n")
        for group, r in ranges_dict.items():
            risk_factors_file.write(f"{group}: {r}\n")

    # Step 8: Create Kaplan-Meier plot by risk group
    if len(df_score["risk_group"].unique()) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        kmf = KaplanMeierFitter()

        group_categories = (df_score["risk_group"].cat.categories 
                          if hasattr(df_score["risk_group"], 'cat') 
                          else df_score["risk_group"].unique())

        for group in group_categories:
            mask = df_score["risk_group"] == group
            if mask.sum() > 0:  # Only plot if group has patients
                kmf.fit(
                    durations=df_score.loc[mask, time_col],
                    event_observed=df_score.loc[mask, event_col],
                    label=f"{group} (n={mask.sum()})"
                )
                kmf.plot_survival_function(ax=ax)

        ax.set_title(f"Kaplan-Meier Curve by Risk Group - {event_col.upper()}")
        ax.set_xlabel(f"Time ({time_col})")
        ax.set_ylabel("Event-free Probability")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()

        # Save figure
        fig_path = os.path.join(FIGURES_DIR, f"{event_col}_risk_group_km_curve.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"📈 Risk group KM plot saved to {fig_path}")
    else:
        print("⚠️ Only single group - skipping KM plot")

    # Step 9: Save risk scores CSV
    score_csv_path = os.path.join(MULTIVARIABLE_DIR, f"{event_col}_risk_scores.csv")
    df_score.to_csv(score_csv_path, index=False)
    print(f"📄 Risk scores saved to {score_csv_path}")

else:
    print("⚠️ No final model to generate risk score from.")