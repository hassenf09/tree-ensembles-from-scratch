/-
  entropy_proofs.lean
  -----------------------------------------------------
  Lean 4 / Mathlib formalisation of core properties of
  binary Shannon entropy (in bits) matching the Python
  implementation in src/decision_tree_benchmark.py:

      H(p) = -p * log_2(p) - (1 - p) * log_2(1 - p)

  Note: In Mathlib, `Real.log 0 = 0`, so `p * Real.log p = 0`
  holds cleanly at the boundary points `p = 0` and `p = 1`.
-/

import Mathlib.Analysis.SpecialFunctions.Log.Base

open Real

/-- Binary Shannon entropy in bits: H(p) = -p log₂(p) - (1 - p) log₂(1 - p). -/
noncomputable def binaryEntropy (p : ℝ) : ℝ :=
  -(p * Real.logb 2 p) - ((1 - p) * Real.logb 2 (1 - p))

/-- Pure node (all negative): H(0) = 0. -/
theorem binaryEntropy_zero : binaryEntropy 0 = 0 := by
  simp [binaryEntropy, Real.logb_one]

/-- Pure node (all positive): H(1) = 0. -/
theorem binaryEntropy_one : binaryEntropy 1 = 0 := by
  simp [binaryEntropy, Real.logb_one]

/-- Symmetry: H(p) = H(1 - p). -/
theorem binaryEntropy_symm (p : ℝ) :
    binaryEntropy p = binaryEntropy (1 - p) := by
  simp [binaryEntropy]
  ring

/-- Helper lemma: for any x ∈ [0, 1], we have -(x * log₂(x)) ≥ 0. -/
private lemma neg_mul_logb_nonneg {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    0 ≤ -(x * Real.logb 2 x) := by
  have hlog : Real.logb 2 x ≤ 0 := by
    rw [Real.logb]
    apply div_nonpos_of_nonpos_of_nonneg
    · exact Real.log_nonpos hx0 hx1
    · exact le_of_lt (Real.log_pos (by norm_num : (1 : ℝ) < 2))
  have hmul : x * Real.logb 2 x ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hx0 hlog
  linarith

/-- Non-negativity: H(p) ≥ 0 for all p ∈ [0, 1]. -/
theorem binaryEntropy_nonneg {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    0 ≤ binaryEntropy p := by
  unfold binaryEntropy
  have h1 : 0 ≤ -(p * Real.logb 2 p) := neg_mul_logb_nonneg hp0 hp1
  have h2 : 0 ≤ -((1 - p) * Real.logb 2 (1 - p)) :=
    neg_mul_logb_nonneg (by linarith) (by linarith)
  linarith
