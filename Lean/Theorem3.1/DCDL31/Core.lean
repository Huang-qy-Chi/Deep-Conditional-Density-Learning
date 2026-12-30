module

public import Mathlib.MeasureTheory.Integral.DominatedConvergence
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.MeasureTheory.Integral.Bochner.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Series
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.GCongr
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.NormNum

@[expose] public section
set_option autoImplicit false
noncomputable section
open MeasureTheory Set
namespace DCDL31

/-- Convexity remainder of the exponential function. -/
def gap (x : ℝ) : ℝ := Real.exp x - 1 - x

private lemma gap_compare {x A C : ℝ}
    (hs : ∀ t ∈ Icc (0 : ℝ) 1, A * (t * x) * x ≤ C * (Real.exp (t * x) - 1) * x) :
    A * x ^ 2 ≤ 2 * C * gap x := by
  let f := fun t : ℝ => 2 * C * (Real.exp (t * x) - 1 - t * x) - A * (t * x) ^ 2
  have hd (t : ℝ) : HasDerivAt f
      (2 * (C * (Real.exp (t * x) - 1) * x - A * (t * x) * x)) t := by
    have hx := (hasDerivAt_id' t).mul_const x
    convert ((((hx.exp.sub_const 1).sub hx).const_mul (2 * C)).sub
      ((hx.pow 2).const_mul A)) using 1
    ring
  have hm : MonotoneOn f (Icc (0 : ℝ) 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    · exact fun t _ => (hd t).continuousAt.continuousWithinAt
    · exact fun t _ => (hd t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [(hd t).deriv]
      exact mul_nonneg (by norm_num) (sub_nonneg.mpr (hs t (interior_subset ht)))
  have hh := hm (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simpa [f, gap, sub_nonneg] using hh

private lemma segment_abs {x A t : ℝ} (h : |x| ≤ A) (ht : t ∈ Icc (0 : ℝ) 1) :
    |t * x| ≤ A := by
  rw [abs_mul, abs_of_nonneg ht.1]
  exact (mul_le_of_le_one_left (abs_nonneg x) ht.2).trans h

private lemma exp_one_upper (y : ℝ) : Real.exp y - 1 ≤ Real.exp y * y := by
  have h := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-y)) (Real.exp_pos y).le
  rw [← Real.exp_add, neg_add_cancel, Real.exp_zero] at h
  linarith

/-- obligation: LEM-31-GAP
Two-sided curvature on a bounded interval, without a sign restriction on x. -/
theorem gap_bounds {x A : ℝ} (h : |x| ≤ A) :
    (Real.exp (-A) / 2) * x ^ 2 ≤ gap x ∧ gap x ≤ (Real.exp A / 2) * x ^ 2 := by
  have hA := (abs_nonneg x).trans h
  have hs (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) :
      Real.exp (-A) * (t * x) * x ≤ (Real.exp (t * x) - 1) * x ∧
      (Real.exp (t * x) - 1) * x ≤ Real.exp A * (t * x) * x := by
    let y := t * x
    have hy : -A ≤ y ∧ y ≤ A := abs_le.mp (segment_abs h ht)
    have h₁ : y ≤ Real.exp y - 1 := by linarith [Real.add_one_le_exp y]
    have h₂ := exp_one_upper y
    have hlo := Real.exp_monotone hy.1
    have hhi := Real.exp_monotone hy.2
    have h₃ : Real.exp (-A) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    have h₄ : 1 ≤ Real.exp A := Real.one_le_exp_iff.mpr hA
    rcases le_total 0 x with hx | hx
    · have hpos : 0 ≤ y := mul_nonneg ht.1 hx
      exact ⟨mul_le_mul_of_nonneg_right ((mul_le_of_le_one_left hpos h₃).trans h₁) hx,
        mul_le_mul_of_nonneg_right (h₂.trans (mul_le_mul_of_nonneg_right hhi hpos)) hx⟩
    · have hneg : y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ht.1 hx
      have h₅ : Real.exp A * y ≤ y := by
        simpa using mul_le_mul_of_nonpos_right h₄ hneg
      exact ⟨mul_le_mul_of_nonpos_right (h₂.trans (mul_le_mul_of_nonpos_right hlo hneg)) hx,
        mul_le_mul_of_nonpos_right (h₅.trans h₁) hx⟩
  have hl := gap_compare (x := x) (A := Real.exp (-A)) (C := 1)
    (fun t ht => by simpa only [one_mul] using (hs t ht).1)
  have hu := gap_compare (x := x) (A := -Real.exp A) (C := -1)
    (fun t ht => by simpa only [neg_mul, one_mul, neg_le_neg_iff] using (hs t ht).2)
  constructor <;> linarith

/-- obligation: LEM-31-LOG
The polynomial-constant Bernstein estimate for a bounded log likelihood ratio. -/
theorem log_ratio_bound {x H : ℝ} (h : |x| ≤ H) :
    x ^ 2 ≤ 2 * (1 + H) * gap (-x) := by
  have hH := (abs_nonneg x).trans h
  have h' : |-x| ≤ H := by simpa using h
  suffices 1 * (-x) ^ 2 ≤ 2 * (1 + H) * gap (-x) by simpa using this
  apply gap_compare
  intro t ht
  let y := t * -x
  have hy : -H ≤ y ∧ y ≤ H := abs_le.mp (segment_abs h' ht)
  rw [one_mul]
  rcases le_total 0 (-x) with hx | hx
  · have hpos : 0 ≤ y := mul_nonneg ht.1 hx
    have h₁ : y ≤ Real.exp y - 1 := by linarith [Real.add_one_le_exp y]
    exact mul_le_mul_of_nonneg_right
      (h₁.trans (le_mul_of_one_le_left (hpos.trans h₁) (by linarith))) hx
  · have hneg : y ≤ 0 := mul_nonpos_of_nonneg_of_nonpos ht.1 hx
    have he : Real.exp y - 1 ≤ 0 := sub_nonpos.mpr (Real.exp_le_one_iff.mpr hneg)
    apply mul_le_mul_of_nonpos_right _ hx
    change (1 + H) * (Real.exp y - 1) ≤ y
    calc
      _ ≤ (1 - y) * (Real.exp y - 1) :=
        mul_le_mul_of_nonpos_right (by linarith [hy.1]) he
      _ ≤ _ := by linarith [exp_one_upper y]

section Population
variable {Y : Type*} [MeasurableSpace Y] {P : Measure Y}

/-- obligation: LEM-31-CURVATURE
The population risk identity is a premise. The curvature inequalities are conclusions. -/
theorem population_curvature {u γ : Y → ℝ} {B : ℝ}
    (hb : ∀ᵐ y ∂P, |u y| ≤ 2 * B)
    (hu : Integrable (fun y => u y ^ 2) P)
    (hg : Integrable (fun y => gap (u y)) P)
    (hidentity : (∫ y, γ y ∂P) = ∫ y, gap (u y) ∂P) :
    Real.exp (-(2 * B)) / 2 * (∫ y, u y ^ 2 ∂P) ≤ (∫ y, γ y ∂P) ∧
    (∫ y, γ y ∂P) ≤ Real.exp (2 * B) / 2 * (∫ y, u y ^ 2 ∂P) := by
  rw [hidentity, ← integral_const_mul, ← integral_const_mul]
  exact ⟨integral_mono_ae (hu.const_mul _) hg (hb.mono fun _ h => (gap_bounds h).1),
    integral_mono_ae hg (hu.const_mul _) (hb.mono fun _ h => (gap_bounds h).2)⟩

/-- obligation: LEM-31-BERNSTEIN
Normalization and a bounded log ratio imply the second-moment comparison. -/
theorem population_bernstein [IsProbabilityMeasure P] {γ : Y → ℝ} {H : ℝ}
    (hb : ∀ᵐ y ∂P, |γ y| ≤ H)
    (hi : Integrable γ P)
    (h₂ : Integrable (fun y => γ y ^ 2) P)
    (he : Integrable (fun y => Real.exp (-γ y)) P)
    (hnorm : (∫ y, Real.exp (-γ y) ∂P) = 1) :
    (∫ y, γ y ^ 2 ∂P) ≤ 2 * (1 + H) * (∫ y, γ y ∂P) := by
  have hg : Integrable (fun y => gap (-γ y)) P :=
    (he.sub (integrable_const 1)).sub hi.neg
  have hgap : (∫ y, gap (-γ y) ∂P) = ∫ y, γ y ∂P := by
    have hdiff : Integrable (fun y => Real.exp (-γ y) - 1) P := he.sub (integrable_const 1)
    simp only [gap, sub_neg_eq_add]
    rw [integral_add hdiff hi, integral_sub he (integrable_const 1), hnorm]
    simp
  rw [← hgap, ← integral_const_mul]
  exact integral_mono_ae h₂ (hg.const_mul _) (hb.mono fun _ h => log_ratio_bound h)

end Population

/-- obligation: LEM-31-OFFSET
One deterministic step before introducing the independent copy. -/
theorem offset_dominates {r v K c : ℝ} (hc : 0 ≤ c) (hcK : 2 * c * K = 1)
    (hv : v ≤ K * r) (rn vn : ℝ) :
    r - 2 * rn ≤ (2 * r - c * v) - (2 * rn - c * vn) - c * (v + vn) := by
  have h := mul_le_mul_of_nonneg_left hv (show 0 ≤ 2 * c by linarith)
  linarith [congrArg (fun z => z * r) hcK]

def F (c x : ℝ) : ℝ := 2 * x - c * x ^ 2

private lemma F_sq {x H c : ℝ} (hc : 0 ≤ c) (hcH : c * H ≤ 1)
    (hx : |x| ≤ H) : F c x ^ 2 ≤ 9 * x ^ 2 := by
  have ha : |c * x| ≤ 1 := by
    rw [abs_mul, abs_of_nonneg hc]
    exact (mul_le_mul_of_nonneg_left hx hc).trans hcH
  have h₁ := abs_le.mp ha
  have h₂ : (2 - c * x) ^ 2 ≤ 9 := by
    nlinarith only [mul_nonneg (sub_nonneg.mpr h₁.1)
        (show 0 ≤ 5 - c * x by linarith [h₁.2])]
  calc
    F c x ^ 2 = (2 - c * x) ^ 2 * x ^ 2 := by unfold F; ring
    _ ≤ _ := mul_le_mul_of_nonneg_right h₂ (sq_nonneg _)

/-- obligation: LEM-31-MGF
Exact average over both outcomes of a single Rademacher sign. -/
theorem pair_mgf {a b H c : ℝ} (hc : 0 ≤ c) (hcH : c * H ≤ 1)
    (ha : |a| ≤ H) (hb : |b| ≤ H) :
    let θ := c / 9
    let d := F c a - F c b
    let q := a ^ 2 + b ^ 2
    (Real.exp (θ * (d - c * q)) + Real.exp (θ * (-d - c * q))) / 2 ≤ 1 := by
  intro θ d q
  have hd : d ^ 2 ≤ 18 * q := by
    unfold d q
    nlinarith only [F_sq hc hcH ha, F_sq hc hcH hb, sq_nonneg (F c a + F c b)]
  have he : (θ * d) ^ 2 / 2 + -(θ * c * q) ≤ 0 := by
    unfold θ
    linarith only [mul_le_mul_of_nonneg_left hd (sq_nonneg c)]
  calc
    _ = Real.cosh (θ * d) * Real.exp (-(θ * c * q)) := by
      rw [show θ * (d - c * q) = θ * d + -(θ * c * q) by ring,
          show θ * (-d - c * q) = -(θ * d) + -(θ * c * q) by ring,
          Real.exp_add, Real.exp_add, Real.cosh_eq]
      ring
    _ ≤ Real.exp ((θ * d) ^ 2 / 2) * Real.exp (-(θ * c * q)) :=
      mul_le_mul_of_nonneg_right (Real.cosh_le_exp_half_sq _) (Real.exp_pos _).le
    _ ≤ _ := by rw [← Real.exp_add]; exact Real.exp_le_one_iff.mpr he

/-- Score of a pair after a sign swap, before dividing the sum by n. -/
def pairScore (c a b : ℝ) (s : Bool) : ℝ :=
  (if s then F c a - F c b else -(F c a - F c b)) - c * (a ^ 2 + b ^ 2)

/-- obligation: LEM-31-SIGNS
Exact exponential moment bound over the 2^n equally likely sign vectors,
conditional on any two fixed arrays of losses. -/
theorem signs_mgf {n : ℕ} {a b : Fin n → ℝ} {H c : ℝ} (hc : 0 ≤ c)
    (hcH : c * H ≤ 1) (ha : ∀ i, |a i| ≤ H) (hb : ∀ i, |b i| ≤ H) :
    (∑ σ : Fin n → Bool, Real.exp ((c / 9) * ∑ i, pairScore c (a i) (b i) (σ i))) ≤
      (2 : ℝ) ^ n := by
  let f := fun (i : Fin n) (s : Bool) => Real.exp ((c / 9) * pairScore c (a i) (b i) s)
  have he (i : Fin n) : (∑ s, f i s) ≤ 2 := by
    rw [Fintype.sum_bool]
    have hm : (f i true + f i false) / 2 ≤ 1 := pair_mgf hc hcH (ha i) (hb i)
    linarith
  calc
    _ = ∑ σ : Fin n → Bool, ∏ i, f i (σ i) := by
      apply Finset.sum_congr rfl
      intro σ _
      rw [Finset.mul_sum, Real.exp_sum]
    _ = ∏ i, ∑ s, f i s := (Fintype.prod_sum f).symm
    _ ≤ ∏ _i : Fin n, (2 : ℝ) :=
      Finset.prod_le_prod₀ (fun _ _ => Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
        (fun i _ => he i)
    _ = _ := by simp

end DCDL31

